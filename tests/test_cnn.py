"""The CNN wrapper: interface, probabilities, determinism on the CPU, and a run through the shared protocols."""
import pickle
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import classical  # noqa: E402
import cnn  # noqa: E402
import labels  # noqa: E402
import patch_store  # noqa: E402

P = 32  # patch size of the miniature dataset


@pytest.fixture(scope="module")
def tiny(tiny_data, tiny_index):
    index = tiny_index[0]
    return index, patch_store.load_patches(index, tiny_data.root, patch_size=P, n_jobs=1)


def quick(**kwargs):
    return cnn.CnnModel(epochs=3, batch_size=32, widths=(8, 16, 16, 16), device="cpu", **kwargs)


def test_network_size_and_operation_count():
    net = cnn.PatchNet(4)
    assert cnn.count_parameters(net) == 241_124
    # 3x3 convolutions at 64, 32, 16 and 8 pixels a side, then 128 x 4 for the linear layer
    expected = 9 * (1 * 32 * 64**2 + 32 * 64 * 32**2 + 64 * 128 * 16**2 + 128 * 128 * 8**2) + 128 * 4
    assert cnn.count_macs(net) == expected == 48_366_080
    assert net(torch.zeros(2, 1, 128, 128)).shape == (2, 4)
    assert net(torch.zeros(2, 1, 32, 32)).shape == (2, 4)  # the mean over space makes any size work


def test_a_narrower_network_is_a_setting_not_another_class():
    net = cnn.PatchNet(4, widths=(16, 32, 64, 64))  # the half-width variant of the hyperparameter study
    assert cnn.count_parameters(net) == 60_660
    assert cnn.count_macs(net) == 9 * (1 * 16 * 64**2 + 16 * 32 * 32**2 + 32 * 64 * 16**2 + 64 * 64 * 8**2) + 64 * 4
    assert net(torch.zeros(2, 1, 128, 128)).shape == (2, 4)
    model = cnn.CnnModel(widths=[16, 32, 64, 64])
    assert model.widths == (16, 32, 64, 64)


def test_the_defaults_are_the_settings_the_report_states():
    """Section 3.1 of the report quotes these; the scripts pass the first four and leave the weight decay to the class."""
    model = cnn.CnnModel()
    assert (model.epochs, model.batch_size, model.lr, model.weight_decay) == (8, 256, 2e-3, 1e-4)
    assert (model.hazard_oversample, model.flip, model.widths) == (5.0, True, (32, 64, 128, 128))
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("train_cnn.py", "run_cnn_sensitivity.py"):
        text = (scripts / name).read_text(encoding="utf-8")
        assert 'add_argument("--epochs", type=int, default=8)' in text, name
        assert "weight_decay" not in text, f"{name} sets a weight decay of its own; the report states the class default"


def test_fit_predict_returns_probabilities_for_the_classes_it_saw(tiny):
    index, pixels = tiny
    y = labels.terrain_labels(index[list(labels.COUNT_COLUMNS)].to_numpy(), 0.2)
    model = quick().fit(pixels, y)
    assert model.classes_.tolist() == sorted(set(y.tolist()))
    proba = model.predict_proba(pixels[:50])
    assert proba.shape == (50, len(model.classes_)) and proba.dtype == np.float64
    assert np.allclose(proba.sum(axis=1), 1.0) and (proba >= 0).all()
    assert model.n_parameters == cnn.count_parameters(model.net_)
    assert [h["epoch"] for h in model.history_] == [1, 2, 3]
    assert model.history_[-1]["loss"] < model.history_[0]["loss"]  # brightness tells the classes apart here
    # the synthetic classes differ in brightness, so even this small net beats chance by a wide margin
    assert (model.classes_[proba.argmax(axis=1)] == y[:50]).mean() > 0.6


def test_same_seed_same_model_on_the_cpu(tiny):
    index, pixels = tiny
    y = labels.tier_labels(index[list(labels.COUNT_COLUMNS)].to_numpy(), 0.2)
    a, b = quick(seed=3).fit(pixels, y), quick(seed=3).fit(pixels, y)
    assert np.array_equal(a.predict_proba(pixels[:20]), b.predict_proba(pixels[:20]))
    assert not np.array_equal(a.predict_proba(pixels[:20]), quick(seed=4).fit(pixels, y).predict_proba(pixels[:20]))


def test_a_fitted_model_survives_pickling(tiny):
    index, pixels = tiny
    y = labels.tier_labels(index[list(labels.COUNT_COLUMNS)].to_numpy(), 0.2)
    model = quick().fit(pixels, y)
    copy = pickle.loads(pickle.dumps(model))
    assert np.allclose(copy.predict_proba(pixels[:20]), model.predict_proba(pixels[:20]))
    footprint = classical.model_footprint(model)
    assert footprint["kind"] == "CnnModel" and footprint["n_parameters"] == model.n_parameters
    assert footprint["pickle_bytes"] > 4 * model.n_parameters


def test_bad_input_is_refused(tiny):
    index, pixels = tiny
    with pytest.raises(ValueError, match="uint8"):
        quick().fit(pixels.astype(np.float32), np.zeros(len(pixels), int))
    with pytest.raises(ValueError, match="same"):
        quick().fit(pixels, np.zeros(len(pixels) - 1, int))


def test_the_cnn_goes_through_the_shared_protocols(tiny):
    index, pixels = tiny
    fit_rows = patch_store.cap_per_image(index, 3)
    split = classical.run_split(quick, pixels, index, name="cnn", fit_positions=fit_rows, n_boot=0)
    assert split["protocol"] == "split" and split["eval"]["n"] == int((index["split"] == "val").sum())
    assert split["footprint"]["n_parameters"] > 0
    cv, held_out = classical.run_cv(quick, pixels, index, name="cnn", fit_positions=fit_rows, n_boot=0,
                                    return_predictions=True)
    assert cv["protocol"] == "cv5" and len(cv["folds"]) == 5
    assert held_out["tier_proba"].shape == (cv["eval"]["n"], 3)
    assert all(fold["n_fit"] <= len(fit_rows) for fold in cv["folds"])


def test_cpu_runs_fall_back_to_one_thread_when_two_openmp_runtimes_are_loaded(monkeypatch):
    two = [{"user_api": "openmp", "filepath": "/a/libomp.dylib"}, {"user_api": "openmp", "filepath": "/b/libomp.dylib"},
           {"user_api": "blas", "filepath": "/c/libopenblas.dylib"}]
    calls = []
    monkeypatch.setattr(cnn.sys, "platform", "darwin")
    monkeypatch.setattr(cnn.torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(cnn.torch, "set_num_threads", calls.append)
    monkeypatch.setattr(cnn, "threadpool_info", lambda: two[:1] + two[2:])
    cnn.keep_cpu_safe(torch.device("cpu"))
    assert calls == []  # one runtime: nothing to do
    monkeypatch.setattr(cnn, "threadpool_info", lambda: two)
    cnn.keep_cpu_safe(torch.device("mps"))
    assert calls == []  # the GPU is not affected
    with pytest.warns(RuntimeWarning, match="two OpenMP runtimes"):
        cnn.keep_cpu_safe(torch.device("cpu"))
    assert calls == [1]
    monkeypatch.setattr(cnn.sys, "platform", "linux")
    cnn.keep_cpu_safe(torch.device("cpu"))
    assert calls == [1]  # seen on macOS only; other platforms keep their threads


def test_a_full_size_model_survives_pickling_and_copying_after_scikit_learn_was_used():
    """The copy of a full-size weight tensor runs on several threads, which is where the OpenMP clash crashed."""
    import copy

    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    LogisticRegression().fit(rng.normal(size=(60, 3)), rng.integers(0, 2, 60))  # loads scikit-learn's OpenMP
    model = cnn.CnnModel(device="cpu")
    model.classes_, model.mean_, model.std_ = np.arange(4), 0.5, 0.25
    torch.manual_seed(0)
    model.net_ = cnn.PatchNet(4).eval()
    patches = rng.integers(0, 256, size=(3, 32, 32), dtype=np.uint8)
    expected = model.predict_proba(patches)
    torch.set_num_threads(4)  # as after a GPU fit, where nothing has lowered the thread count yet
    try:
        for clone in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
            np.testing.assert_allclose(clone.predict_proba(patches), expected, rtol=1e-5, atol=1e-7)
    finally:
        torch.set_num_threads(1)
