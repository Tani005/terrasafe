"""scripts/benchmark_classical.py: the pieces around the timing, and one end-to-end run on the synthetic data."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import classical
import labels

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_classical.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("benchmark_classical_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frames_of_drops_the_remainder_and_refuses_less_than_one_frame(bench):
    rows = np.arange(22 * 3, dtype=float).reshape(22, 3)
    frames = bench.frames_of(rows, 4)
    assert frames.shape == (5, 4, 3)
    assert np.array_equal(frames[1, 0], rows[4])
    with pytest.raises(ValueError, match="at least 4 rows"):
        bench.frames_of(rows[:3], 4)


def test_time_prediction_runs_the_forest_on_one_worker(bench):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 5)), rng.integers(0, 3, size=200)
    forest = RandomForestClassifier(n_estimators=5, n_jobs=4, random_state=0).fit(X, y)
    passes = bench.time_prediction(forest, bench.frames_of(X, 16), repeats=2)
    assert forest.n_jobs == 1 and len(passes) == 2 and all(0 < ms < 1000 for ms in passes)
    linear = LogisticRegression(max_iter=200).fit(X, y)
    (only,) = bench.time_prediction(linear, bench.frames_of(X, 16), repeats=1)
    assert 0 < only < 1000


def test_model_factory_rebuilds_the_evaluated_configuration(bench):
    compact = bench.model_factory({"name": "rf-compact", "params": {"n_estimators": 7, "max_depth": 3}}, jobs=2)()
    assert (compact.n_estimators, compact.max_depth, compact.n_jobs) == (7, 3, 2)
    default = bench.model_factory({"name": "rf", "params": {}}, jobs=None)()
    assert default.n_estimators == classical.make_random_forest().n_estimators
    assert bench.model_factory({"name": "logreg"}, jobs=3)().steps[-1][0] == "logisticregression"
    with pytest.raises(ValueError, match="not a classical model"):
        bench.model_factory({"name": "cnn"}, jobs=None)


def test_feature_groups_come_from_the_result_in_matrix_order(bench):
    every = {"histogram": 16, "moments": 4, "gradient": 4, "lbp": 10, "glcm": 8}
    assert bench.feature_groups({"name": "logreg"}, every) == list(every)
    assert bench.feature_groups({"name": "logreg", "fit_selection": {"feature_groups": None}}, every) == list(every)
    chosen = {"name": "logreg-fast", "fit_selection": {"feature_groups": ["glcm", "histogram", "moments"]}}
    assert bench.feature_groups(chosen, every) == ["histogram", "moments", "glcm"]
    with pytest.raises(ValueError, match="unknown feature groups"):
        bench.feature_groups({"name": "x", "fit_selection": {"feature_groups": ["colour"]}}, every)


def test_recall_at_reads_the_alert_budget(bench):
    result = {"eval": {"budgets": [{"alert_rate": 0.05, "recall": 0.56}, {"alert_rate": 0.1, "recall": 0.71}]}}
    assert bench.recall_at(result) == 0.71 and bench.recall_at(result, 0.05) == 0.56
    assert bench.recall_at(result, 0.2) is None


def test_merge_rows_replaces_the_classical_rows_and_keeps_the_others(bench, tmp_path):
    path = tmp_path / "results" / "recall_vs_compute.csv"
    first = pd.DataFrame([{"model": "logreg", "recall_at_10": 0.70, "latency_ms": 190.0, "size_bytes": 1024},
                          {"model": "rf-compact", "recall_at_10": 0.72, "latency_ms": 200.0, "size_bytes": 4e6},
                          {"model": "cnn", "recall_at_10": 0.90, "latency_ms": 40.0, "size_bytes": 400000}])
    bench.merge_rows(path, first)
    again = pd.DataFrame([{"model": "logreg", "recall_at_10": 0.71, "latency_ms": 188.0, "size_bytes": 1024},
                          {"model": "rf", "recall_at_10": 0.74, "latency_ms": 300.0, "size_bytes": 2e8}])
    merged = bench.merge_rows(path, again)
    # the classical rows all come from the last run: rf-compact was not timed in it, so its old row is gone
    assert merged["model"].tolist() == ["cnn", "logreg", "rf"]
    on_disk = pd.read_csv(path)
    assert on_disk.set_index("model").loc["logreg", "latency_ms"] == 188.0
    assert on_disk.set_index("model").loc["cnn", "recall_at_10"] == 0.90
    assert [bench.is_classical(name) for name in ("logreg", "rf-compact", "cnn", "cnn-small")] == [True, True, False, False]


def test_machine_description_names_no_computer_or_user(bench):
    described = bench.machine()
    assert {"cpu", "architecture", "cores", "python", "numpy", "scikit_learn", "scikit_image"} <= set(described)
    import getpass
    import socket

    text = json.dumps(described).lower()
    assert socket.gethostname().lower() not in text and getpass.getuser().lower() not in text


def test_cli_times_the_models_of_the_given_results(bench, tiny_index, tiny_artifacts, tmp_path, monkeypatch, capsys):
    """End to end on the synthetic data, with a stand-in feature module so that no image features are computed."""
    index = tiny_index[0]
    n_features = 6
    rng = np.random.default_rng(1)
    X = rng.normal(size=(len(index), n_features)).astype(np.float32)
    X[:, 0] += index[list(labels.COUNT_COLUMNS)].to_numpy().argmax(axis=1)  # something to learn

    def compute_features(index_, feature_fn, data_root=None, *, patch_size, n_jobs, cache_path, feature_names):
        return X

    def load_patches(rows, data_root=None, *, patch_size, n_jobs):
        return np.zeros((len(rows), patch_size, patch_size), dtype=np.uint8)

    timings = {"histogram": 0.2, "moments": 0.1, "gradient": 0.3, "lbp": 0.4, "glcm": 1.0, "total": 2.0}
    monkeypatch.setitem(sys.modules, "patch_store",
                        types.SimpleNamespace(compute_features=compute_features, load_patches=load_patches))
    groups = {"histogram": 2, "moments": 1, "gradient": 1, "lbp": 1, "glcm": 1}  # six columns in this order
    starts = dict(zip(groups, np.cumsum([0, *groups.values()])))

    def group_columns(*names):
        return [int(starts[name]) + k for name in groups if name in names for k in range(groups[name])]

    monkeypatch.setitem(sys.modules, "features",
                        types.SimpleNamespace(extract_features=None, FEATURE_NAMES=[f"f{i}" for i in range(n_features)],
                                              FEATURE_GROUPS=groups, group_columns=group_columns,
                                              time_feature_groups=lambda patches, repeats: dict(timings)))

    runs = []
    for name, params, chosen, cap in (("logreg", {"max_iter": 200}, None, None),
                                      ("rf-compact", {"n_estimators": 5, "max_depth": 3}, None, None),
                                      ("logreg-fast", {"max_iter": 200}, ["glcm", "histogram"], None),
                                      ("rf-cap20", {"n_estimators": 5}, None, 20)):
        path = tmp_path / f"{name}__cv5.json"
        path.write_text(json.dumps({"name": name, "level": "terrain", "hazard_threshold": 0.2, "params": params,
                                    "fit_selection": {"feature_groups": chosen, "cap_per_image": cap},
                                    "eval": {"budgets": [{"alert_rate": 0.1, "recall": 0.7}]}}))
        runs.append(str(path))
    out, csv = tmp_path / "compute", tmp_path / "recall_vs_compute.csv"
    frame = 4  # the synthetic images are 96 x 96, far smaller than a Navcam frame
    assert int((index["split"] == "val").sum()) >= 2 * frame
    status = bench.main(["--artifacts", str(tiny_artifacts), "--runs", *runs, str(tmp_path / "missing.json"),
                         "--frames", "2", "--patches-per-frame", str(frame), "--repeats", "1",
                         "--out", str(out), "--csv", str(csv), "--jobs", "1"])
    assert status == 0
    measured = json.loads((out / "classical.json").read_text())
    assert measured["threads"] == 1 and measured["patches_per_frame"] == frame
    assert measured["feature_ms_per_patch"] == timings and measured["feature_ms_per_frame"] == frame * 2.0
    assert [m["name"] for m in measured["models"]] == ["logreg", "rf-compact", "logreg-fast"]
    for model in measured["models"][:2]:  # all five groups: charged the time of the whole feature vector
        assert model["n_features"] == n_features and model["feature_ms_per_frame"] == frame * 2.0
        assert model["latency_ms_per_frame"] == pytest.approx(frame * 2.0 + model["predict_ms_per_frame"])
        assert model["size_bytes"] > 0 and model["recall_at_10"] == 0.7
    assert measured["models"][1]["footprint"]["n_trees"] == 5
    fast = measured["models"][2]  # two groups, three columns: charged the sum of those groups
    assert fast["feature_groups"] == ["histogram", "glcm"] and fast["n_features"] == 3
    assert fast["feature_ms_per_frame"] == pytest.approx(frame * (0.2 + 1.0))
    assert fast["latency_ms_per_frame"] == pytest.approx(frame * 1.2 + fast["predict_ms_per_frame"])
    assert fast["footprint"]["n_parameters"] < measured["models"][0]["footprint"]["n_parameters"]
    table = pd.read_csv(csv)
    assert table.columns.tolist() == bench.CSV_COLUMNS
    assert table["model"].tolist() == ["logreg", "rf-compact", "logreg-fast"]
    printed = capsys.readouterr().out
    assert "ms per frame" in printed
    # what cannot be timed faithfully is named, not timed under the wrong name or dropped in silence
    assert "missing.json does not exist and is left out" in printed
    assert "rf-cap20 was fitted on a subset of the rows ({'cap_per_image': 20}) and is left out" in printed
    assert all(len(model["predict_ms_per_frame_passes"]) == 1 for model in measured["models"])
