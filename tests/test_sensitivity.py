import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import labels
import metrics as m
import patch_index as pi
import sensitivity as sens

THRESHOLDS = list(labels.SENSITIVITY_THRESHOLDS)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def synthetic_features(index):
    """Features aligned with the index rows: each patch's class shares plus noise."""
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy(dtype=np.float64)
    noise = np.random.default_rng(0).normal(0, 0.05, counts.shape)
    return (counts / counts.sum(axis=1, keepdims=True) + noise).astype(np.float32)


def aligned_proba(model, X, n_classes):
    proba = np.zeros((len(X), n_classes))
    proba[:, model.classes_] = model.predict_proba(X)
    return proba


class LogregFitPredict:
    """A hand-written fit_predict (logistic regression on X) that remembers every call."""

    def __init__(self, X, n_classes=4):
        self.X, self.n_classes, self.calls = X, n_classes, []

    def __call__(self, fit_positions, y_fit, eval_positions):
        model = LogisticRegression(max_iter=500).fit(self.X[fit_positions], y_fit)
        proba = aligned_proba(model, self.X[eval_positions], self.n_classes)
        self.calls.append({"fit": np.array(fit_positions), "y": np.array(y_fit), "eval": np.array(eval_positions),
                           "proba": proba})
        return proba


def rows_of(index, split):
    return np.flatnonzero((index["split"] == split).to_numpy())


@pytest.fixture(scope="module", autouse=True)
def one_native_thread():
    """Every fit here is tiny: threaded BLAS gains nothing and stalls for seconds when the machine is busy."""
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def tiny(tiny_index):
    index = tiny_index[0]
    return index, synthetic_features(index)


def test_label_shift_reference_rows_match_split_counts(tiny_index):
    index, _, manifest = tiny_index
    table = sens.label_shift_table(index)
    assert list(table.columns) == ["split", "threshold", "safe", "caution", "hazard", "n_changed"]
    assert list(zip(table["split"], table["threshold"])) == [(s, t) for s in pi.SPLITS for t in THRESHOLDS]
    counts = pi.split_counts(index)
    reference = table[table["threshold"] == 0.20].set_index("split")
    for split in pi.SPLITS:
        assert reference.loc[split, "n_changed"] == 0
        for tier in labels.TIERS:
            assert reference.loc[split, tier] == counts[split][tier] == manifest["counts"][split][tier]


def test_lowering_the_threshold_never_reduces_hazard(tiny_index):
    index = tiny_index[0]
    table = sens.label_shift_table(index, (0.05, 0.10, 0.20, 0.30, 0.50, 1.0))
    for split, rows in table.groupby("split"):
        hazard = rows.sort_values("threshold")["hazard"].tolist()
        assert hazard == sorted(hazard, reverse=True)
        assert (rows[list(labels.TIERS)].sum(axis=1) == (index["split"] == split).sum()).all()
        # only the hazard boundary moves, so the changed patches are the hazard patches gained or lost
        at_reference = rows.loc[rows["threshold"] == 0.20, "hazard"].item()
        assert (rows["n_changed"] == (rows["hazard"] - at_reference).abs()).all()
    train = table[table["split"] == "train"].set_index("threshold")["hazard"]
    assert train[0.10] > train[0.20] > train[0.30] > 0


def test_label_shift_uses_pixel_counts_and_lists_present_splits_only(tiny_index):
    index = tiny_index[0]
    val = index[index["split"] == "val"].assign(label=labels.SAFE)  # a wrong stored label must not matter
    table = sens.label_shift_table(val, (0.20, 0.30), reference=0.30)
    assert table["split"].tolist() == ["val", "val"]
    moved = int((pi.relabel(val, 0.20) != pi.relabel(val, 0.30)).sum())
    assert table["n_changed"].tolist() == [moved, 0] and moved > 0
    assert table["hazard"].tolist() == [int((pi.relabel(val, t) == labels.HAZARD).sum()) for t in (0.20, 0.30)]


@pytest.mark.parametrize("level, label_fn", [("terrain", labels.terrain_labels), ("tier", labels.tier_labels)])
def test_one_fit_per_training_threshold(tiny, level, label_fn):
    index, X = tiny
    fit_predict = LogregFitPredict(X, len(sens.LEVELS[level]))
    result = sens.run_sensitivity(fit_predict, index, level=level, name="logreg")
    train, val = rows_of(index, "train"), rows_of(index, "val")
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy()
    assert len(fit_predict.calls) == len(THRESHOLDS)
    for call, fit, a in zip(fit_predict.calls, result["fits"], THRESHOLDS):
        assert call["fit"].tolist() == train.tolist() and call["eval"].tolist() == val.tolist()
        assert call["y"].tolist() == label_fn(counts[train], a).tolist()
        assert call["proba"].shape == (len(val), len(sens.LEVELS[level]))
        assert fit["train_threshold"] == a and fit["n_fit"] == len(train) and fit["seconds"] > 0
        assert fit["counts"] == labels.tier_counts(pi.relabel(index, a)[train])
    assert {"name", "level", "thresholds", "reference", "target_recall", "label_shift", "cells"} <= set(result)
    assert (result["name"], result["level"], result["thresholds"]) == ("logreg", level, THRESHOLDS)
    assert (result["reference"], result["target_recall"]) == (0.20, 0.95)
    assert result["label_shift"] == sens.label_shift_table(index).to_dict("records")
    pairs = [(cell["train_threshold"], cell["eval_threshold"]) for cell in result["cells"]]
    assert pairs == [(a, b) for a in THRESHOLDS for b in THRESHOLDS]


@pytest.mark.parametrize("level", ["terrain", "tier"])
def test_each_cell_scores_one_set_of_predictions_against_its_eval_labels(tiny, level):
    index, X = tiny
    fit_predict = LogregFitPredict(X, len(sens.LEVELS[level]))
    result = sens.run_sensitivity(fit_predict, index, level=level, target_recall=0.9, n_boot=30, seed=4)
    val = rows_of(index, "val")
    proba_at = dict(zip(THRESHOLDS, (call["proba"] for call in fit_predict.calls)))
    for cell in result["cells"]:
        a, b = cell["train_threshold"], cell["eval_threshold"]
        tier_proba = m.collapse_to_tiers(proba_at[a]) if level == "terrain" else proba_at[a]
        expected = m.evaluate(pi.relabel(index, b)[val], tier_proba, groups=pi.bootstrap_groups(index.iloc[val]),
                              target_recalls=(0.9,), n_boot=30, seed=4)
        if a != b:
            for key in ("precision", "recall", "thresholds"):
                del expected["hazard_curve"][key]
        assert m.to_jsonable(cell["eval"]) == m.to_jsonable(expected)
        assert cell["eval"]["tuned"][0]["target_recall"] == 0.9 and cell["eval"]["ci"]["argmax"] is not None


@pytest.mark.parametrize("level", ["terrain", "tier"])
def test_cv_protocol_scores_held_out_predictions_for_every_train_and_val_patch(tiny, level):
    """Through the cross-validation: five fits per threshold, each patch predicted by a model that never saw its fold."""
    index, X = tiny
    n_classes = len(sens.LEVELS[level])
    fit_predict = LogregFitPredict(X, n_classes)
    result = sens.run_sensitivity(fit_predict, index, level=level, protocol="cv", n_boot=20, name="logreg")
    fold = pi.fold_ids(index, 5)
    scored_rows = np.flatnonzero(fold >= 0)
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy()
    label_fn = labels.terrain_labels if level == "terrain" else labels.tier_labels
    assert len(fit_predict.calls) == 5 * len(THRESHOLDS) and result["protocol"] == "cv5"

    pooled = {}
    for i, a in enumerate(THRESHOLDS):
        proba = np.zeros((len(index), n_classes))
        for k, call in enumerate(fit_predict.calls[5 * i: 5 * i + 5]):
            assert call["fit"].tolist() == np.flatnonzero((fold >= 0) & (fold != k)).tolist()
            assert call["eval"].tolist() == np.flatnonzero(fold == k).tolist()
            assert call["y"].tolist() == label_fn(counts[call["fit"]], a).tolist()
            proba[call["eval"]] = call["proba"]
        pooled[a] = proba[scored_rows]
        fit = result["fits"][i]
        assert (fit["n_fit"], fit["n_fits"]) == (len(scored_rows), 5)  # every train/val row is fitted on in some round
    groups = pi.bootstrap_groups(index.iloc[scored_rows])
    assert set(groups) == set(range(10))
    for cell in result["cells"]:
        a, b = cell["train_threshold"], cell["eval_threshold"]
        tier_proba = m.collapse_to_tiers(pooled[a]) if level == "terrain" else pooled[a]
        expected = m.evaluate(pi.relabel(index, b)[scored_rows], tier_proba, groups=groups, n_boot=20)
        if a != b:
            for key in ("precision", "recall", "thresholds"):
                del expected["hazard_curve"][key]
        assert m.to_jsonable(cell["eval"]) == m.to_jsonable(expected)
        assert cell["eval"]["n"] == len(scored_rows)
    # the split protocol is round 0 of the cross-validation: same fit rows, same scored rows
    split = LogregFitPredict(X, n_classes)
    sens.run_sensitivity(split, index, level=level)
    assert split.calls[0]["fit"].tolist() == fit_predict.calls[0]["fit"].tolist()
    assert split.calls[0]["eval"].tolist() == fit_predict.calls[0]["eval"].tolist()
    with pytest.raises(ValueError, match="protocol"):
        sens.run_sensitivity(fit_predict, index, protocol="loo")


def test_summary_table_reports_what_the_tuned_threshold_costs(tiny):
    index, X = tiny
    result = sens.run_sensitivity(LogregFitPredict(X), index, n_boot=0)
    table = sens.summary_table(result)
    assert list(table.columns) == list(sens.SUMMARY_COLUMNS)
    for (_, row), cell in zip(table.iterrows(), result["cells"]):
        scored = cell["eval"]
        assert row["hazard_share"] == pytest.approx(scored["support"]["hazard"] / scored["n"])
        assert row["tuned_flagged_share"] == scored["tuned"][0]["alert_rate"]
        assert row["recall_at_10"] == scored["budgets"][1]["recall"] and scored["budgets"][1]["alert_rate"] == 0.10
        assert row["n_hazard_eval"] == scored["support"]["hazard"]
    by_eval = table.groupby("eval_threshold")["hazard_share"].first()
    assert by_eval[0.10] >= by_eval[0.20] >= by_eval[0.30]  # a stricter rule leaves fewer hazard patches


def test_only_diagonal_cells_keep_their_curves(tiny):
    index, X = tiny
    result = sens.run_sensitivity(LogregFitPredict(X), index)
    for cell in result["cells"]:
        curve = cell["eval"]["hazard_curve"]
        assert {"auprc", "prevalence", "n_hazard"} <= set(curve) and curve["auprc"] > 0
        if cell["train_threshold"] == cell["eval_threshold"]:
            assert len(curve["precision"]) == len(curve["recall"]) == len(curve["thresholds"]) > 1
        else:
            assert not {"precision", "recall", "thresholds"} & set(curve)


@pytest.mark.parametrize("thresholds", [THRESHOLDS, [0.05, 0.20, 0.50]])
def test_hazard_support_in_each_cell_equals_the_relabel_count(tiny, thresholds):
    index, X = tiny
    result = sens.run_sensitivity(LogregFitPredict(X), index, thresholds=thresholds)
    val = rows_of(index, "val")
    expected = {b: int((pi.relabel(index, b)[val] == labels.HAZARD).sum()) for b in thresholds}
    assert len(set(expected.values())) > 1  # the thresholds really do relabel validation patches
    for cell in result["cells"]:
        scored = cell["eval"]
        assert scored["support"]["hazard"] == scored["hazard_curve"]["n_hazard"] == expected[cell["eval_threshold"]]
        assert scored["n"] == sum(scored["support"].values()) == len(val)


def test_fit_positions_thin_the_fit_rows_and_never_the_eval_rows(tiny):
    index, X = tiny
    every_third = np.arange(0, len(index), 3)  # rows of every split
    fit_predict = LogregFitPredict(X)
    result = sens.run_sensitivity(fit_predict, index, fit_positions=every_third)
    train, val = rows_of(index, "train"), rows_of(index, "val")
    expected = np.intersect1d(train, every_third)
    assert 0 < len(expected) < len(train)
    for call, fit, a in zip(fit_predict.calls, result["fits"], THRESHOLDS):
        assert call["fit"].tolist() == expected.tolist() and call["eval"].tolist() == val.tolist()
        assert fit["n_fit"] == len(expected) and fit["counts"] == labels.tier_counts(pi.relabel(index, a)[expected])
    assert all(cell["eval"]["n"] == len(val) for cell in result["cells"])


def test_fit_positions_can_follow_the_training_threshold(tiny):
    """The per-image cap keeps every hazard patch, and which patches are hazard depends on the threshold."""
    index, X = tiny
    asked = []

    def hazard_and_every_other_row(threshold):
        asked.append(threshold)
        hazard = np.flatnonzero(pi.relabel(index, threshold) == labels.HAZARD)
        return np.union1d(hazard, np.arange(0, len(index), 2))

    fit_predict = LogregFitPredict(X)
    result = sens.run_sensitivity(fit_predict, index, fit_positions=hazard_and_every_other_row)
    assert asked == THRESHOLDS
    train = rows_of(index, "train")
    for call, fit, a in zip(fit_predict.calls, result["fits"], THRESHOLDS):
        expected = np.intersect1d(train, hazard_and_every_other_row(a))
        assert call["fit"].tolist() == expected.tolist() and fit["n_fit"] == len(expected)
        assert fit["counts"]["hazard"] == (pi.relabel(index, a)[train] == labels.HAZARD).sum()
    assert len({fit["n_fit"] for fit in result["fits"]}) > 1


def test_positions_are_row_positions_even_when_the_index_is_shuffled(tiny):
    index, X = tiny
    order = np.random.default_rng(3).permutation(len(index))
    shuffled = index.iloc[order]  # keeps the old index labels, now out of order
    fit_predict = LogregFitPredict(X[order])
    result = sens.run_sensitivity(fit_predict, shuffled)
    split = shuffled["split"].astype(str).to_numpy()
    for call in fit_predict.calls:
        assert set(split[call["fit"]]) == {"train"} and len(call["fit"]) == (split == "train").sum()
        assert set(split[call["eval"]]) == {"val"} and len(call["eval"]) == (split == "val").sum()
    in_order = sens.run_sensitivity(LogregFitPredict(X), index)
    assert result["label_shift"] == in_order["label_shift"]
    for cell, same in zip(result["cells"], in_order["cells"]):
        assert cell["eval"]["support"] == same["eval"]["support"]
        assert cell["eval"]["ci"]["n_groups"] == same["eval"]["ci"]["n_groups"]


def test_bad_input_is_rejected_before_any_fit(tiny):
    index, X = tiny
    fit_predict = LogregFitPredict(X)
    with pytest.raises(ValueError, match="level"):
        sens.run_sensitivity(fit_predict, index, level="pixel")
    with pytest.raises(ValueError, match="evaluate on"):
        sens.run_sensitivity(fit_predict, index, eval_split="holdout")
    with pytest.raises(ValueError, match="fit on"):
        sens.run_sensitivity(fit_predict, index, train_split="holdout")
    with pytest.raises(ValueError, match="fit on"):
        sens.run_sensitivity(fit_predict, index, fit_positions=rows_of(index, "val"))
    with pytest.raises(ValueError, match="integer row positions"):  # a mask is not a list of positions
        sens.run_sensitivity(fit_predict, index, fit_positions=(index["split"] == "train").to_numpy())
    with pytest.raises(ValueError, match="lie in"):
        sens.run_sensitivity(fit_predict, index, fit_positions=[0, len(index)])
    for bad in ((), (0.0, 0.2), (0.2, 1.5), (0.2, 0.2)):
        with pytest.raises(ValueError, match="threshold"):
            sens.run_sensitivity(fit_predict, index, thresholds=bad)
        with pytest.raises(ValueError, match="threshold"):
            sens.label_shift_table(index, bad)
    with pytest.raises(ValueError, match="threshold"):  # 20 where 0.20 was meant
        sens.run_sensitivity(fit_predict, index, reference=20)
    assert fit_predict.calls == []


def test_wrong_probabilities_are_rejected(tiny):
    index, X = tiny
    n_val = len(rows_of(index, "val"))
    with pytest.raises(ValueError, match=rf"\[{n_val}, 4\]"):  # tiers where terrain classes are expected
        sens.run_sensitivity(lambda fit, y, rows: np.full((len(rows), 3), 1 / 3), index)
    with pytest.raises(ValueError, match=rf"\[{n_val}, 3\]"):
        sens.run_sensitivity(lambda fit, y, rows: np.full((len(rows), 4), 0.25), index, level="tier")
    with pytest.raises(ValueError, match=rf"\[{n_val}, 4\]"):  # one row short
        sens.run_sensitivity(lambda fit, y, rows: np.full((len(rows) - 1, 4), 0.25), index)
    with pytest.raises(ValueError, match="NaN"):
        sens.run_sensitivity(lambda fit, y, rows: np.full((len(rows), 4), np.nan), index)


def test_result_survives_json_and_summary_table_reads_both(tiny, tmp_path):
    index, X = tiny
    result = sens.run_sensitivity(LogregFitPredict(X), index, n_boot=25, name="logreg")
    loaded = m.load_json(m.save_json(result, tmp_path / "logreg__sensitivity.json"))
    assert loaded == m.to_jsonable(result)
    table = sens.summary_table(result)
    pd.testing.assert_frame_equal(sens.summary_table(loaded), table)
    assert list(table.columns) == list(sens.SUMMARY_COLUMNS) and len(table) == len(THRESHOLDS) ** 2
    for row, cell in zip(table.itertuples(index=False), result["cells"]):
        scored = cell["eval"]
        assert (row.train_threshold, row.eval_threshold) == (cell["train_threshold"], cell["eval_threshold"])
        assert row.n_hazard_eval == scored["support"]["hazard"] > 0
        assert row.auprc == scored["hazard_curve"]["auprc"]
        assert row.hazard_recall == scored["argmax"]["hazard_recall"]
        assert row.hazard_precision == pytest.approx(scored["argmax"]["hazard_precision"], nan_ok=True)
        assert row.macro_f1 == scored["argmax"]["macro_f1"]
        tuned = scored["tuned"][0]
        assert (row.tuned_threshold, row.tuned_precision) == (tuned["threshold"], tuned["precision"])
        assert tuned["recall"] >= 0.95 and scored["ci"]["n_boot"] == 25


def test_summary_table_when_the_eval_rows_hold_no_hazard(tiny, tmp_path):
    index, X = tiny
    keep = ~((index["split"] == "val") & (index["n_big_rock"] > 0)).to_numpy()
    result = sens.run_sensitivity(LogregFitPredict(X[keep]), index[keep])
    table = sens.summary_table(result)
    assert (table["n_hazard_eval"] == 0).all()
    assert table[["auprc", "hazard_recall", "tuned_threshold", "tuned_precision"]].isna().all().all()
    assert table["macro_f1"].notna().all()
    loaded = m.load_json(m.save_json(result, tmp_path / "result.json"))
    pd.testing.assert_frame_equal(sens.summary_table(loaded), table)


def stand_in_modules(index, X):
    """Stand-ins with the contract's signatures for the modules the CLI imports, plus a log of their calls."""
    log = {"models": [], "features": [], "cap": []}

    def make_logreg(C=1.0, class_weight="balanced", max_iter=1000, seed=0):
        log["models"].append({"C": C, "max_iter": max_iter})
        return LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter, random_state=seed)

    def extract_features(patches):
        raise AssertionError("the stand-in store never reads pixels")

    def compute_features(rows, feature_fn, data_root=None, *, patch_size=128, n_jobs=None, cache_path=None,
                         feature_names=None):
        assert rows["patch_id"].tolist() == index["patch_id"].tolist()
        log["features"].append({"feature_fn": feature_fn, "data_root": data_root, "patch_size": patch_size,
                                "n_jobs": n_jobs, "cache_path": cache_path, "feature_names": feature_names})
        return X

    def cap_per_image(rows, max_per_image=20, *, keep_label=labels.HAZARD, seed=0):
        log["cap"].append(rows["label"].tolist())
        kept = (rows["label"] == keep_label).to_numpy()
        others = rows[~kept].groupby("image_id").cumcount() < max_per_image
        return np.sort(np.concatenate([np.flatnonzero(kept), np.flatnonzero(~kept)[others.to_numpy()]]))

    modules = {
        "classical": {"MODELS": {"logreg": make_logreg}, "predict_proba_aligned": aligned_proba},
        "features": {"extract_features": extract_features, "FEATURE_NAMES": ["soil", "bedrock", "sand", "big_rock"]},
        "patch_store": {"compute_features": compute_features, "cap_per_image": cap_per_image},
    }
    built = {}
    for name, members in modules.items():
        built[name] = types.ModuleType(name)
        vars(built[name]).update(members)
    return built, log


def load_script(name="run_sensitivity"):
    path = SCRIPTS / f"{name}.py"
    if not path.is_file():
        pytest.skip(f"{path.name} is not written yet")
    spec = importlib.util.spec_from_file_location(f"{name}_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sklearn_fit_predict_fits_a_fresh_model_on_the_given_rows(tiny, monkeypatch):
    index, X = tiny
    modules, log = stand_in_modules(index, X)
    monkeypatch.setitem(sys.modules, "classical", modules["classical"])
    fit_predict = sens.sklearn_fit_predict(modules["classical"].MODELS["logreg"], X, 4)
    train, val = rows_of(index, "train"), rows_of(index, "val")
    y = labels.terrain_labels(index[list(labels.COUNT_COLUMNS)].to_numpy()[train], 0.20)
    by_hand = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0).fit(X[train], y)
    assert np.allclose(fit_predict(train, y, val), aligned_proba(by_hand, X[val], 4))
    no_sand = y != labels.SAND  # a class the model never saw gets a zero column
    proba = fit_predict(train[no_sand], y[no_sand], val)
    assert proba.shape == (len(val), 4) and (proba[:, labels.SAND] == 0).all() and np.allclose(proba.sum(axis=1), 1)
    assert len(log["models"]) == 2


def test_sklearn_fit_predict_with_the_classical_module(tiny):
    classical = pytest.importorskip("classical")
    index, X = tiny
    made = []

    def factory():
        made.append(classical.make_logreg())
        return made[-1]

    result = sens.run_sensitivity(sens.sklearn_fit_predict(factory, X, 4), index)
    assert len(made) == len(THRESHOLDS) and len({id(model) for model in made}) == len(THRESHOLDS)
    val = rows_of(index, "val")
    last = m.collapse_to_tiers(classical.predict_proba_aligned(made[-1], X[val], 4))
    expected = m.evaluate(pi.relabel(index, THRESHOLDS[-1])[val], last, groups=pi.bootstrap_groups(index.iloc[val]),
                          target_recalls=(0.95,), n_boot=0)
    assert m.to_jsonable(result["cells"][-1]["eval"]) == m.to_jsonable(expected)


def test_cli_wiring_with_stand_in_modules(tiny, tiny_artifacts, tmp_path, monkeypatch, capsys):
    index, X = tiny
    modules, log = stand_in_modules(index, X)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    cli, out, cache = load_script(), tmp_path / "results", tmp_path / "cache" / "features.npy"
    code = cli.main(["--artifacts", str(tiny_artifacts), "--data", "unused", "--features-cache", str(cache),
                     "--models", "logreg", "--protocol", "split", "--level", "tier", "--cap-per-image", "2",
                     "--max-fit-rows", "60", "--set", "C=0.5", "--set", "max_iter=400", "--n-boot", "20", "--jobs", "1",
                     "--out", str(out)])
    assert code == 0
    result = m.load_json(out / "logreg__sensitivity.json")
    assert (result["name"], result["level"], len(result["cells"])) == ("logreg", "tier", 9)
    assert (result["params"], result["n_features"]) == ({"C": 0.5, "max_iter": 400}, 4)
    assert result["fit_selection"] == {"cap_per_image": 2, "max_fit_rows": 60}
    assert log["models"] == [{"C": 0.5, "max_iter": 400}] * 3
    assert log["features"] == [{"feature_fn": modules["features"].extract_features, "data_root": "unused",
                                "patch_size": 32, "n_jobs": 1, "cache_path": str(cache),
                                "feature_names": modules["features"].FEATURE_NAMES}]
    # the cap saw the labels of each training threshold, so it could keep every hazard patch of that threshold
    assert log["cap"] == [pi.relabel(index, t).tolist() for t in THRESHOLDS]
    assert [fit["n_fit"] for fit in result["fits"]] == [60, 60, 60]
    assert all(cell["eval"]["ci"]["n_boot"] == 20 for cell in result["cells"])
    printed = capsys.readouterr().out
    assert "n_changed" in printed and "tuned_precision" in printed and "logreg__sensitivity.json" in printed

    # A run with other settings does not take the place of the grid that is there, unless it is told to.
    other = ["--artifacts", str(tiny_artifacts), "--features-cache", str(cache), "--protocol", "split",
             "--cap-per-image", "2", "--n-boot", "0", "--out", str(out)]
    before = (out / "logreg__sensitivity.json").read_bytes()
    with pytest.raises(SystemExit):
        cli.main(other)
    assert "holds a result with other settings (level, params, fit_selection)" in capsys.readouterr().err
    assert (out / "logreg__sensitivity.json").read_bytes() == before

    # no --models: every model of classical.MODELS; no row limit: the capped rows of each threshold as they are
    assert cli.main([*other, "--tag", "capped"]) == 0
    assert m.load_json(out / "logreg-capped__sensitivity.json")["name"] == "logreg-capped"
    assert (out / "logreg__sensitivity.json").read_bytes() == before
    assert cli.main([*other, "--overwrite"]) == 0
    train = rows_of(index, "train")
    for fit, t in zip(m.load_json(out / "logreg__sensitivity.json")["fits"], THRESHOLDS):
        relabeled = index.assign(label=pi.relabel(index, t))
        kept = np.intersect1d(train, modules["patch_store"].cap_per_image(relabeled, 2))
        assert fit["n_fit"] == len(kept) and fit["counts"] == labels.tier_counts(relabeled["label"].to_numpy()[kept])
        assert fit["counts"]["hazard"] == (relabeled["label"].to_numpy()[train] == labels.HAZARD).sum()

    for bad in (["--models", "svm"], ["--set", "n_estimators=5"], ["--set", "C"], ["--cap-per-image", "-1"],
                ["--max-fit-rows", "0"]):
        with pytest.raises(SystemExit):
            cli.main(["--artifacts", str(tiny_artifacts), "--out", str(out), "--models", "logreg", *bad])


def real_modules_or_skip():
    for module in ("classical", "features", "patch_store"):
        pytest.importorskip(module)


def test_cli_end_to_end_on_the_tiny_dataset(tiny_data, tiny_artifacts, tmp_path, capsys):
    real_modules_or_skip()
    out = tmp_path / "results"
    code = load_script().main(["--artifacts", str(tiny_artifacts), "--data", str(tiny_data.root),
                               "--features-cache", str(tmp_path / "features.npy"), "--models", "logreg", "rf",
                               "--protocol", "split", "--set", "n_estimators=20", "--cap-per-image", "4",
                               "--n-boot", "0", "--jobs", "1", "--out", str(out)])
    assert code == 0
    index = pi.load_index(tiny_artifacts)[0]
    train, val = rows_of(index, "train"), rows_of(index, "val")
    for name in ("logreg", "rf"):
        result = m.load_json(out / f"{name}__sensitivity.json")
        assert (result["name"], result["level"], result["thresholds"]) == (name, "terrain", THRESHOLDS)
        assert len(sens.summary_table(result)) == 9
        for fit, t in zip(result["fits"], THRESHOLDS):
            assert fit["counts"]["hazard"] == (pi.relabel(index, t)[train] == labels.HAZARD).sum()
            assert fit["n_fit"] < len(train)
        for cell in result["cells"]:
            hazard = (pi.relabel(index, cell["eval_threshold"])[val] == labels.HAZARD).sum()
            assert cell["eval"]["support"]["hazard"] == hazard and cell["eval"]["n"] == len(val)
    assert m.load_json(out / "rf__sensitivity.json")["params"] == {"n_estimators": 20, "n_jobs": 1}
    assert "rf__sensitivity.json" in capsys.readouterr().out


def test_grid_diagonal_is_the_train_classical_run_at_that_threshold(tiny_data, tiny_artifacts, tmp_path):
    """Same flags, same fit rows, same model: cell (t, t) must equal train_classical.py --hazard-threshold t."""
    real_modules_or_skip()
    train_classical = load_script("train_classical")
    flags = ["--artifacts", str(tiny_artifacts), "--data", str(tiny_data.root),
             "--features-cache", str(tmp_path / "features.npy"), "--models", "logreg", "--protocol", "split",
             "--cap-per-image", "3", "--max-fit-rows", "80", "--n-boot", "20", "--jobs", "1"]
    assert load_script().main([*flags, "--out", str(tmp_path / "sensitivity")]) == 0
    grid = m.load_json(tmp_path / "sensitivity" / "logreg__sensitivity.json")
    assert [fit["n_fit"] for fit in grid["fits"]] == [80, 80, 80]  # both the cap and the row limit were in play
    scored_alike = ("n", "support", "argmax", "hazard_curve", "tuned")
    for fit, t in zip(grid["fits"], THRESHOLDS):
        out = tmp_path / f"classical_{t}"
        assert train_classical.main([*flags, "--hazard-threshold", str(t), "--out", str(out)]) == 0
        single = m.load_json(out / "logreg__split.json")
        assert fit["counts"] == single["counts"]["fit"]
        (cell,) = [c for c in grid["cells"] if c["train_threshold"] == c["eval_threshold"] == t]
        assert {key: cell["eval"][key] for key in scored_alike} == {key: single["eval"][key] for key in scored_alike}


def test_scores_that_are_not_probabilities_are_refused(tiny):
    index, _ = tiny
    logits = lambda fit, y, rows: np.tile([2.0, -1.0, 0.5, 0.1], (len(rows), 1))  # noqa: E731
    with pytest.raises(ValueError, match="fit_predict must return probabilities"):
        sens.run_sensitivity(logits, index)
    half = lambda fit, y, rows: np.full((len(rows), 4), 0.125)  # noqa: E731
    with pytest.raises(ValueError, match="summing to 1"):
        sens.run_sensitivity(half, index)


def test_save_result_keeps_a_grid_made_with_other_settings(tiny, tmp_path):
    index, X = tiny
    grid = sens.run_sensitivity(LogregFitPredict(X), index, n_boot=0, name="logreg")
    grid.update(params={}, n_features=int(X.shape[1]), fit_selection={"cap_per_image": None, "max_fit_rows": None})
    path = sens.save_result(grid, tmp_path)
    assert path.name == "logreg__sensitivity.json" and sens.save_result(grid, tmp_path) == path  # a rerun may replace it
    cross_validated = sens.run_sensitivity(LogregFitPredict(X), index, protocol="cv", n_boot=0, name="logreg")
    cross_validated.update(params={}, n_features=int(X.shape[1]),
                           fit_selection={"cap_per_image": None, "max_fit_rows": None})
    with pytest.raises(FileExistsError, match=r"other settings \(protocol\)"):
        sens.save_result(cross_validated, tmp_path)
    assert m.load_json(path)["protocol"] == "split"
    assert sens.save_result(cross_validated, tmp_path, overwrite=True) == path
    assert m.load_json(path)["protocol"] == "cv5"
    with pytest.raises(ValueError, match="file name"):
        sens.save_result({**grid, "name": "runs/logreg"}, tmp_path)
