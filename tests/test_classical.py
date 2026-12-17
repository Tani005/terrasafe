import importlib.util
import pickle
import sys
import types
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

import classical
import labels
import metrics
import patch_index

SMALL_RF = partial(classical.make_random_forest, n_estimators=20, n_jobs=1)
FACTORIES = {"logreg": classical.make_logreg, "rf": SMALL_RF}
CONTRACT_KEYS = {"name", "protocol", "level", "hazard_threshold", "params", "n_features", "footprint", "fit_seconds",
                 "predict_seconds", "predict_ms_per_1k", "counts", "eval"}


@pytest.fixture(scope="module", autouse=True)
def one_blas_thread():
    """The matrices here are tiny: a single BLAS thread is quicker, and stays quick on a busy machine."""
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def data(tiny_index):
    """The tiny index and synthetic features for it: noisy terrain fractions plus two columns of pure noise."""
    index = tiny_index[0]
    rng = np.random.default_rng(0)
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy(dtype=np.float64)
    fractions = counts / counts.sum(axis=1, keepdims=True)
    X = np.hstack([fractions + rng.normal(0, 0.3, fractions.shape), rng.normal(size=(len(index), 2))])
    return index, X.astype(np.float32)


class Recorder:
    """Classifier stand-in that logs the rows it is fitted on and the rows it is asked to predict.

    The last feature column carries each row's position in the index; the other
    columns go to a logistic regression.
    """

    def __init__(self, log):
        self.log = log

    def fit(self, X, y):
        self.model = classical.make_logreg().fit(X[:, :-1], y)
        self.classes_ = self.model.classes_
        self.log.append(("fit", X[:, -1].astype(int)))
        return self

    def predict_proba(self, X):
        self.log.append(("predict", X[:, -1].astype(int)))
        return self.model.predict_proba(X[:, :-1])


def tagged(X):
    """``X`` with the row position appended, for ``Recorder``."""
    return np.column_stack([X, np.arange(len(X))]).astype(np.float32)


def rows(index, *splits):
    return np.flatnonzero(index["split"].isin(splits).to_numpy())


def targets(index, level="terrain", hazard_threshold=0.2):
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy()
    if level == "terrain":
        return labels.terrain_labels(counts, hazard_threshold)
    return labels.tier_labels(counts, hazard_threshold)


def assert_same(actual, expected, tolerance=1e-9):
    """Nested results agree: floats within a tolerance (NaN matches NaN), everything else exactly."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_same(actual[key], expected[key], tolerance)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert_same(a, e, tolerance)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=tolerance, abs=tolerance, nan_ok=True)
    else:
        assert actual == expected


def test_factories_build_fresh_models_with_the_given_settings():
    logreg = classical.make_logreg(C=0.3, max_iter=50, seed=4)
    assert isinstance(logreg, Pipeline) and isinstance(logreg[0], StandardScaler)
    assert list(logreg.named_steps) == ["standardscaler", "logisticregression"]
    clf = logreg[-1]
    assert isinstance(clf, LogisticRegression)
    assert (clf.C, clf.max_iter, clf.class_weight, clf.random_state) == (0.3, 50, "balanced", 4)
    forest = classical.make_random_forest(n_estimators=7, max_depth=3, max_samples=0.5, n_jobs=1, seed=4)
    assert isinstance(forest, RandomForestClassifier)
    assert (forest.n_estimators, forest.max_depth, forest.max_samples) == (7, 3, 0.5)
    assert (forest.n_jobs, forest.random_state) == (1, 4)
    assert (forest.min_samples_leaf, forest.max_features, forest.class_weight) == (5, "sqrt", "balanced_subsample")
    assert classical.MODELS == {"logreg": classical.make_logreg, "rf": classical.make_random_forest}
    assert classical.make_logreg() is not classical.make_logreg()


def test_logreg_is_one_softmax_over_all_classes(data):
    index, X = data
    model = classical.make_logreg().fit(X, targets(index))
    scores = model.decision_function(X)
    softmax = np.exp(scores - scores.max(axis=1, keepdims=True))
    softmax /= softmax.sum(axis=1, keepdims=True)
    assert np.allclose(model.predict_proba(X), softmax)  # one-vs-rest would normalize sigmoids instead


def test_logreg_fit_holds_blas_to_one_thread_and_lets_go_afterwards(data, monkeypatch):
    index, X = data
    inside = []
    plain_fit = LogisticRegression.fit

    def blas_threads():
        return [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"]

    def watched_fit(self, X, y, sample_weight=None):
        inside.append(blas_threads())
        return plain_fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(LogisticRegression, "fit", watched_fit)
    with threadpool_limits(limits=4, user_api="blas"):  # lift this module's own one-thread limit
        before = blas_threads()
        classical.make_logreg().fit(X, targets(index))
        assert blas_threads() == before
    assert len(inside) == 1 and all(n == 1 for n in inside[0])  # an empty list means BLAS cannot be limited here


def test_logreg_is_the_plain_estimator_apart_from_the_threads(data):
    index, X = data
    y, weights = targets(index), np.linspace(0.2, 3.0, len(X))
    settings = {"class_weight": "balanced", "max_iter": 1000, "random_state": 0}
    ours = classical.make_logreg()[-1]
    assert np.array_equal(ours.fit(X, y).coef_, LogisticRegression(**settings).fit(X, y).coef_)
    weighted = LogisticRegression(**settings).fit(X, y, sample_weight=weights).coef_
    assert np.array_equal(ours.fit(X, y, sample_weight=weights).coef_, weighted)
    assert not np.allclose(weighted, LogisticRegression(**settings).fit(X, y).coef_)  # the weights do matter


def test_predict_proba_aligned_gives_zero_to_a_class_the_model_never_saw(data):
    index, X = data
    y = targets(index)
    seen = y != labels.BEDROCK
    model = classical.make_logreg().fit(X[seen], y[seen])
    proba = classical.predict_proba_aligned(model, X, 4)
    assert proba.shape == (len(X), 4) and (proba[:, labels.BEDROCK] == 0).all()
    assert np.array_equal(proba[:, [labels.SOIL, labels.SAND, labels.BIG_ROCK]], model.predict_proba(X))
    assert np.allclose(proba.sum(axis=1), 1)
    with pytest.raises(ValueError, match="class ids"):
        classical.predict_proba_aligned(model, X, 3)  # the model knows class 3


def test_footprint_counts_the_numbers_a_logreg_needs(data):
    index, X = data
    model = classical.make_logreg().fit(X, targets(index))
    n_classes, n_features = 4, X.shape[1]
    n_parameters = n_classes * n_features + n_classes + 2 * n_features  # coefficients, intercepts, scaler mean and scale
    assert classical.model_footprint(model) == {
        "kind": "logreg",
        "n_parameters": n_parameters,
        "bytes_float32": 4 * n_parameters,
        "pickle_bytes": len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)),
    }
    with pytest.raises(NotFittedError):
        classical.model_footprint(classical.make_logreg())


def test_footprint_counts_forest_nodes(data):
    index, X = data
    forest = SMALL_RF().fit(X, targets(index))
    trees = [estimator.tree_ for estimator in forest.estimators_]
    n_nodes = sum(tree.node_count for tree in trees)
    assert classical.RF_NODE_BYTES == 16
    assert classical.model_footprint(forest) == {
        "kind": "rf",
        "n_trees": 20,
        "n_nodes": n_nodes,
        "max_depth": max(tree.max_depth for tree in trees),
        "bytes_estimate": 16 * n_nodes,
        "pickle_bytes": len(pickle.dumps(forest, protocol=pickle.HIGHEST_PROTOCOL)),
    }
    with pytest.raises(NotFittedError):
        classical.model_footprint(SMALL_RF())
    other = classical.model_footprint(Recorder([]).fit(tagged(X), targets(index)))
    assert other["kind"] == "Recorder" and other["pickle_bytes"] > 0


def test_footprint_measures_the_pickle_of_a_large_model():
    """Arrays above 64 KiB reach the byte counter as buffers, not as bytes."""
    rng = np.random.default_rng(0)
    forest = classical.make_random_forest(n_estimators=2, min_samples_leaf=1, n_jobs=1)
    forest.fit(rng.normal(size=(4000, 3)), rng.integers(0, 4, size=4000))
    footprint = classical.model_footprint(forest)
    assert footprint["n_nodes"] > 4000  # 64 bytes per node in scikit-learn: well above 64 KiB per tree
    assert footprint["pickle_bytes"] == len(pickle.dumps(forest, protocol=pickle.HIGHEST_PROTOCOL))


SETTINGS = [{}, {"hazard_threshold": 0.3, "target_recall": 0.6, "seed": 3}]  # the defaults, and everything changed


@pytest.mark.parametrize("settings", SETTINGS, ids=["defaults", "changed"])
@pytest.mark.parametrize("level", ["terrain", "tier"])
@pytest.mark.parametrize("model", ["logreg", "rf"])
def test_run_split_matches_a_direct_fit(data, model, level, settings):
    index, X = data
    result = classical.run_split(FACTORIES[model], X, index, name=model, level=level, n_boot=30, params={"note": 1},
                                 **settings)
    hazard_threshold, target_recall = settings.get("hazard_threshold", 0.2), settings.get("target_recall", 0.95)
    train, val = rows(index, "train"), rows(index, "val")
    y, y_tier = targets(index, level, hazard_threshold), targets(index, "tier", hazard_threshold)
    proba = FACTORIES[model]().fit(X[train], y[train]).predict_proba(X[val])  # every class is in train: columns line up
    tier_proba = metrics.collapse_to_tiers(proba) if level == "terrain" else proba
    groups = patch_index.bootstrap_groups(index.iloc[val])
    scoring = {"target_recalls": (target_recall,), "n_boot": 30, "seed": settings.get("seed", 0)}
    assert_same(result["eval"], metrics.evaluate(y_tier[val], tier_proba, groups=groups, **scoring))
    assert result["eval"]["argmax"]["accuracy"] > 0.6 and result["eval"]["transferred"] is None

    assert CONTRACT_KEYS | {"eval_strict"} <= set(result)
    assert (result["name"], result["protocol"], result["level"]) == (model, "split", level)
    assert (result["hazard_threshold"], result["target_recall"]) == (hazard_threshold, target_recall)
    assert (result["train_split"], result["eval_split"]) == ("train", "val")
    assert result["params"] == {"note": 1} and result["n_features"] == X.shape[1]
    assert result["counts"] == {"fit": labels.tier_counts(y_tier[train]), "eval": labels.tier_counts(y_tier[val])}
    assert result["counts"]["eval"] == result["eval"]["support"]
    assert result["footprint"]["kind"] == model and result["fit_seconds"] > 0 and result["predict_seconds"] > 0
    assert result["predict_ms_per_1k"] == pytest.approx(1e6 * result["predict_seconds"] / len(val))
    if level == "terrain":
        expected = metrics.evaluate(y[val], proba, class_names=labels.TERRAIN, target_recalls=(target_recall,), n_boot=0)
        assert_same(result["eval_terrain"], expected)
        assert result["eval_terrain"]["classes"] == list(labels.TERRAIN) and result["eval_terrain"]["ci"] is None
        assert result["eval_terrain"]["support"]["big_rock"] == result["eval"]["support"]["hazard"]
    else:
        assert "eval_terrain" not in result


def test_run_split_strict_evaluation_drops_rows_at_positions_seen_in_fitting(data):
    index, X = data
    result = classical.run_split(classical.make_logreg, X, index, name="logreg", threshold=0.3, n_boot=30)
    train, val = rows(index, "train"), rows(index, "val")
    seen = patch_index.at_seen_position(index.iloc[val], index.iloc[train])
    strict = dict(result["eval_strict"])
    assert 0 < strict.pop("n_dropped") == seen.sum() < len(val)
    assert strict.pop("n_dropped_images") == index["image_id"].iloc[val[seen]].nunique()
    assert strict["n"] == len(val) - seen.sum() and strict["transferred"]["threshold"] == 0.3

    y_tier = targets(index, "tier")
    model = classical.make_logreg().fit(X[train], targets(index)[train])
    tier_proba = metrics.collapse_to_tiers(model.predict_proba(X[val]))
    groups = patch_index.bootstrap_groups(index.iloc[val])
    kept = ~seen
    expected = metrics.evaluate(y_tier[val][kept], tier_proba[kept], groups=groups[kept], threshold=0.3, n_boot=30)
    assert_same(strict, expected)
    assert_same(result["eval"], metrics.evaluate(y_tier[val], tier_proba, groups=groups, threshold=0.3, n_boot=30))

    # Fitted only on rows away from every validation position, nothing is dropped.
    away = train[~patch_index.at_seen_position(index.iloc[train], index.iloc[val])]
    result = classical.run_split(classical.make_logreg, X, index, name="logreg", fit_positions=away, n_boot=0)
    assert result["eval_strict"]["n_dropped"] == 0 and result["eval_strict"]["n"] == len(val)


def test_run_split_on_other_splits(data):
    index, X = data
    y_tier = targets(index, "tier", 0.3)
    for eval_split in ("test", "test_mer"):
        result = classical.run_split(classical.make_logreg, X, index, name="logreg", train_split="val",
                                     eval_split=eval_split, hazard_threshold=0.3, n_boot=0)
        assert result["counts"] == {"fit": labels.tier_counts(y_tier[rows(index, "val")]),
                                    "eval": labels.tier_counts(y_tier[rows(index, eval_split)])}
        assert (result["train_split"], result["eval_split"]) == ("val", eval_split)
        assert result["eval_strict"]["n_dropped"] == 0  # test stops are new ground; MER images carry no position
    for split in ("val", "test"):  # the threshold moves labels in both of these splits
        assert (y_tier != targets(index, "tier"))[rows(index, split)].any()


def test_fit_positions_thin_the_fit_rows_and_never_the_evaluation_rows(data):
    index, X = data
    log = []
    allowed = np.arange(0, len(index), 3)  # every third row, from every split
    result = classical.run_split(lambda: Recorder(log), tagged(X), index, name="recorder", fit_positions=allowed,
                                 n_boot=0)
    (_, fitted), (_, predicted) = log
    train, val = rows(index, "train"), rows(index, "val")
    assert fitted.tolist() == np.intersect1d(allowed, train).tolist() and 0 < len(fitted) < len(train)
    assert predicted.tolist() == val.tolist()
    assert result["counts"]["fit"] == labels.tier_counts(targets(index, "tier")[fitted])
    assert result["eval"]["n"] == len(val)

    for bad in ([len(index)], [-1], np.ones(len(index), dtype=bool), [[0, 1]], [0.5]):
        with pytest.raises(ValueError, match="fit_positions"):
            classical.run_split(classical.make_logreg, X, index, name="logreg", fit_positions=bad)
    for nothing_to_fit in (val, []):
        with pytest.raises(ValueError, match="no rows to fit"):
            classical.run_split(classical.make_logreg, X, index, name="logreg", fit_positions=nothing_to_fit)


@pytest.mark.parametrize("model", ["logreg", "rf"])
def test_hazard_missing_from_the_fit_rows(data, model, tmp_path):
    """A model that never saw hazard gives it probability zero and the result still makes sense."""
    index, X = data
    without_hazard = np.flatnonzero(targets(index) != labels.BIG_ROCK)
    result = classical.run_split(FACTORIES[model], X, index, name=model, fit_positions=without_hazard, n_boot=30)
    scored = result["eval"]
    assert result["counts"]["fit"]["hazard"] == 0 and scored["support"]["hazard"] > 0
    assert scored["argmax"]["hazard_recall"] == 0 and scored["argmax"]["alert_rate"] == 0
    assert scored["hazard_curve"]["auprc"] == pytest.approx(scored["hazard_curve"]["prevalence"])
    tuned = scored["tuned"][0]  # reaching the target recall now means flagging every patch
    assert (tuned["threshold"], tuned["recall"], tuned["alert_rate"]) == (0, 1, 1)
    assert np.array(result["eval_terrain"]["argmax"]["confusion"])[:, labels.BIG_ROCK].sum() == 0
    text = classical.save_result(result, tmp_path).read_text()
    assert "NaN" not in text
    assert classical.load_results(tmp_path)[0]["eval"]["argmax"]["hazard_precision"] is None  # undefined, stored as null


@pytest.mark.parametrize("level, missing", [("terrain", labels.SAND), ("tier", labels.SAFE)])
def test_another_class_missing_keeps_the_columns_in_place(data, level, missing):
    index, X = data
    y = targets(index, level)
    result = classical.run_split(classical.make_logreg, X, index, name="logreg", level=level,
                                 fit_positions=np.flatnonzero(y != missing), n_boot=0)
    train, val = rows(index, "train"), rows(index, "val")
    fit = train[y[train] != missing]
    model = classical.make_logreg().fit(X[fit], y[fit])
    proba = np.insert(model.predict_proba(X[val]), missing, 0.0, axis=1)  # put the unseen class back by hand
    tier_proba = metrics.collapse_to_tiers(proba) if level == "terrain" else proba
    groups = patch_index.bootstrap_groups(index.iloc[val])
    assert_same(result["eval"], metrics.evaluate(targets(index, "tier")[val], tier_proba, groups=groups, n_boot=0))
    assert result["eval"]["argmax"]["hazard_recall"] > 0
    if level == "tier":
        assert np.array(result["eval"]["argmax"]["confusion"])[:, labels.SAFE].sum() == 0
    else:
        assert np.array(result["eval_terrain"]["argmax"]["confusion"])[:, labels.SAND].sum() == 0


def hand_folds(index):
    in_cv = index["split"].isin(["train", "val"]).to_numpy()
    fold_of_window = patch_index.window_folds(10, 5)
    return in_cv, np.array([fold_of_window[w] if use else -1 for w, use in zip(index["window"], in_cv)])


def test_cv_folds_follow_the_time_windows(data):
    index, X = data
    fold = classical.cv_fold_ids(index, 5)
    in_cv, by_hand = hand_folds(index)
    assert (fold == by_hand).all() and set(fold[in_cv]) == set(range(5))
    assert ((fold == 0) == (index["split"] == "val").to_numpy()).all()  # fold 0 is the validation split
    window = index["window"].to_numpy()
    assert all(len(set(fold[window == w])) == 1 for w in range(10))  # a window is never split across folds

    log = []
    result = classical.run_cv(lambda: Recorder(log), tagged(X), index, name="recorder", n_boot=0)
    assert result["protocol"] == "cv5" and [record["fold"] for record in result["folds"]] == list(range(5))
    assert [kind for kind, _ in log] == ["fit", "predict"] * 5  # one fit per round
    assert result["folds"][0]["windows"] == sorted(patch_index.validation_windows(10))
    assert sorted(w for record in result["folds"] for w in record["windows"]) == list(range(10))
    predicted_all = []
    for k, record in enumerate(result["folds"]):
        fitted, predicted = log[2 * k][1], log[2 * k + 1][1]
        assert set(fitted) == set(np.flatnonzero(in_cv & (fold != k)))  # every other fold, nothing of fold k
        assert sorted(predicted) == np.flatnonzero(fold == k).tolist()
        assert (record["n_fit"], record["n_eval"]) == (len(fitted), (fold == k).sum())
        predicted_all.extend(predicted)
    # Each train/val row is predicted exactly once, by a model that did not see its window. No test row is touched.
    assert np.bincount(predicted_all, minlength=len(index)).tolist() == in_cv.astype(int).tolist()
    assert sum(record["n_eval"] for record in result["folds"]) == result["eval"]["n"] == in_cv.sum()
    # Round 0 is the split protocol: the model fitted on the training split, scoring validation.
    assert set(log[0][1]) == set(rows(index, "train")) and sorted(log[1][1]) == rows(index, "val").tolist()
    assert result["predict_ms_per_1k"] == pytest.approx(1e6 * result["predict_seconds"] / in_cv.sum())
    assert result["eval"]["support"] == result["counts"]["eval"] == labels.tier_counts(targets(index, "tier")[in_cv])
    assert result["counts"]["fit"] == result["counts"]["eval"]


def test_fold_thresholds_use_only_the_other_folds():
    rng = np.random.default_rng(0)
    n = 2000
    fold = rng.integers(0, 5, size=n)
    is_hazard = rng.random(n) < 0.1
    score = np.round(rng.random(n) + 0.4 * is_hazard, 2)  # rounding makes ties
    for target in (0.5, 0.9, 0.95, 1.0):
        got = classical.fold_thresholds(score, is_hazard, fold, target)
        for k in range(5):
            other = fold != k
            assert got[k] == metrics.threshold_for_recall(is_hazard[other], score[other], target)["threshold"]
    # Weighted: the same as repeating each sample by its weight.
    weights = rng.integers(0, 4, size=n).astype(float)
    repeated = np.repeat(np.arange(n), weights.astype(int))
    assert np.array_equal(classical.fold_thresholds(score, is_hazard, fold, 0.9, weights=weights),
                          classical.fold_thresholds(score[repeated], is_hazard[repeated], fold[repeated], 0.9))
    # Changing fold 2's own hazard scores leaves its threshold alone and moves the others.
    before = classical.fold_thresholds(score, is_hazard, fold, 0.9)
    after = classical.fold_thresholds(np.where((fold == 2) & is_hazard, 0.0, score), is_hazard, fold, 0.9)
    assert after[2] == before[2] and (np.delete(after, 2) < np.delete(before, 2)).all()
    assert np.isnan(classical.fold_thresholds(score, is_hazard & (fold == 3), fold, 0.9)[3])  # no hazard elsewhere


def test_transferred_bootstrap_matches_explicit_resampling():
    """Resample windows by hand, choose every fold's threshold again, and get the same intervals."""
    rng = np.random.default_rng(1)
    window = np.repeat(np.arange(20), 150)
    fold = window % 5
    is_hazard = rng.random(len(window)) < 0.08
    score = np.round(rng.random(len(window)) + 0.5 * is_hazard, 2)
    got = classical._transferred_bootstrap(score, is_hazard, fold, window, 0.9, n_boot=40, confidence=0.9, seed=3)
    assert (got["n_groups"], got["n_hazard_groups"], got["n_boot"]) == (20, 20, 40)

    draws = np.random.default_rng(3).multinomial(20, np.full(20, 1 / 20), size=40)
    values = {"recall": [], "precision": [], "alert_rate": []}
    for draw in draws:
        picked = np.concatenate([np.tile(np.flatnonzero(window == w), int(count)) for w, count in enumerate(draw)])
        s, h, f = score[picked], is_hazard[picked], fold[picked]
        caught = flagged = 0
        for k in range(5):
            if not h[f != k].any():
                continue
            threshold = metrics.threshold_for_recall(h[f != k], s[f != k], 0.9)["threshold"]
            flagged += (s[f == k] >= threshold).sum()
            caught += ((s[f == k] >= threshold) & h[f == k]).sum()
        values["recall"].append(caught / h.sum())
        values["precision"].append(caught / flagged)
        values["alert_rate"].append(flagged / len(picked))
    for key, replicate in values.items():
        assert got[key] == pytest.approx(np.quantile(replicate, [0.05, 0.95]).tolist(), abs=1e-12), key
    assert "recall" not in classical._transferred_bootstrap(score, is_hazard, fold, window, 0.9, 0, 0.9, 3)


@pytest.mark.parametrize("settings", SETTINGS, ids=["defaults", "changed"])
@pytest.mark.parametrize("level", ["terrain", "tier"])
@pytest.mark.parametrize("model", ["logreg", "rf"])
def test_run_cv_matches_cross_validation_written_out_by_hand(data, model, level, settings):
    index, X = data
    result, held_out = classical.run_cv(FACTORIES[model], X, index, name=model, level=level, n_boot=30,
                                        return_predictions=True, **settings)
    hazard_threshold, target_recall = settings.get("hazard_threshold", 0.2), settings.get("target_recall", 0.95)
    seed = settings.get("seed", 0)

    in_cv, fold_all = hand_folds(index)
    y, y_tier_all = targets(index, level, hazard_threshold), targets(index, "tier", hazard_threshold)
    to_tiers = metrics.collapse_to_tiers if level == "terrain" else np.asarray
    pooled = np.zeros((len(index), y.max() + 1))
    seen = np.zeros(len(index), dtype=bool)
    for k in range(5):
        fit, scored = np.flatnonzero(in_cv & (fold_all != k)), np.flatnonzero(fold_all == k)
        fitted = FACTORIES[model]().fit(X[fit], y[fit])
        pooled[scored] = fitted.predict_proba(X[scored])
        seen[scored] = patch_index.at_seen_position(index.iloc[scored], index.iloc[fit])
    fold, window = fold_all[in_cv], index["window"].to_numpy()[in_cv]
    y_tier, tier_proba = y_tier_all[in_cv], to_tiers(pooled[in_cv])
    is_hazard, score = y_tier == labels.HAZARD, tier_proba[:, -1]

    # Fold k's threshold reaches the target on the held-out scores of the other four folds.
    thresholds = [metrics.threshold_for_recall(is_hazard[fold != k], score[fold != k], target_recall)["threshold"]
                  for k in range(5)]
    flagged = score >= np.array(thresholds)[fold]
    decisions = np.where(flagged, labels.HAZARD, tier_proba[:, :2].argmax(axis=1))
    for k, record in enumerate(result["folds"]):
        own = metrics.evaluate(y_tier[fold == k], tier_proba[fold == k], target_recalls=(target_recall,),
                               threshold=thresholds[k], n_boot=0)
        expected = {
            "threshold": thresholds[k],
            "auprc": own["hazard_curve"]["auprc"],
            "hazard_share": float(is_hazard[fold == k].mean()),
            "macro_f1": own["argmax"]["macro_f1"],
            "hazard_recall": own["argmax"]["hazard_recall"],
            "hazard_precision": own["argmax"]["hazard_precision"],
            "tuned": {key: own["tuned"][0][key] for key in ("recall", "precision", "alert_rate", "threshold")},
            "transferred": {key: own["transferred"][key] for key in ("recall", "precision", "alert_rate", "missed")},
        }
        assert_same({key: record[key] for key in expected}, expected)
        assert record["tuned"]["recall"] >= target_recall
        assert record["n_hazard_eval"] == is_hazard[fold == k].sum() and len(record["budgets"]) == 3

    scoring = {"target_recalls": (target_recall,), "n_boot": 30, "seed": seed}
    assert_same(result["eval"], metrics.evaluate(y_tier, tier_proba, groups=window, **scoring))
    assert result["eval"]["transferred"] is None and result["eval"]["ci"]["n_groups"] == 10

    def point(keep):
        caught = (is_hazard & flagged & keep).sum()
        return {"recall": caught / (is_hazard & keep).sum(), "precision": caught / (flagged & keep).sum(),
                "alert_rate": (flagged & keep).sum() / keep.sum(), "missed": int((is_hazard & keep).sum() - caught)}

    everything = np.ones(len(fold), dtype=bool)
    transferred = result["transferred"]
    assert_same({key: transferred[key] for key in point(everything)}, point(everything))
    assert transferred["thresholds"] == pytest.approx(thresholds)
    assert_same(transferred["summary"], metrics.summarize(metrics.confusion_matrix(y_tier, decisions)))
    assert transferred["summary"]["hazard_recall"] == pytest.approx(transferred["recall"])
    assert transferred["missed"] == sum(record["transferred"]["missed"] for record in result["folds"])
    assert_same(transferred["ci"], classical._transferred_bootstrap(score, is_hazard, fold, window, target_recall,
                                                                    30, 0.95, seed))
    assert transferred["ci"]["recall"][0] <= transferred["recall"] <= transferred["ci"]["recall"][1]

    strict = result["transferred_strict"]
    assert strict["n_dropped"] == seen[in_cv].sum() > 0
    assert strict["n_dropped_images"] == index["image_id"][in_cv][seen[in_cv]].nunique()
    assert strict["n_dropped_hazard"] == (is_hazard & seen[in_cv]).sum()
    assert_same({key: strict[key] for key in point(everything)}, point(~seen[in_cv]))
    unselected = result["transferred_unselected"]  # folds 1 to 4: never used to choose anything
    assert_same({key: unselected[key] for key in point(everything)}, point(fold > 0))
    assert result["final_threshold"] == metrics.threshold_for_recall(is_hazard, score, target_recall)["threshold"]

    assert [w["window"] for w in result["windows"]] == list(range(10))
    for w in result["windows"]:
        here = window == w["window"]
        assert (w["n"], w["n_hazard"], w["fold"]) == (here.sum(), is_hazard[here].sum(), fold[here][0])
        assert w["flagged_share"] == pytest.approx(flagged[here].mean())
        assert w["missed"] == (is_hazard & ~flagged)[here].sum()
        if w["n_hazard"]:
            assert w["recall"] == pytest.approx((is_hazard & flagged)[here].sum() / is_hazard[here].sum())
    assert sum(w["missed"] for w in result["windows"]) == transferred["missed"]
    assert result["window_spread"] == classical.window_spread(result["windows"])

    assert held_out["positions"].tolist() == np.flatnonzero(in_cv).tolist()
    assert np.allclose(held_out["tier_proba"], tier_proba, atol=1e-6) and held_out["tier_proba"].dtype == np.float32
    assert CONTRACT_KEYS | {"folds", "transferred", "windows", "bootstrap_unit"} <= set(result)
    assert (result["level"], result["hazard_threshold"]) == (level, hazard_threshold)
    assert (result["target_recall"], result["n_features"], result["params"]) == (target_recall, X.shape[1], {})
    assert result["footprint"] == classical.model_footprint(fitted)  # the last round's model
    assert result["fit_seconds"] > 0 and result["predict_ms_per_1k"] > 0
    if level == "terrain":
        expected = metrics.evaluate(y[in_cv], pooled[in_cv], class_names=labels.TERRAIN,
                                    target_recalls=(target_recall,), n_boot=0)
        assert_same(result["eval_terrain"], expected)
    else:
        assert "eval_terrain" not in result


def test_window_spread_summarizes_the_hazard_rich_windows():
    windows = [{"window": w, "n": 100, "n_hazard": n, "recall": r, "flagged_share": s, "missed": 0}
               for w, (n, r, s) in enumerate([(50, 0.98, 0.2), (60, 0.70, 0.9), (45, 0.92, 0.4), (3, 0.0, 0.05),
                                              (0, float("nan"), 0.5)])]
    spread = classical.window_spread(windows, min_hazard=40)
    assert spread["n_windows"] == 3 and spread["recall_min"] == 0.70 and spread["recall_max"] == 0.98
    assert spread["recall_quartiles"][1] == 0.92 and spread["n_windows_below_0.90"] == 1
    assert spread["worst_window"] == {"window": 1, "n_hazard": 60, "recall": 0.70, "flagged_share": 0.9}
    assert (spread["flagged_share_min"], spread["flagged_share_max"]) == (0.05, 0.9)  # over every window
    assert classical.window_spread(windows, min_hazard=1000) == {"min_hazard": 1000, "n_windows": 0}


def test_cv_fit_positions_thin_only_the_fit_rows(data):
    index, X = data
    log = []
    allowed = np.arange(0, len(index), 2)
    result = classical.run_cv(lambda: Recorder(log), tagged(X), index, name="recorder", fit_positions=allowed,
                              n_boot=0)
    full = classical.run_cv(lambda: Recorder([]), tagged(X), index, name="recorder", n_boot=0)
    fold = classical.cv_fold_ids(index)
    for k, (record, unthinned) in enumerate(zip(result["folds"], full["folds"])):
        fitted = log[2 * k][1]
        assert set(fitted) == set(allowed) & set(np.flatnonzero((fold >= 0) & (fold != k)))
        assert record["n_fit"] == len(fitted) < unthinned["n_fit"]
        assert record["n_eval"] == unthinned["n_eval"]
    assert result["counts"]["eval"] == full["counts"]["eval"]
    assert sum(result["counts"]["fit"].values()) == (fold[allowed] >= 0).sum()


def test_run_forward_fits_on_the_past_and_scores_the_future(data):
    index, X = data
    log = []
    result = classical.run_forward(lambda: Recorder(log), tagged(X), index, name="recorder", n_boot=20)
    in_cv = index["split"].isin(["train", "val"]).to_numpy()
    window = index["window"].to_numpy()
    fit, calibration = np.flatnonzero(in_cv & (window < 6)), np.flatnonzero(in_cv & (window >= 6) & (window < 8))
    scored = np.flatnonzero(in_cv & (window >= 8))
    (_, fitted), (_, predicted) = log
    assert fitted.tolist() == fit.tolist() and predicted.tolist() == np.concatenate([calibration, scored]).tolist()
    assert (result["fit_windows"], result["calibration_windows"], result["eval_windows"]) == ([0, 5], [6, 7], [8, 9])
    assert result["protocol"] == "forward" and result["eval"]["n"] == len(scored)

    y, y_tier = targets(index), targets(index, "tier")
    model = classical.make_logreg().fit(X[fit], y[fit])
    cal_proba = metrics.collapse_to_tiers(model.predict_proba(X[calibration]))
    threshold = metrics.threshold_for_recall(y_tier[calibration] == labels.HAZARD, cal_proba[:, -1], 0.95)["threshold"]
    direct = classical.run_forward(classical.make_logreg, X, index, name="logreg", n_boot=20)
    assert direct["threshold"] == pytest.approx(threshold)
    eval_proba = metrics.collapse_to_tiers(model.predict_proba(X[scored]))
    expected = metrics.evaluate(y_tier[scored], eval_proba, groups=window[scored], threshold=threshold, n_boot=20)
    assert_same(direct["eval"], expected)
    assert direct["eval"]["transferred"]["threshold_source"] == metrics.TRANSFERRED_SOURCE
    assert [w["window"] for w in direct["windows"]] == [8, 9]
    assert direct["counts"]["calibration"] == labels.tier_counts(y_tier[calibration])

    custom = classical.run_forward(classical.make_logreg, X, index, name="logreg", n_fit_windows=4,
                                   n_calibration_windows=3, n_boot=0)
    assert (custom["fit_windows"], custom["calibration_windows"], custom["eval_windows"]) == ([0, 3], [4, 6], [7, 9])
    for bad in ({"n_fit_windows": 0}, {"n_fit_windows": 9, "n_calibration_windows": 1}, {"n_calibration_windows": 0}):
        with pytest.raises(ValueError, match="cannot cut"):
            classical.run_forward(classical.make_logreg, X, index, name="logreg", **bad)


def test_compare_models_pairs_two_sets_of_held_out_predictions(data, tmp_path):
    index, X = data
    _, logreg = classical.run_cv(classical.make_logreg, X, index, name="logreg", n_boot=0, return_predictions=True)
    _, forest = classical.run_cv(SMALL_RF, X, index, name="rf", n_boot=0, return_predictions=True)
    stored = classical.load_predictions(classical.save_predictions(logreg, tmp_path / "held_out" / "logreg.npz"))
    assert np.array_equal(stored["positions"], logreg["positions"])
    assert np.array_equal(stored["tier_proba"], logreg["tier_proba"])

    comparison = classical.compare_models(index, stored, forest, n_boot=40, seed=2)
    cv_rows = index.iloc[logreg["positions"]]
    expected = metrics.compare(targets(index, "tier")[logreg["positions"]], logreg["tier_proba"], forest["tier_proba"],
                               cv_rows["window"].to_numpy(), n_boot=40, seed=2)
    assert_same(comparison, expected)
    assert comparison["n_groups"] == 10 and comparison["auprc"]["difference"] == pytest.approx(
        comparison["auprc"]["b"] - comparison["auprc"]["a"])
    _, validation_only = classical.run_split(classical.make_logreg, X, index, name="logreg", n_boot=0,
                                             return_predictions=True)
    assert validation_only["positions"].tolist() == rows(index, "val").tolist()
    with pytest.raises(ValueError, match="different patches"):
        classical.compare_models(index, logreg, validation_only)


class PixelModel:
    """Stand-in for a model that reads pixels: mean brightness of a patch into a logistic regression."""

    def fit(self, X, y):
        assert X.ndim == 3
        self.model = classical.make_logreg().fit(X.reshape(len(X), -1).mean(axis=1, keepdims=True), y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X.reshape(len(X), -1).mean(axis=1, keepdims=True))


def test_a_pixel_model_runs_through_the_same_protocols(tiny_data, tiny_index):
    """The CNN's way in: a pixel array aligned with the index, and an object with fit / predict_proba / classes_."""
    patch_store = pytest.importorskip("patch_store")
    index = tiny_index[0]
    pixels = patch_store.load_patches(index, tiny_data.root, patch_size=32, n_jobs=1)
    assert pixels.shape == (len(index), 32, 32)
    split = classical.run_split(PixelModel, pixels, index, name="pixels", n_boot=0)
    cv = classical.run_cv(PixelModel, pixels, index, name="pixels", n_boot=0)
    forward = classical.run_forward(PixelModel, pixels, index, name="pixels", n_boot=0)
    assert split["n_features"] == cv["n_features"] == forward["n_features"] == 32 * 32
    # brightness tracks the terrain class in the fixture images, so even this model beats chance on tiers
    assert cv["eval"]["argmax"]["accuracy"] > 0.5 and cv["eval"]["n"] == index["split"].isin(["train", "val"]).sum()
    assert cv["footprint"]["kind"] == "PixelModel"
    with pytest.raises(ValueError, match="aligned"):
        classical.run_split(PixelModel, pixels[:-1], index, name="pixels")
    with pytest.raises(ValueError, match="aligned"):
        classical.run_split(PixelModel, np.zeros(len(index)), index, name="pixels")


def test_run_cv_and_run_split_reject_what_they_cannot_run(data):
    index, X = data
    run = partial(classical.run_cv, classical.make_logreg, name="logreg", n_boot=0)
    with pytest.raises(ValueError, match="at least 2 folds"):
        run(X, index, n_folds=1)
    with pytest.raises(ValueError, match="divide"):
        run(X, index, n_folds=3)  # 10 windows
    test_only = index["split"].isin(["test", "test_mer"]).to_numpy()
    with pytest.raises(ValueError, match="no train or val rows"):
        run(X[test_only], index[test_only])
    with pytest.raises(ValueError, match="time windows"):
        run(X[index["window"] != 4], index[index["window"] != 4])
    fold = classical.cv_fold_ids(index)
    with pytest.raises(ValueError, match="no rows to fit on in round"):
        run(X, index, fit_positions=np.flatnonzero(fold == 0))  # round 0 fits on everything but fold 0

    # With hazard patches in one fold only, that fold's threshold has nothing to be chosen on. Say so before fitting.
    stripped = index.copy()
    elsewhere = fold != 2
    stripped.loc[elsewhere, "n_soil"] += stripped.loc[elsewhere, "n_big_rock"]
    stripped.loc[elsewhere, "n_big_rock"] = 0
    log = []
    with pytest.raises(ValueError, match="no hazard patch outside fold 2"):
        classical.run_cv(lambda: Recorder(log), tagged(X), stripped, name="recorder")
    assert log == []

    for runner in (classical.run_cv, classical.run_split, classical.run_forward):
        with pytest.raises(ValueError, match="aligned"):
            runner(classical.make_logreg, X[:-1], index, name="logreg")
        with pytest.raises(ValueError, match="level"):
            runner(classical.make_logreg, X, index, name="logreg", level="pixel")
    with pytest.raises(ValueError, match="no rows to evaluate"):
        classical.run_split(classical.make_logreg, X, index, name="logreg", eval_split="holdout")
    with pytest.raises(ValueError, match="no rows to fit"):
        classical.run_split(classical.make_logreg, X, index, name="logreg", train_split="holdout")


def test_results_survive_a_json_round_trip(data, tmp_path):
    index, X = data
    split = classical.run_split(classical.make_logreg, X, index, name="logreg", n_boot=30, threshold=0.25,
                                params={"C": 1.0, "class_weight": {0: 1, 3: 20}, "max_depth": None})
    cv = classical.run_cv(SMALL_RF, X, index, name="rf", level="tier", n_boot=30)
    out = tmp_path / "results" / "classical"
    paths = [classical.save_result(result, out) for result in (split, cv)]
    assert [path.name for path in paths] == ["logreg__split.json", "rf__cv5.json"]
    assert classical.load_results(out) == [metrics.to_jsonable(split), metrics.to_jsonable(cv)]
    assert classical.load_results(out)[0]["params"] == {"C": 1.0, "class_weight": {"0": 1, "3": 20}, "max_depth": None}

    (out / "notes__sensitivity.json").write_text('{"name": "rf", "cells": []}')  # another module's file is skipped
    assert [result["protocol"] for result in classical.load_results(out)] == ["split", "cv5"]
    assert classical.load_results(tmp_path / "nowhere") == []
    with pytest.raises(ValueError, match="file name"):
        classical.save_result({**split, "name": "runs/logreg"}, out)


def test_stored_predictions_are_scored_on_a_stretch_of_windows_by_itself(data, tiny_artifacts, tmp_path, capsys):
    """scripts/score_windows.py: what the forward check is set beside, at an equal share flagged."""
    index, X = data
    _, held_out = classical.run_cv(classical.make_logreg, X, index, name="logreg", n_boot=0, return_predictions=True)
    classical.save_predictions(held_out, tmp_path / "held_out" / "logreg__cv5.npz", {"name": "logreg"})
    spec = importlib.util.spec_from_file_location(
        "score_windows", Path(__file__).resolve().parents[1] / "scripts" / "score_windows.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    common = ["logreg", "--artifacts", str(tiny_artifacts), "--predictions", str(tmp_path / "held_out"),
              "--out", str(tmp_path / "late")]
    assert cli.main(common) == 0
    saved = metrics.load_json(tmp_path / "late" / "logreg__cv5.json")
    forward = classical.run_forward(classical.make_logreg, X, index, name="logreg", n_boot=0)
    assert saved["windows"] == forward["eval_windows"] == [8, 9]  # the default is the stretch the forward check scores
    assert "eval" not in saved and saved["protocol"] == "windows"  # so that no figure or table takes it for a model run

    rows = index.iloc[held_out["positions"]]
    inside = rows["window"].isin([8, 9]).to_numpy()
    is_hazard = targets(index, "tier")[held_out["positions"]][inside] == labels.HAZARD
    score = held_out["tier_proba"][inside, -1]
    assert saved["scored"]["n"] == int(inside.sum()) == forward["eval"]["n"]
    assert saved["scored"]["n_hazard"] == int(is_hazard.sum())
    for entry in saved["scored"]["budgets"]:  # ranked among the patches of these windows only
        assert entry["recall"] == pytest.approx(metrics.recall_at_alert_rate(is_hazard, score, entry["alert_rate"]))
    assert saved["scored"]["auprc"] == pytest.approx(metrics.hazard_curve(is_hazard, score)["auprc"])
    assert "windows 8 to 9" in capsys.readouterr().out

    assert cli.main(common + ["--windows", "2", "5"]) == 0
    assert metrics.load_json(tmp_path / "late" / "logreg__cv5.json")["scored"]["n"] == int(rows["window"].between(2, 5).sum())
    for bad in (["--windows", "40", "41"], ["--predictions", str(tmp_path / "nowhere")]):
        with pytest.raises(SystemExit):
            cli.main(common + bad)


def load_cli():
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_classical.py"
    spec = importlib.util.spec_from_file_location("train_classical", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def feature_modules(monkeypatch):
    """Stand-ins for ``patch_store`` and ``features`` that can only serve features from the cache file.

    They replace the real modules for one test, so the command line cannot read
    an image even by accident and the test does not depend on how those modules
    work inside. Returns the list of ``compute_features`` calls.
    """
    calls = []

    def compute_features(index, feature_fn, data_root=None, *, patch_size=128, n_jobs=None, cache_path=None,
                         feature_names=None):
        calls.append({"n": len(index), "feature_fn": feature_fn, "data_root": data_root, "patch_size": patch_size,
                      "n_jobs": n_jobs, "cache_path": cache_path, "feature_names": feature_names})
        return np.load(cache_path)

    def cap_per_image(index, max_per_image=20, *, keep_label=labels.HAZARD, seed=0):
        rng = np.random.default_rng(seed)
        kept = (index["label"] == keep_label).to_numpy()
        others = pd.Series(np.flatnonzero(~kept)).groupby(index["image_id"].to_numpy()[~kept])
        for _, positions in others:
            kept[rng.permutation(positions.to_numpy())[:max_per_image]] = True
        return np.flatnonzero(kept)

    def extract_features(patches):
        raise AssertionError("the command-line test must not compute features")

    store, features = types.ModuleType("patch_store"), types.ModuleType("features")
    store.compute_features, store.cap_per_image = compute_features, cap_per_image
    features.extract_features, features.FEATURE_NAMES = extract_features, [f"synthetic_{i}" for i in range(6)]
    features.FEATURE_GROUPS = {"first": features.FEATURE_NAMES[:2], "second": features.FEATURE_NAMES[2:]}

    def group_columns(*groups):
        unknown = [group for group in groups if group not in features.FEATURE_GROUPS]
        if unknown:
            raise KeyError(f"unknown feature groups {unknown}")
        return np.array([i for i, name in enumerate(features.FEATURE_NAMES)
                         if any(name in features.FEATURE_GROUPS[group] for group in groups)])

    features.group_columns = group_columns
    monkeypatch.setitem(sys.modules, "patch_store", store)
    monkeypatch.setitem(sys.modules, "features", features)
    return calls


def test_cli_end_to_end_from_a_feature_cache(data, tiny_artifacts, feature_modules, tmp_path, capsys):
    index, X = data
    cache = tmp_path / "cache" / "features.npy"
    cache.parent.mkdir()
    np.save(cache, X)
    out = tmp_path / "results"
    common = ["--artifacts", str(tiny_artifacts), "--data", str(tmp_path / "no_images_here"),
              "--features-cache", str(cache), "--out", str(out), "--n-boot", "20", "--jobs", "1",
              "--predictions", str(tmp_path / "held_out")]
    cli = load_cli()

    assert cli.main(common + ["--set", "n_estimators=20", "--set", "C=0.5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:2] for line in lines[1:3]] == [["logreg", "split"], ["rf", "split"]] and len(lines) == 4
    assert all(word in lines[1] for word in ("AUPRC", "R@10%", "argmax", "tuned", "transferred", "flag", "fit"))
    call = feature_modules[0]
    assert (call["n"], call["patch_size"], call["n_jobs"]) == (len(index), 32, 1)
    assert call["feature_fn"] is sys.modules["features"].extract_features
    assert call["feature_names"] == sys.modules["features"].FEATURE_NAMES
    assert Path(call["cache_path"]) == cache and Path(call["data_root"]) == tmp_path / "no_images_here"

    assert sorted(path.name for path in out.iterdir()) == ["logreg__split.json", "rf__split.json"]
    results = {result["name"]: result for result in classical.load_results(out)}
    assert results["logreg"]["params"] == {"C": 0.5} and results["rf"]["params"] == {"n_estimators": 20, "n_jobs": 1}
    assert results["rf"]["footprint"]["n_trees"] == 20 and results["rf"]["level"] == "terrain"
    assert results["rf"]["fit_selection"] == {"cap_per_image": None, "max_fit_rows": None, "feature_groups": None}
    assert not (tmp_path / "held_out").exists()  # only cross-validation stores held-out predictions
    direct = classical.run_split(partial(classical.make_logreg, C=0.5), X, index, name="logreg", n_boot=20)
    assert_same(results["logreg"]["eval"], metrics.to_jsonable(direct["eval"]))
    assert_same(results["logreg"]["eval_strict"], metrics.to_jsonable(direct["eval_strict"]))

    # Cross-validation on tiers, at another hazard threshold, fitted on a capped and subsampled set of rows.
    argv = common + ["--models", "logreg", "--protocol", "cv", "--level", "tier", "--hazard-threshold", "0.1",
                     "--cap-per-image", "2", "--max-fit-rows", "100"]
    assert cli.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[:2] == ["logreg", "cv5"] and "n/a" not in lines[1] and len(lines) == 3
    result = metrics.load_json(out / "logreg__cv5.json")
    assert (result["protocol"], result["level"], result["hazard_threshold"]) == ("cv5", "tier", 0.1)
    assert result["fit_selection"] == {"cap_per_image": 2, "max_fit_rows": 100, "feature_groups": None}
    stored = classical.load_predictions(tmp_path / "held_out" / "logreg__cv5.npz")
    assert stored["positions"].tolist() == rows(index, "train", "val").tolist()
    y_tier = targets(index, "tier", 0.1)
    capped = sys.modules["patch_store"].cap_per_image(index.assign(label=y_tier), 2)
    fit_rows = cli.choose_fit_rows(index, ("train", "val"), capped, 100)
    assert len(fit_rows) == 100 and set(index["split"].iloc[fit_rows]) == {"train", "val"}
    assert result["counts"] == {"fit": labels.tier_counts(y_tier[fit_rows]),
                                "eval": labels.tier_counts(y_tier[rows(index, "train", "val")])}

    # A run with other settings does not take the place of the result that is there.
    variant = common + ["--models", "logreg", "--hazard-threshold", "0.1", "--cap-per-image", "1"]
    before = (out / "logreg__split.json").read_bytes()
    with pytest.raises(SystemExit):
        cli.main(variant)
    assert "holds a result with other settings (hazard_threshold, params, fit_selection)" in capsys.readouterr().err
    assert (out / "logreg__split.json").read_bytes() == before

    # The cap keeps every hazard patch at the threshold in use (0.1 here), not at the saved 0.2.
    assert cli.main(variant + ["--tag", "capped"]) == 0
    capsys.readouterr()
    result = metrics.load_json(out / "logreg-capped__split.json")
    train = index[index["split"] == "train"]
    hazard_at_10 = int((patch_index.relabel(train, 0.1) == labels.HAZARD).sum())
    assert result["counts"]["fit"]["hazard"] == hazard_at_10 > int((train["label"] == labels.HAZARD).sum())
    others = result["counts"]["fit"]["safe"] + result["counts"]["fit"]["caution"]
    assert 0 < others <= train["image_id"].nunique()

    # A quick run on a subset, told to replace the result: the rows are drawn from the training split only.
    assert cli.main(common + ["--models", "logreg", "--max-fit-rows", "50", "--overwrite"]) == 0
    assert "fitting on 50 selected rows of train" in capsys.readouterr().out.splitlines()[0]
    assert sum(metrics.load_json(out / "logreg__split.json")["counts"]["fit"].values()) == 50

    # Two models under cross-validation, tagged: results, held-out predictions and a paired comparison.
    assert cli.main(common + ["--protocol", "cv", "--tag", "quick", "--set", "n_estimators=20"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[:2] for line in lines[1:3]] == [["logreg-quick", "cv5"], ["rf-quick", "cv5"]]
    assert lines[3].startswith("rf-quick minus logreg-quick: AUPRC")
    comparison = metrics.load_json(out / "logreg-quick_vs_rf-quick__compare.json")
    assert (comparison["a"], comparison["b"], comparison["n_groups"]) == ("logreg-quick", "rf-quick", 10)
    assert {"logreg-quick__cv5.npz", "rf-quick__cv5.npz"} <= {p.name for p in (tmp_path / "held_out").iterdir()}
    assert "compare" not in {result["protocol"] for result in classical.load_results(out)}

    # The forward-in-time check.
    assert cli.main(common + ["--models", "logreg", "--protocol", "forward"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:2] == ["logreg", "forward"]
    assert metrics.load_json(out / "logreg__forward.json")["eval_windows"] == [8, 9]

    for bad in (["--set", "depth=3"], ["--set", "C"], ["--models", "svm"], ["--max-fit-rows", "0"]):
        with pytest.raises(SystemExit):
            cli.main(common + bad)
    assert "--set" in capsys.readouterr().err


def test_cli_with_the_real_feature_modules(tiny_data, tiny_index, tiny_artifacts, tmp_path, capsys):
    """The same command line on the real ``patch_store`` and ``features``.

    The features of the tiny images are cached first. The run itself is pointed
    at a data folder that does not exist, so it can only work by loading the cache.
    """
    patch_store = pytest.importorskip("patch_store")
    features = pytest.importorskip("features")
    index = tiny_index[0]
    cache = tmp_path / "cache" / "features.npy"
    X = patch_store.compute_features(index, features.extract_features, tiny_data.root, patch_size=32, n_jobs=1,
                                     cache_path=cache, feature_names=features.FEATURE_NAMES)
    out = tmp_path / "results"
    argv = ["--artifacts", str(tiny_artifacts), "--data", str(tmp_path / "no_images_here"),
            "--features-cache", str(cache), "--out", str(out), "--models", "logreg", "--n-boot", "20", "--jobs", "1"]
    assert load_cli().main(argv) == 0
    assert f"{len(index)} patches x {features.N_FEATURES} features" in capsys.readouterr().out
    (result,) = classical.load_results(out)
    assert result["n_features"] == features.N_FEATURES == X.shape[1]
    direct = classical.run_split(classical.make_logreg, X, index, name="logreg", n_boot=20)
    assert_same(result["eval"], metrics.to_jsonable(direct["eval"]))

    # An ablation: only the intensity features, kept apart from the full run by its tag.
    assert load_cli().main(argv + ["--feature-groups", "histogram", "moments", "--tag", "intensity"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:2] == ["logreg-intensity", "split"]
    ablation = metrics.load_json(out / "logreg-intensity__split.json")
    assert ablation["n_features"] == 20 and ablation["fit_selection"]["feature_groups"] == ["histogram", "moments"]
    columns = features.group_columns("histogram", "moments")
    direct = classical.run_split(classical.make_logreg, X[:, columns], index, name="logreg-intensity", n_boot=20)
    assert_same(ablation["eval"], metrics.to_jsonable(direct["eval"]))
    with pytest.raises(SystemExit):
        load_cli().main(argv + ["--feature-groups", "colour"])
    assert "--feature-groups" in capsys.readouterr().err


def test_cli_helpers(data):
    cli = load_cli()
    index, X = data
    split = partial(classical.run_split, classical.make_logreg, X, index, name="logreg", n_boot=0)
    assert "transferred n/a" in cli.format_result(split())  # no threshold from other data was given
    line = cli.format_result(split(threshold=0.3))
    assert "transferred R " in line and "n/a" not in line

    assert cli.parse_overrides(["C=0.1", "n_estimators=50", "max_depth=None", "class_weight=balanced",
                                "max_features=sqrt", "max_samples=0.5"]) == {
        "C": 0.1, "n_estimators": 50, "max_depth": None, "class_weight": "balanced", "max_features": "sqrt",
        "max_samples": 0.5}
    assert cli.parse_overrides(["class_weight={0: 1, 3: 30}"]) == {"class_weight": {0: 1, 3: 30}}
    overrides = {"C": 0.1, "n_estimators": 50, "seed": 7}
    assert cli.model_params("logreg", overrides, jobs=4) == {"C": 0.1, "seed": 7}
    assert cli.model_params("rf", overrides, jobs=4) == {"n_estimators": 50, "seed": 7, "n_jobs": 4}
    assert cli.model_params("rf", {"n_jobs": 2}, jobs=4) == {"n_jobs": 2} and cli.model_params("rf", {}, None) == {}

    index = pd.DataFrame({"split": ["train"] * 6 + ["val"] * 3 + ["test"]})
    assert cli.choose_fit_rows(index, ("train",)) is None
    assert cli.choose_fit_rows(index, ("train",), capped=[0, 2, 7, 9]).tolist() == [0, 2]
    assert cli.choose_fit_rows(index, ("train", "val"), capped=[0, 2, 7, 9]).tolist() == [0, 2, 7]
    drawn = cli.choose_fit_rows(index, ("train",), max_rows=4)
    assert len(drawn) == 4 and set(drawn) <= set(range(6)) and drawn.tolist() == sorted(drawn)
    assert drawn.tolist() == cli.choose_fit_rows(index, ("train",), max_rows=4).tolist()
    assert cli.choose_fit_rows(index, ("train",), max_rows=100).tolist() == list(range(6))


def test_save_result_keeps_a_result_made_with_other_settings(tmp_path):
    base = {"name": "logreg", "protocol": "split", "level": "terrain", "hazard_threshold": 0.2, "target_recall": 0.95,
            "params": {}, "n_features": 42, "fit_selection": {"cap_per_image": None}, "eval": {"n": 10}}
    path = classical.save_result(base, tmp_path)
    # a rerun with the same settings replaces the file, whatever its numbers are
    assert classical.save_result({**base, "eval": {"n": 11}}, tmp_path) == path
    assert metrics.load_json(path)["eval"] == {"n": 11}
    quick = {**base, "fit_selection": {"cap_per_image": 20}, "params": {"C": 0.5}, "eval": {"n": 12}}
    with pytest.raises(FileExistsError, match=r"other settings \(params, fit_selection\).*--tag"):
        classical.save_result(quick, tmp_path)
    assert metrics.load_json(path)["eval"] == {"n": 11}
    assert classical.save_result({**quick, "name": "logreg-quick"}, tmp_path).name == "logreg-quick__split.json"
    assert classical.save_result(quick, tmp_path, overwrite=True) == path
    assert metrics.load_json(path)["params"] == {"C": 0.5}
    # another protocol is another file, so it never collides
    assert classical.save_result({**base, "protocol": "cv5"}, tmp_path).name == "logreg__cv5.json"


def test_scores_that_are_not_probabilities_are_refused(data):
    """A network that returns its outputs before the softmax would otherwise change every number without an error."""
    index, X = data

    class Logits(LogisticRegression):
        def predict_proba(self, X):
            return self.decision_function(X)

    with pytest.raises(ValueError, match="must return probabilities"):
        classical.run_split(partial(Logits, max_iter=300), X, index, name="logits", n_boot=0)


def test_cli_refuses_a_conflicting_run_before_it_fits_anything(data, tiny_artifacts, feature_modules, tmp_path,
                                                             monkeypatch, capsys):
    """A refused cross-validation must leave the result and its stored predictions as they were, and cost no fit."""
    index, X = data
    cache = tmp_path / "cache" / "features.npy"
    cache.parent.mkdir()
    np.save(cache, X)
    out, held_out = tmp_path / "results", tmp_path / "held_out"
    common = ["--artifacts", str(tiny_artifacts), "--features-cache", str(cache), "--out", str(out), "--n-boot", "0",
              "--predictions", str(held_out), "--models", "logreg", "--protocol", "cv"]
    cli = load_cli()
    assert cli.main(common + ["--jobs", "1"]) == 0
    result, predictions = (out / "logreg__cv5.json").read_bytes(), (held_out / "logreg__cv5.npz").read_bytes()
    stored = classical.load_predictions(held_out / "logreg__cv5.npz")
    assert stored["settings"]["name"] == "logreg" and stored["settings"]["protocol"] == "cv5"
    assert stored["settings"]["hazard_threshold"] == 0.2 and stored["settings"]["level"] == "terrain"

    fits = []
    real = classical.MODELS["logreg"]
    monkeypatch.setitem(classical.MODELS, "logreg", lambda **params: fits.append(params) or real(**params))
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(common + ["--level", "tier", "--max-fit-rows", "100"])
    assert "other settings (level, fit_selection)" in capsys.readouterr().err
    assert fits == []  # refused before the first fit
    assert (out / "logreg__cv5.json").read_bytes() == result
    assert (held_out / "logreg__cv5.npz").read_bytes() == predictions

    # The number of workers and the order in which feature groups are typed are not settings.
    assert cli.main(common + ["--jobs", "2"]) == 0 and len(fits) == 5
    groups = list(sys.modules["features"].FEATURE_GROUPS)[:2]
    assert cli.main(common + ["--tag", "two", "--feature-groups", *groups]) == 0
    assert cli.main(common + ["--tag", "two", "--feature-groups", *reversed(groups)]) == 0
    assert metrics.load_json(out / "logreg-two__cv5.json")["fit_selection"]["feature_groups"] == groups

    # The stored predictions are guarded as well: a run with other settings that writes its result to
    # another folder would otherwise replace them, and the paired comparisons read them.
    fits.clear()
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main([*common[:4], "--out", str(tmp_path / "elsewhere"), *common[6:], "--level", "tier"])
    assert "held-out predictions of a run with other settings (level)" in capsys.readouterr().err
    assert fits == [] and not (tmp_path / "elsewhere").exists()
    assert classical.load_predictions(held_out / "logreg__cv5.npz")["settings"]["level"] == "terrain"
    np.savez_compressed(tmp_path / "bare.npz", positions=np.arange(3), tier_proba=np.zeros((3, 3)))
    with pytest.raises(FileExistsError):  # predictions that do not say what they are count as other settings
        classical.refuse_other_predictions(tmp_path / "bare.npz", {"level": "terrain"})
    classical.refuse_other_predictions(tmp_path / "bare.npz", {"level": "terrain"}, overwrite=True)
    classical.refuse_other_predictions(tmp_path / "missing.npz", {"level": "terrain"})


def test_model_footprint_of_a_model_that_cannot_be_pickled():
    class Network:
        n_parameters = 123456

        def __init__(self):
            self.schedule = lambda epoch: 0.1  # a lambda cannot be pickled

    footprint = classical.model_footprint(Network())
    assert footprint == {"kind": "Network", "n_parameters": 123456, "pickle_bytes": None}


def test_rows_to_predict_are_read_only_after_the_fit(data):
    """With a memory-mapped pixel array, fit rows and scored rows must not be in memory at the same time."""
    index, X = data
    log = []

    class Logged(np.ndarray):
        def __getitem__(self, item):
            if isinstance(item, np.ndarray) and item.ndim == 1 and len(item) > 1:
                log.append(f"read {len(item)} rows")
            return np.asarray(super().__getitem__(item))

    class Model(LogisticRegression):
        def fit(self, X, y, sample_weight=None):
            log.append("fit")
            return super().fit(X, y, sample_weight=sample_weight)

    classical.run_split(partial(Model, max_iter=300), X.view(Logged), index, name="logged", n_boot=0)
    n_train, n_val = len(rows(index, "train")), len(rows(index, "val"))
    assert log == [f"read {n_train} rows", "fit", f"read {n_val} rows"]


def test_stored_predictions_say_which_run_they_belong_to(tmp_path):
    predictions = {"positions": np.arange(4), "tier_proba": np.full((4, 3), 1 / 3)}
    result = {"name": "cnn", "protocol": "cv5", "level": "terrain", "hazard_threshold": 0.2, "target_recall": 0.95,
              "params": {"width": np.int64(32)}, "n_features": 128, "fit_selection": None, "eval": {"n": 4}}
    loaded = classical.load_predictions(classical.save_predictions(predictions, tmp_path / "cnn__cv5.npz", result))
    assert loaded["settings"] == {"name": "cnn", "protocol": "cv5", "level": "terrain", "hazard_threshold": 0.2,
                                  "target_recall": 0.95, "params": {"width": 32}, "n_features": 128,
                                  "fit_selection": None}
    assert np.array_equal(loaded["positions"], predictions["positions"])
    bare = classical.load_predictions(classical.save_predictions(predictions, tmp_path / "bare.npz"))
    assert bare["settings"] == {} and np.array_equal(bare["tier_proba"], predictions["tier_proba"])
    np.savez_compressed(tmp_path / "old.npz", **predictions)  # a file written before settings were stored
    assert classical.load_predictions(tmp_path / "old.npz")["settings"] == {}
