import json
import math

import numpy as np
import pytest
from sklearn import metrics as skm

import metrics as m
from labels import TERRAIN, TIERS


def random_problem(seed=0, n=3000, n_classes=3, skill=2.0):
    rng = np.random.default_rng(seed)
    y = rng.choice(n_classes, size=n, p=[0.5, 0.42, 0.08] if n_classes == 3 else [0.4, 0.35, 0.17, 0.08])
    logits = rng.normal(size=(n, n_classes))
    logits[np.arange(n), y] += skill
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return y, proba


def test_confusion_matrix_matches_sklearn():
    y, proba = random_problem()
    pred = proba.argmax(axis=1)
    assert (m.confusion_matrix(y, pred) == skm.confusion_matrix(y, pred, labels=[0, 1, 2])).all()
    assert m.confusion_matrix([], []).sum() == 0
    assert m.confusion_matrix([0.0, 2.0], [0, 2]).trace() == 2  # whole-number floats are class ids
    for bad_true, bad_pred in (([0, 1], [0, 3]), ([0, 1], [0]), ([0.7, 1.9], [0, 1]), ([0, -1], [0, 1])):
        with pytest.raises(ValueError):
            m.confusion_matrix(bad_true, bad_pred)


def test_summary_matches_sklearn():
    y, proba = random_problem(1)
    pred = proba.argmax(axis=1)
    s = m.summarize(m.confusion_matrix(y, pred))
    precision, recall, f1, support = skm.precision_recall_fscore_support(y, pred, labels=[0, 1, 2])
    for k, name in enumerate(TIERS):
        assert s["per_class"][name]["precision"] == pytest.approx(precision[k])
        assert s["per_class"][name]["recall"] == pytest.approx(recall[k])
        assert s["per_class"][name]["f1"] == pytest.approx(f1[k])
        assert s["per_class"][name]["support"] == support[k]
    assert s["accuracy"] == pytest.approx(skm.accuracy_score(y, pred))
    assert s["macro_f1"] == pytest.approx(skm.f1_score(y, pred, average="macro"))
    assert s["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(y, pred))
    assert s["hazard_recall"] == pytest.approx(recall[2]) and s["hazard_precision"] == pytest.approx(precision[2])
    assert s["hazard_missed"] == ((y == 2) & (pred != 2)).sum()
    assert s["hazard_as_safe"] == ((y == 2) & (pred == 0)).sum()
    assert s["alert_rate"] == pytest.approx((pred == 2).mean())


def test_summary_when_a_class_is_absent_or_never_predicted():
    # no true hazard: macro-F1 averages safe and caution only, hazard recall is undefined
    s = m.summarize([[8, 2, 0], [1, 9, 0], [0, 0, 0]])
    assert math.isnan(s["hazard_recall"]) and math.isnan(s["per_class"]["hazard"]["f1"])
    assert s["macro_f1"] == pytest.approx((2 * 8 / 19 + 2 * 9 / 21) / 2)
    # hazard is predicted but never true: it lowers precision elsewhere but is not a third class in the average
    s = m.summarize([[8, 1, 1], [1, 8, 1], [0, 0, 0]])
    assert s["macro_f1"] == pytest.approx((2 * 8 / 19 + 2 * 8 / 19) / 2)
    assert s["macro_f1"] == pytest.approx(skm.f1_score([0] * 10 + [1] * 10, [0] * 8 + [1, 2, 0] + [1] * 8 + [2],
                                                       labels=[0, 1], average="macro"))
    # hazard exists but is never predicted: recall 0, precision undefined, F1 0 and it counts
    s = m.summarize([[10, 0, 0], [0, 10, 0], [3, 2, 0]])
    assert s["hazard_recall"] == 0 and math.isnan(s["hazard_precision"])
    assert s["per_class"]["hazard"]["f1"] == 0 and s["hazard_as_safe"] == 3
    assert s["macro_f1"] == pytest.approx((2 * 10 / 23 + 2 * 10 / 22 + 0) / 3)


@pytest.mark.parametrize("seed, round_scores", [(0, False), (1, True), (2, True)])
def test_auprc_matches_sklearn(seed, round_scores):
    y, proba = random_problem(seed)
    score = np.round(proba[:, 2], 2) if round_scores else proba[:, 2]  # rounding creates ties
    curve = m.hazard_curve(y == 2, score)
    assert curve["auprc"] == pytest.approx(skm.average_precision_score(y == 2, score))
    assert curve["prevalence"] == pytest.approx((y == 2).mean())
    assert len(curve["recall"]) == len(curve["precision"]) == len(curve["thresholds"]) <= 202
    assert curve["recall"] == sorted(curve["recall"]) and curve["recall"][-1] == 1.0
    assert curve["thresholds"] == sorted(curve["thresholds"], reverse=True)
    for few in (0, 1, 3, 50):  # thinning never changes the area
        assert m.hazard_curve(y == 2, score, max_points=few)["auprc"] == curve["auprc"]


def test_curve_points_are_operating_points():
    y, proba = random_problem(3)
    score = np.round(proba[:, 2], 2)
    curve = m.hazard_curve(y == 2, score, max_points=40)
    for threshold, precision, recall in zip(curve["thresholds"], curve["precision"], curve["recall"]):
        point = m.operating_point(y == 2, score, threshold)
        assert point["recall"] == pytest.approx(recall) and point["precision"] == pytest.approx(precision)


def test_weighted_average_precision_matches_sklearn():
    rng = np.random.default_rng(5)
    y, proba = random_problem(5, n=2000)
    score = np.round(proba[:, 2], 2)  # ties
    weights = rng.integers(0, 4, size=len(score)).astype(float)  # zero weights included
    order, _, tie_end = m._ranking(score)
    area = m._area(*m._cumulative((y == 2)[order].astype(float), tie_end, weights[order]))
    assert area == pytest.approx(skm.average_precision_score(y == 2, score, sample_weight=weights))


def test_recall_at_alert_rate():
    # ten samples, scores 0.9 .. 0.0; hazard at ranks 1, 2 and 6
    score = np.linspace(0.9, 0.0, 10)
    is_hazard = np.array([1, 1, 0, 0, 0, 1, 0, 0, 0, 0], bool)
    assert m.recall_at_alert_rate(is_hazard, score, 0.2) == pytest.approx(2 / 3)
    assert m.recall_at_alert_rate(is_hazard, score, 0.6) == pytest.approx(1.0)
    assert m.recall_at_alert_rate(is_hazard, score, 0.15) == pytest.approx(0.5)  # halfway between one and two flagged
    assert m.recall_at_alert_rate(is_hazard, score, 1.0) == 1.0
    # all scores tied: flagging a random 30% catches 30% of the hazard patches
    assert m.recall_at_alert_rate(is_hazard, np.ones(10), 0.3) == pytest.approx(0.3)
    assert math.isnan(m.recall_at_alert_rate(np.zeros(10, bool), score, 0.1))
    for bad in (0, 1.5, -0.1):
        with pytest.raises(ValueError, match="alert budget"):
            m.recall_at_alert_rate(is_hazard, score, bad)
    # without ties it is the recall among the top-scored share of samples
    y, proba = random_problem(2, n=2000)
    top = np.argsort(-proba[:, 2])[:200]
    assert m.recall_at_alert_rate(y == 2, proba[:, 2], 0.1) == pytest.approx((y[top] == 2).sum() / (y == 2).sum())


def test_curve_without_positives_and_with_nan_scores():
    curve = m.hazard_curve(np.zeros(10, bool), np.linspace(0, 1, 10))
    assert math.isnan(curve["auprc"]) and curve["n_hazard"] == 0 and curve["recall"] == []
    with pytest.raises(ValueError, match="NaN"):
        m.hazard_curve([True, False], [0.5, np.nan])


@pytest.mark.parametrize("target", [0.5, 0.9, 0.95, 0.99, 1.0])
def test_threshold_for_recall_is_the_highest_that_reaches_the_target(target):
    y, proba = random_problem(3, n=5000)
    is_hazard, score = y == 2, np.round(proba[:, 2], 3)
    point = m.threshold_for_recall(is_hazard, score, target)
    assert point["recall"] >= target
    higher = np.unique(score[score > point["threshold"]])
    if len(higher):
        assert (score[is_hazard] >= higher[0]).mean() < target
    assert point["missed"] == (is_hazard & (score < point["threshold"])).sum()
    assert point["precision"] == pytest.approx(is_hazard[score >= point["threshold"]].mean())


def test_threshold_edge_cases():
    is_hazard = np.array([True] * 20 + [False] * 20)
    score = np.concatenate([np.linspace(0.05, 1.0, 20), np.linspace(0.0, 0.5, 20)])
    point = m.threshold_for_recall(is_hazard, score, 0.95)  # 0.95 * 20 = 19 exactly: one miss allowed
    assert point["recall"] == 0.95 and point["missed"] == 1
    assert m.threshold_for_recall(is_hazard, score, 1.0)["missed"] == 0
    none = m.threshold_for_recall(np.zeros(5, bool), np.ones(5), 0.95)
    assert math.isnan(none["threshold"]) and math.isnan(none["recall"]) and none["n_hazard"] == 0
    for bad in (0, -0.5, 1.5, math.nan):
        with pytest.raises(ValueError, match="target recall"):
            m.threshold_for_recall(is_hazard, score, bad)
    with pytest.raises(ValueError, match="NaN"):
        m.threshold_for_recall([True, True], [0.5, np.nan], 1.0)


def test_threshold_reaches_targets_a_hair_off_a_fraction():
    """Targets one float step above or below k/n must still be reached, with the fewest positives."""
    rng = np.random.default_rng(0)
    for n_pos in (3, 7, 20, 693):
        is_hazard = np.ones(n_pos, bool)
        score = rng.permutation(n_pos).astype(float)
        for k in range(1, n_pos + 1):
            for target in (k / n_pos, np.nextafter(k / n_pos, 0), np.nextafter(k / n_pos, 2)):
                if not 0 < target <= 1:
                    continue
                point = m.threshold_for_recall(is_hazard, score, float(target))
                caught = n_pos - point["missed"]
                assert caught / n_pos >= target
                assert caught == 1 or (caught - 1) / n_pos < target


def test_predict_with_threshold():
    proba = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.45, 0.35, 0.2], [0.1, 0.1, 0.8]])
    assert m.predict_with_threshold(proba, 0.5).tolist() == [0, 1, 0, 2]
    assert m.predict_with_threshold(proba, 0.2).tolist() == [0, 1, 2, 2]
    assert m.predict_with_threshold(proba, 0.0).tolist() == [2, 2, 2, 2]
    assert m.predict_with_threshold(proba, 1.1).tolist() == [0, 1, 0, 0]  # never hazard, even where it is the argmax


def test_wilson_interval():
    lo, hi = m.wilson_interval(7, 7)
    assert lo == pytest.approx(7 / (7 + 1.959964**2), abs=1e-4) and hi == 1.0
    lo, hi = m.wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = m.wilson_interval(40, 44)
    assert (lo, hi) == pytest.approx((0.788, 0.964), abs=1e-3)  # 44 patches cannot pin recall down
    narrow = m.wilson_interval(40, 44, confidence=0.8)
    assert lo < narrow[0] < narrow[1] < hi
    assert all(math.isnan(v) for v in m.wilson_interval(0, 0))


def test_collapse_to_tiers():
    terrain = np.array([[0.1, 0.2, 0.3, 0.4], [0.7, 0.1, 0.1, 0.1]])
    assert np.allclose(m.collapse_to_tiers(terrain), [[0.1, 0.5, 0.4], [0.7, 0.2, 0.1]])
    with pytest.raises(ValueError):
        m.collapse_to_tiers(np.ones((2, 3)))


def explicit_bootstrap(y, pred, groups, n_boot, seed, statistic):
    """The obvious way: weight every sample by how often its group was drawn, replicate by replicate."""
    group_id, _, draws = m._group_draws(groups, len(y), n_boot, seed)
    return [statistic(y, pred, draws[b][group_id]) for b in range(n_boot)]


def test_bootstrap_equals_explicit_resampling():
    y, proba = random_problem(4, n=1500)
    pred = proba.argmax(axis=1)
    groups = np.array([f"stop-{i // 6}" for i in range(1500)])  # string ids, as rover stops would be
    got = m.bootstrap_decisions(y, pred, groups, n_boot=60, seed=11, confidence=0.9)
    statistics = {
        "accuracy": lambda t, p, w: skm.accuracy_score(t, p, sample_weight=w),
        "macro_f1": lambda t, p, w: skm.f1_score(t, p, sample_weight=w, average="macro"),
        "balanced_accuracy": lambda t, p, w: skm.recall_score(t, p, sample_weight=w, average="macro"),
        "hazard_recall": lambda t, p, w: skm.recall_score(t == 2, p == 2, sample_weight=w),
        "hazard_precision": lambda t, p, w: skm.precision_score(t == 2, p == 2, sample_weight=w),
        "alert_rate": lambda t, p, w: np.average(p == 2, weights=w),
    }
    for key, statistic in statistics.items():
        values = explicit_bootstrap(y, pred, groups, 60, 11, statistic)
        assert got[key] == pytest.approx(np.quantile(values, [0.05, 0.95]).tolist(), abs=1e-12), key
    assert got["n_groups"] == 250 and got["n_hazard_groups"] > 100 and "note" not in got
    assert got == m.bootstrap_decisions(y, pred, groups, n_boot=60, seed=11, confidence=0.9)
    assert got["accuracy"] != m.bootstrap_decisions(y, pred, groups, n_boot=60, seed=12, confidence=0.9)["accuracy"]
    wider = m.bootstrap_decisions(y, pred, groups, n_boot=60, seed=11, confidence=0.99)["accuracy"]
    assert wider[0] <= got["accuracy"][0] and wider[1] >= got["accuracy"][1]


def test_bootstrap_auprc_and_tuned_points_equal_explicit_resampling():
    y, proba = random_problem(6, n=1500)
    proba[:, 2] = np.round(proba[:, 2], 2)  # ties, as tree ensembles produce
    groups = np.arange(1500) // 5
    ci = m.bootstrap_ci(y, proba, groups, target_recalls=(0.9,), alert_budgets=(0.1,), n_boot=40, seed=2)
    group_id, _, draws = m._group_draws(groups, 1500, 40, 2)
    areas, precisions, alerts, budget_recalls = [], [], [], []
    for b in range(40):
        w = draws[b][group_id]
        areas.append(skm.average_precision_score(y == 2, proba[:, 2], sample_weight=w))
        resampled = np.repeat(np.arange(1500), w.astype(int))  # the replicate as an explicit sample
        point = m.threshold_for_recall(y[resampled] == 2, proba[resampled, 2], 0.9)
        precisions.append(point["precision"])
        alerts.append(point["alert_rate"])
        budget_recalls.append(m.recall_at_alert_rate(y[resampled] == 2, proba[resampled, 2], 0.1))
    assert ci["auprc"] == pytest.approx(np.quantile(areas, [0.025, 0.975]).tolist(), abs=1e-12)
    assert ci["tuned"][0]["precision"] == pytest.approx(np.quantile(precisions, [0.025, 0.975]).tolist(), abs=1e-12)
    assert ci["tuned"][0]["alert_rate"] == pytest.approx(np.quantile(alerts, [0.025, 0.975]).tolist(), abs=1e-12)
    assert ci["budgets"][0]["recall"] == pytest.approx(np.quantile(budget_recalls, [0.025, 0.975]).tolist(), abs=1e-12)


def test_clustered_errors_give_the_width_theory_predicts():
    """Whole images hit or miss together: the interval must match sqrt(p(1-p)/n_images), not n_patches."""
    rng = np.random.default_rng(0)
    n_images, per_image = 400, 25
    groups = np.repeat(np.arange(n_images), per_image)
    y = np.full(n_images * per_image, 2)
    caught = np.repeat(rng.random(n_images) < 0.8, per_image)
    proba = np.where(caught[:, None], [0.05, 0.05, 0.9], [0.9, 0.05, 0.05])
    lo, hi = m.bootstrap_ci(y, proba, groups, n_boot=2000)["argmax"]["hazard_recall"]
    p = caught.mean()
    expected = 2 * 1.96 * math.sqrt(p * (1 - p) / n_images)
    assert (hi - lo) == pytest.approx(expected, rel=0.12)
    w_lo, w_hi = m.wilson_interval(int(caught.sum()), len(caught))
    assert (hi - lo) == pytest.approx(math.sqrt(per_image) * (w_hi - w_lo), rel=0.15)


def test_tuned_interval_rechooses_the_threshold():
    """The interval of a tuned point is wider than one that keeps the threshold fixed."""
    y, proba = random_problem(9, n=6000, skill=1.2)
    groups = np.arange(6000) // 20
    result = m.evaluate(y, proba, groups=groups, target_recalls=(0.95,), n_boot=300)
    tuned = result["tuned"][0]
    assert tuned["threshold_source"] == m.TUNED_SOURCE and "chosen again" in tuned["ci"]["method"]
    lo, hi = tuned["ci"]["precision"]
    assert lo <= tuned["precision"] <= hi
    assert tuned["ci"]["threshold"][0] <= tuned["threshold"] <= tuned["ci"]["threshold"][1]
    fixed = m.bootstrap_ci(y, proba, groups, threshold=tuned["threshold"], n_boot=300)["at_threshold"]
    assert (hi - lo) > 1.2 * (fixed["hazard_precision"][1] - fixed["hazard_precision"][0])
    assert "hazard_recall" not in tuned["ci"]  # recall is fixed by construction, so it has no interval


def test_a_handful_of_hazard_groups_is_flagged_as_too_few():
    """Eight groups with hazard, like the eight validation windows: an interval, with a warning attached."""
    rng = np.random.default_rng(2)
    n = 4000
    groups = np.arange(n) // 100  # 40 groups
    y = rng.choice(2, size=n)
    y[rng.choice(800, size=120, replace=False)] = 2  # hazard only in the first 8 groups
    proba = rng.dirichlet(np.ones(3), size=n)
    proba[y == 2, 2] += 0.5
    result = m.evaluate(y, proba / proba.sum(axis=1, keepdims=True), groups=groups, n_boot=200)
    assert result["ci"]["n_hazard_groups"] == 8 and "likely too narrow" in result["ci"]["note"]
    assert not math.isnan(result["ci"]["argmax"]["hazard_recall"][0])
    assert not math.isnan(result["ci"]["auprc"][0]) and not math.isnan(result["tuned"][0]["ci"]["precision"][0])


def test_few_hazard_groups_give_no_hazard_interval():
    """Seven hazard patches in one image, as in the expert test set: no interval, and a note saying why."""
    rng = np.random.default_rng(1)
    n = 3000
    groups = np.arange(n) // 20
    y = rng.choice(2, size=n)
    y[:7] = 2  # all hazard patches in group 0
    proba = rng.dirichlet(np.ones(3), size=n)
    proba[:6] = [0.1, 0.1, 0.8]
    result = m.evaluate(y, proba, groups=groups, threshold=0.5, n_boot=200)
    ci = result["ci"]
    assert ci["n_hazard_groups"] == 1 and "1 group" in ci["note"]
    for block in (ci["argmax"], result["transferred"]["ci"]):
        for key in ("hazard_recall", "hazard_precision", "macro_f1", "balanced_accuracy"):
            assert all(math.isnan(v) for v in block[key])
        assert not math.isnan(block["accuracy"][0])
        assert block["hazard_free_replicates"] > 20
    assert all(math.isnan(v) for v in ci["auprc"])
    assert all(math.isnan(v) for v in result["tuned"][0]["ci"]["precision"])
    assert all(math.isnan(v) for v in result["budgets"][0]["ci"]) and not math.isnan(result["budgets"][0]["recall"])
    assert result["argmax"]["hazard_recall"] == pytest.approx(6 / 7)  # the count still stands
    assert "note" in m.bootstrap_decisions(y, proba.argmax(axis=1), groups, n_boot=50)


def test_replicates_that_lose_a_class_are_left_out_of_class_averages():
    y = np.array([0] * 400 + [1] * 400 + [2] * 60)
    groups = np.concatenate([np.arange(800) // 4, 200 + np.arange(60) // 2])  # hazard in 30 small groups
    rng = np.random.default_rng(3)
    pred = np.where(rng.random(860) < 0.8, y, (y + 1) % 3)
    ci = m.bootstrap_decisions(y, pred, groups, n_boot=400, seed=1)
    assert ci["n_hazard_groups"] == 30 and "note" not in ci
    explicit = explicit_bootstrap(y, pred, groups, 400, 1, lambda t, p, w: (
        skm.f1_score(t, p, sample_weight=w, average="macro", labels=[0, 1, 2]) if w[t == 2].sum() else np.nan))
    assert ci["class_missing_replicates"] == int(np.isnan(explicit).sum())
    assert ci["macro_f1"] == pytest.approx(np.nanquantile(explicit, [0.025, 0.975]).tolist(), abs=1e-12)


def test_bootstrap_without_hazard_gives_undefined_recall():
    y = np.array([0, 1] * 50)
    proba = np.tile([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1]], (50, 1))
    ci = m.bootstrap_ci(y, proba, np.arange(100) // 5, n_boot=50)
    assert all(math.isnan(v) for v in ci["argmax"]["hazard_recall"])
    assert ci["argmax"]["hazard_free_replicates"] == 50 and all(math.isnan(v) for v in ci["auprc"])
    assert ci["n_hazard_groups"] == 0 and "note" not in ci
    assert not math.isnan(ci["argmax"]["macro_f1"][0])  # two classes present, both in every replicate


def test_bootstrap_rejects_bad_input():
    y, proba = random_problem(8, n=200)
    pred = proba.argmax(axis=1)
    with pytest.raises(ValueError, match="one cluster id per sample"):
        m.bootstrap_decisions(y, pred, [0])
    with pytest.raises(ValueError, match="outside"):
        m.bootstrap_decisions(np.where(y == 2, 3, y), pred, np.arange(200))  # four-class labels, three classes
    with pytest.raises(ValueError, match="outside"):
        m.bootstrap_ci(np.where(y == 2, 3, y), proba, np.arange(200))
    assert "accuracy" not in m.bootstrap_decisions(y, pred, np.arange(200), n_boot=0)


@pytest.mark.parametrize("names", [TIERS, TERRAIN])
def test_evaluate_schema_and_strict_json(names, tmp_path):
    y, proba = random_problem(6, n_classes=len(names))
    result = m.evaluate(y, proba, class_names=names, groups=np.arange(len(y)) // 8,
                        target_recalls=(0.9, 0.95), threshold=0.25, n_boot=100)
    assert set(result) == {"n", "classes", "confidence", "support", "argmax", "hazard_curve", "tuned",
                           "transferred", "budgets", "ci"}
    assert [b["alert_rate"] for b in result["budgets"]] == [0.05, 0.10, 0.20]
    assert all(b["ci"][0] <= b["recall"] <= b["ci"][1] for b in result["budgets"])
    assert result["budgets"][0]["recall"] <= result["budgets"][1]["recall"] <= result["budgets"][2]["recall"]
    assert result["classes"] == list(names) and sum(result["support"].values()) == len(y)
    assert [t["target_recall"] for t in result["tuned"]] == [0.9, 0.95]
    for point in result["tuned"]:
        assert point["recall"] >= point["target_recall"] and point["threshold_source"] == m.TUNED_SOURCE
        # the summary at the tuned threshold describes the same decisions as the operating point
        assert point["summary"]["hazard_recall"] == pytest.approx(point["recall"])
        assert point["summary"]["hazard_precision"] == pytest.approx(point["precision"])
        assert set(point["ci"]) == {"precision", "alert_rate", "threshold", "method"}
    transferred = result["transferred"]
    assert transferred["threshold"] == 0.25 and transferred["threshold_source"] == m.TRANSFERRED_SOURCE
    assert transferred["summary"]["hazard_recall"] == pytest.approx(transferred["recall"])
    assert transferred["ci"]["hazard_recall"][0] <= transferred["recall"] <= transferred["ci"]["hazard_recall"][1]
    assert set(result["ci"]) == {"method", "n_groups", "n_hazard_groups", "n_boot", "confidence", "argmax", "auprc"}
    assert result["ci"]["auprc"][0] <= result["hazard_curve"]["auprc"] <= result["ci"]["auprc"][1]
    assert np.array(result["argmax"]["confusion"]).shape == (len(names), len(names))
    assert f"hazard_as_{names[0]}" in result["argmax"]
    path = m.save_json(result, tmp_path / "nested" / "result.json")
    assert [p.name for p in path.parent.iterdir()] == ["result.json"]  # moved into place, nothing half-written left
    assert m.load_json(path)["argmax"]["macro_f1"] == pytest.approx(result["argmax"]["macro_f1"])


def test_evaluate_uses_its_seed_and_confidence():
    y, proba = random_problem(7)
    groups = np.arange(len(y)) // 8
    a = m.evaluate(y, proba, groups=groups, n_boot=80, seed=1)
    b = m.evaluate(y, proba, groups=groups, n_boot=80, seed=2)
    c = m.evaluate(y, proba, groups=groups, n_boot=80, seed=1, confidence=0.8)
    assert a["ci"]["argmax"]["accuracy"] != b["ci"]["argmax"]["accuracy"]
    assert a == m.evaluate(y, proba, groups=groups, n_boot=80, seed=1)
    wide, narrow = a["ci"]["argmax"]["accuracy"], c["ci"]["argmax"]["accuracy"]
    assert wide[0] < narrow[0] < narrow[1] < wide[1]
    wilson_wide, wilson_narrow = a["argmax"]["hazard_recall_wilson"], c["argmax"]["hazard_recall_wilson"]
    assert wilson_wide[0] < wilson_narrow[0] < wilson_narrow[1] < wilson_wide[1]
    assert a["confidence"] == 0.95 and c["confidence"] == 0.8


def test_evaluate_on_a_split_without_hazard_is_json_safe(tmp_path):
    y = np.array([0, 1, 0, 1])
    proba = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.6, 0.3, 0.1], [0.3, 0.6, 0.1]])
    result = m.evaluate(y, proba, groups=[0, 0, 1, 1], n_boot=20)
    assert math.isnan(result["argmax"]["hazard_recall"]) and "summary" not in result["tuned"][0]
    text = m.save_json(result, tmp_path / "r.json").read_text()
    assert "NaN" not in text and json.loads(text)["argmax"]["hazard_recall"] is None


def test_to_jsonable_replaces_non_finite_numbers():
    converted = m.to_jsonable({"a": math.inf, "b": [np.float64("-inf"), np.nan, np.int64(3)], 1: np.bool_(True)})
    assert converted == {"a": None, "b": [None, None, 3], "1": True}
    json.dumps(converted, allow_nan=False)


def test_evaluate_rejects_bad_input():
    with pytest.raises(ValueError):
        m.evaluate([0, 1, 2], np.ones((3, 4)) / 4)
    with pytest.raises(ValueError):
        m.evaluate([0, 1], np.ones((3, 3)) / 3)
    with pytest.raises(ValueError, match="NaN or infinity"):
        m.evaluate([0, 1], np.array([[0.5, 0.4, 0.1], [np.nan, 0.5, 0.5]]))
    with pytest.raises(ValueError, match="target recall"):
        m.evaluate([0, 2], np.ones((2, 3)) / 3, target_recalls=(1.2,))


def two_models(seed=0, n=6000, extra_noise=0.6):
    """Model b is model a with extra noise on its scores: the same hard and easy groups, slightly worse."""
    rng = np.random.default_rng(seed)
    groups = np.arange(n) // 60
    difficulty = rng.normal(0, 1.0, size=n // 60)[groups]  # shared by both models, per group
    y = rng.choice(3, size=n, p=[0.5, 0.42, 0.08])
    logits = rng.normal(size=(n, 3))
    logits[np.arange(n), y] += 2.0 + difficulty
    noisy = logits + rng.normal(0, extra_noise, size=logits.shape)
    softmax = lambda z: np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)  # noqa: E731
    return y, softmax(logits), softmax(noisy), groups


def test_compare_is_paired_and_matches_explicit_resampling():
    y, a, b, groups = two_models()
    result = m.compare(y, a, b, groups, n_boot=60, seed=4)
    group_id, _, draws = m._group_draws(groups, len(y), 60, 4)
    differences = []
    for draw in draws:
        w = draw[group_id]
        differences.append(skm.average_precision_score(y == 2, b[:, 2], sample_weight=w)
                           - skm.average_precision_score(y == 2, a[:, 2], sample_weight=w))
    assert result["auprc"]["ci"] == pytest.approx(np.quantile(differences, [0.025, 0.975]).tolist(), abs=1e-12)
    assert result["auprc"]["a"] == pytest.approx(skm.average_precision_score(y == 2, a[:, 2]))
    assert result["auprc"]["difference"] == pytest.approx(result["auprc"]["b"] - result["auprc"]["a"])
    ten = result["budgets"][1]
    assert ten["alert_rate"] == 0.10 and ten["recall"]["a"] == pytest.approx(m.recall_at_alert_rate(y == 2, a[:, 2], 0.1))
    tuned = result["tuned"][0]
    assert tuned["alert_rate"]["a"] == pytest.approx(m.threshold_for_recall(y == 2, a[:, 2], 0.95)["alert_rate"])
    assert tuned["precision"]["b"] == pytest.approx(m.threshold_for_recall(y == 2, b[:, 2], 0.95)["precision"])


def test_pairing_resolves_a_difference_that_separate_intervals_do_not():
    y, a, b, groups = two_models(seed=1)
    paired = m.compare(y, a, b, groups, n_boot=400)["auprc"]
    assert paired["difference"] < 0 and paired["ci"][1] < 0  # b is worse, and the paired interval says so
    alone_a = m.bootstrap_ci(y, a, groups, n_boot=400)["auprc"]
    alone_b = m.bootstrap_ci(y, b, groups, n_boot=400)["auprc"]
    paired_width = paired["ci"][1] - paired["ci"][0]
    assert paired_width < 0.6 * math.hypot(alone_a[1] - alone_a[0], alone_b[1] - alone_b[0])
    same = m.compare(y, a, a, groups, n_boot=50)
    assert same["auprc"]["difference"] == 0 and same["auprc"]["ci"] == [0.0, 0.0]


def test_compare_with_too_few_hazard_groups_and_bad_input():
    y, a, b, groups = two_models(seed=2, n=600)
    y = np.where(y == 2, 0, y)
    y[:5] = 2  # hazard in one group only
    result = m.compare(y, a, b, groups, n_boot=50)
    assert "note" in result and all(math.isnan(v) for v in result["auprc"]["ci"])
    assert not math.isnan(result["auprc"]["difference"])
    json.dumps(m.to_jsonable(result), allow_nan=False)
    with pytest.raises(ValueError, match="same samples"):
        m.compare(y, a, b[:-1], groups)


def test_check_probabilities_accepts_distributions_and_rejects_scores():
    _, proba = random_problem(seed=3, n=50)
    assert m.check_probabilities(proba) is not None
    assert m.check_probabilities(proba.astype(np.float32)).dtype == np.float64  # float32 rows sum to 1 within tolerance
    assert m.check_probabilities(np.zeros((0, 3))).shape == (0, 3)
    logits = np.log(proba) + 2.0  # what a network returns before the softmax: same ranking, not probabilities
    with pytest.raises(ValueError, match="apply the softmax"):
        m.check_probabilities(logits, "predict_proba")
    with pytest.raises(ValueError, match="summing to 1"):
        m.check_probabilities(proba * 0.9)
    with pytest.raises(ValueError, match="NaN or infinite"):
        m.check_probabilities(np.full((4, 3), np.nan))
    with pytest.raises(ValueError, match="2-D"):
        m.check_probabilities(proba[:, 0])


def test_differing_settings_compares_after_a_json_round_trip(tmp_path):
    keys = ("level", "hazard_threshold", "params", "fit_selection")
    result = {"name": "rf", "level": "terrain", "hazard_threshold": np.float64(0.2),
              "params": {"n_estimators": np.int64(100), "class_weight": "balanced"},
              "fit_selection": {"cap_per_image": None, "feature_groups": ("lbp", "glcm")}, "eval": {"n": 5}}
    saved = m.load_json(m.save_json(result, tmp_path / "rf__cv5.json"))
    assert m.differing_settings(saved, result, keys) == []  # numpy numbers and tuples survive the comparison
    changed = {**result, "level": "tier", "params": {"n_estimators": 20, "class_weight": "balanced"}}
    assert m.differing_settings(saved, changed, keys) == ["level", "params"]
    assert m.differing_settings(saved, {"name": "rf"}, keys) == list(keys)  # a missing setting counts as different
    assert m.differing_settings({}, {}, keys) == []
