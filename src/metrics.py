"""Evaluation metrics for TerraSafe classifiers.

The question that matters is a safety one: of the patches that really are
hazard, how many does the model flag, and what does that cost in false alarms?
So besides the usual summary (accuracy, macro-F1, confusion matrix) this module
treats hazard as the positive class and reports its precision-recall curve, the
score threshold needed to reach a target recall, and what happens when a
threshold picked on one set of images is applied to another.

Patches are not independent: patches of one image tend to be right or wrong
together, and so do images taken from one rover stop. The confidence intervals
therefore resample whole groups (a cluster bootstrap). The caller chooses the
group. For this data use ``patch_index.bootstrap_groups``: the time window,
which is the unit the split and the folds were drawn in, and the image for
test rows, which have no window. Rover stops or images as groups give
intervals about half as wide, too narrow to set next to the reported ones.

A bootstrap cannot say anything when the hazard patches sit in a handful of
groups (the expert test set has all of its hazard patches in one image). In that
case the hazard intervals are left empty with a note, and the counts speak for
themselves. With a few more groups an interval is given but flagged as likely
too narrow.

Hazard recall at the default decision depends on the class weights a model was
trained with, and recall at a tuned threshold is fixed by construction, so
neither can rank models. For that the module reports recall at fixed alert
budgets (the share of all patches a model may flag) and paired differences
between two models over the same resampled groups.

Everything works for any number of classes as long as the hazard class is the
last one. That holds for both label levels used in the project: the three risk
tiers (safe, caution, hazard) and the four terrain classes (..., big rock).
"""
from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path
from statistics import NormalDist

import numpy as np

from labels import TERRAIN_TO_TIER, TIERS

# With hazard patches in fewer groups than MIN_HAZARD_GROUPS, a bootstrap interval
# for a hazard statistic mostly reflects which few groups were drawn, so none is
# given. Below FEW_HAZARD_GROUPS one is given but flagged as likely too narrow.
MIN_HAZARD_GROUPS = 5
FEW_HAZARD_GROUPS = 20
DEFAULT_ALERT_BUDGETS = (0.05, 0.10, 0.20)

TUNED_SOURCE = "chosen on the evaluated labels"
TRANSFERRED_SOURCE = "given by the caller"


def _labels(y, name: str, n_classes: int) -> np.ndarray:
    """Class ids as int64, refusing fractional values and ids outside 0..n_classes-1."""
    y = np.asarray(y)
    if y.dtype.kind == "f" and y.size and not np.all(y == np.floor(y)):
        raise ValueError(f"{name} must hold integer class ids")
    y = y.astype(np.int64)
    if y.size and (y.min() < 0 or y.max() >= n_classes):
        raise ValueError(f"{name} has labels outside 0..{n_classes - 1}")
    return y


def _scores(score) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    if np.isnan(score).any():
        raise ValueError("scores contain NaN")
    return score


def confusion_matrix(y_true, y_pred, n_classes: int = len(TIERS)) -> np.ndarray:
    """Counts with true classes in rows and predicted classes in columns."""
    y_true = _labels(y_true, "y_true", n_classes)
    y_pred = _labels(y_pred, "y_pred", n_classes)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true {y_true.shape} and y_pred {y_pred.shape} differ in shape")
    return np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def _ratio(numerator, denominator) -> np.ndarray:
    """Elementwise division that gives NaN where the denominator is zero."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    out = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), np.nan)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def _stats(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics from confusion matrices of shape ``[..., K, K]`` (hazard is class K-1)."""
    cm = np.asarray(cm, dtype=np.float64)
    hits = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)
    total = support.sum(axis=-1)
    recall = _ratio(hits, support)
    precision = _ratio(hits, predicted)
    f1 = _ratio(2 * hits, support + predicted)
    f1 = np.where(support > 0, f1, np.nan)  # a class with no true examples has no F1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows give NaN, which is what we want
        macro_f1 = np.nanmean(f1, axis=-1)
        balanced_accuracy = np.nanmean(recall, axis=-1)
    return {
        "accuracy": _ratio(hits.sum(axis=-1), total),
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "hazard_recall": recall[..., -1],
        "hazard_precision": precision[..., -1],
        "alert_rate": _ratio(predicted[..., -1], total),
    }


def summarize(cm, class_names=TIERS, confidence: float = 0.95) -> dict:
    """Readable summary of one confusion matrix.

    Macro-F1 and balanced accuracy average over the classes that actually occur
    in the true labels, so a split without hazard patches is not scored as a
    failure on hazard. Undefined ratios are NaN.
    """
    cm = np.asarray(cm, dtype=np.int64)
    if cm.shape != (len(class_names), len(class_names)):
        raise ValueError(f"expected a {len(class_names)}x{len(class_names)} matrix, got {cm.shape}")
    s = _stats(cm)
    return {
        "n": int(cm.sum()),
        "accuracy": float(s["accuracy"]),
        "balanced_accuracy": float(s["balanced_accuracy"]),
        "macro_f1": float(s["macro_f1"]),
        "per_class": {
            name: {
                "precision": float(s["precision"][k]),
                "recall": float(s["recall"][k]),
                "f1": float(s["f1"][k]),
                "support": int(cm[k].sum()),
            }
            for k, name in enumerate(class_names)
        },
        "hazard_recall": float(s["hazard_recall"]),
        "hazard_precision": float(s["hazard_precision"]),
        "hazard_recall_wilson": list(wilson_interval(int(cm[-1, -1]), int(cm[-1].sum()), confidence)),
        "hazard_missed": int(cm[-1].sum() - cm[-1, -1]),
        "hazard_as_" + class_names[0]: int(cm[-1, 0]),  # the worst error: hazard called safe
        "alert_rate": float(s["alert_rate"]),
        "confusion": cm.tolist(),
    }


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion.

    Treats the ``n`` trials as independent. Patches from one image are not, so
    for patch-level rates this is a lower bound on the real uncertainty.
    """
    if n <= 0:
        return (math.nan, math.nan)
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return (low, high)


def _ranking(score):
    """Order of decreasing score, and the last index of each run of tied scores."""
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    tie_end = np.flatnonzero(np.concatenate([sorted_score[1:] != sorted_score[:-1], [True]]))
    return order, sorted_score, tie_end


def _cumulative(is_hazard_sorted, tie_end, weights_sorted=None):
    """Caught hazard and flagged samples at each distinct threshold, from the highest score down.

    ``is_hazard_sorted`` is in order of decreasing score; with weights the counts
    are weighted (a bootstrap replicate weights each sample by how often its
    group was drawn).
    """
    w = np.ones(len(is_hazard_sorted)) if weights_sorted is None else weights_sorted
    return np.cumsum(w * is_hazard_sorted)[tie_end], np.cumsum(w)[tie_end]


def _area(caught, flagged) -> float:
    """Step-wise area under the precision-recall curve (average precision)."""
    if caught.size == 0 or caught[-1] <= 0:
        return math.nan
    kept = flagged > 0
    recall = caught[kept] / caught[-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * caught[kept] / flagged[kept]))


def _recall_at_budget(caught, flagged, budget: float) -> float:
    """Hazard recall when ``budget`` of all samples is flagged, interpolating between tied scores."""
    if caught.size == 0 or caught[-1] <= 0 or flagged[-1] <= 0:
        return math.nan
    return float(np.interp(budget, np.concatenate([[0.0], flagged / flagged[-1]]),
                           np.concatenate([[0.0], caught / caught[-1]])))


def _first_reaching(caught, target_recall: float) -> int:
    """Index of the highest threshold whose recall reaches the target."""
    return min(int(np.searchsorted(caught / caught[-1], target_recall, side="left")), len(caught) - 1)


def hazard_curve(is_hazard, score, max_points: int = 200) -> dict:
    """Precision-recall curve of the hazard score, with its area (AUPRC).

    Thresholds run from high to low, so recall increases along the arrays. The
    curve is thinned to about ``max_points`` points spread evenly in recall.
    AUPRC is always computed from the full curve.
    """
    is_hazard = np.asarray(is_hazard, dtype=bool)
    score = _scores(score)
    n, n_pos = len(score), int(is_hazard.sum())
    out = {"auprc": math.nan, "prevalence": n_pos / n if n else math.nan, "n_hazard": n_pos,
           "precision": [], "recall": [], "thresholds": []}
    if n_pos == 0:
        return out
    order, sorted_score, tie_end = _ranking(score)
    caught, flagged = _cumulative(is_hazard[order], tie_end)
    auprc, precision, recall = _area(caught, flagged), caught / flagged, caught / caught[-1]
    thresholds = sorted_score[tie_end]
    pick = np.searchsorted(recall, np.linspace(0, 1, max(max_points, 2)), side="left").clip(0, len(recall) - 1)
    pick = np.unique(np.concatenate([[0], pick, [len(recall) - 1]]))
    out.update(auprc=auprc, precision=precision[pick].tolist(), recall=recall[pick].tolist(),
               thresholds=thresholds[pick].tolist())
    return out


def operating_point(is_hazard, score, threshold: float, confidence: float = 0.95) -> dict:
    """Hazard recall, precision and alert rate when flagging ``score >= threshold``."""
    is_hazard = np.asarray(is_hazard, dtype=bool)
    flagged = _scores(score) >= threshold
    n_pos, n_flagged = int(is_hazard.sum()), int(flagged.sum())
    caught = int((flagged & is_hazard).sum())
    return {
        "threshold": float(threshold),
        "recall": caught / n_pos if n_pos else math.nan,
        "precision": caught / n_flagged if n_flagged else math.nan,
        "alert_rate": n_flagged / len(flagged) if len(flagged) else math.nan,
        "n_hazard": n_pos,
        "n_flagged": n_flagged,
        "missed": n_pos - caught,
        "recall_wilson": list(wilson_interval(caught, n_pos, confidence)),
    }


def _check_target(target_recall: float) -> None:
    if not 0 < target_recall <= 1:  # also false for NaN
        raise ValueError(f"target recall must be in (0, 1], got {target_recall}")


def threshold_for_recall(is_hazard, score, target_recall: float = 0.95, confidence: float = 0.95) -> dict:
    """The highest score threshold that still catches ``target_recall`` of the hazard patches.

    Returns the operating point at that threshold. With no hazard patches the
    threshold is NaN.
    """
    _check_target(target_recall)
    is_hazard = np.asarray(is_hazard, dtype=bool)
    score = _scores(score)
    positives = np.sort(score[is_hazard])
    n_pos = len(positives)
    if n_pos == 0:
        point = operating_point(is_hazard, score, math.nan, confidence)
    else:
        # Smallest count of caught positives whose share reaches the target. The two loops
        # correct the ceil when target * n_pos rounds to the wrong side of an integer.
        needed = min(max(math.ceil(target_recall * n_pos), 1), n_pos)
        while needed > 1 and (needed - 1) / n_pos >= target_recall:
            needed -= 1
        while needed < n_pos and needed / n_pos < target_recall:
            needed += 1
        point = operating_point(is_hazard, score, positives[n_pos - needed], confidence)
    return {"target_recall": target_recall, **point}


def recall_at_alert_rate(is_hazard, score, budget: float) -> float:
    """Hazard recall when the ``budget`` share of samples with the highest scores is flagged.

    This is the number to compare models on: unlike recall at the default
    decision it does not depend on class weights, and unlike recall at a tuned
    threshold it is not fixed in advance. Tied scores are split proportionally.
    """
    if not 0 < budget <= 1:
        raise ValueError(f"alert budget must be in (0, 1], got {budget}")
    is_hazard = np.asarray(is_hazard, dtype=bool)
    order, _, tie_end = _ranking(_scores(score))
    return _recall_at_budget(*_cumulative(is_hazard[order], tie_end), budget)


def predict_with_threshold(proba, threshold: float) -> np.ndarray:
    """Hard labels: hazard when its probability reaches ``threshold``, else the likeliest other class."""
    proba = np.asarray(proba, dtype=np.float64)
    y = proba[:, :-1].argmax(axis=1)
    y[proba[:, -1] >= threshold] = proba.shape[1] - 1
    return y


def collapse_to_tiers(terrain_proba) -> np.ndarray:
    """Four terrain-class probabilities -> three tier probabilities (bedrock and sand add up)."""
    terrain_proba = np.asarray(terrain_proba, dtype=np.float64)
    if terrain_proba.ndim != 2 or terrain_proba.shape[1] != len(TERRAIN_TO_TIER):
        raise ValueError(f"expected [n, {len(TERRAIN_TO_TIER)}] terrain probabilities, got {terrain_proba.shape}")
    tiers = np.zeros((len(terrain_proba), len(TIERS)))
    for terrain, tier in enumerate(TERRAIN_TO_TIER):
        tiers[:, tier] += terrain_proba[:, terrain]
    return tiers


def _interval(values, confidence: float) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if np.isnan(values).all():
        return [math.nan, math.nan]
    tail = (1 - confidence) / 2
    return [float(v) for v in np.nanquantile(values, [tail, 1 - tail])]


_CI_KEYS = ("accuracy", "balanced_accuracy", "macro_f1", "hazard_recall", "hazard_precision", "alert_rate")
_HAZARD_KEYS = ("balanced_accuracy", "macro_f1", "hazard_recall", "hazard_precision")
_EMPTY = [math.nan, math.nan]


def _few_groups_note(n_hazard_groups: int) -> str | None:
    """Why hazard intervals are missing or doubtful for this many hazard-holding groups, if they are."""
    if 0 < n_hazard_groups < MIN_HAZARD_GROUPS:
        return (f"hazard patches sit in {n_hazard_groups} group(s); with fewer than {MIN_HAZARD_GROUPS} "
                "an interval for a hazard statistic is not meaningful, so none is given")
    if MIN_HAZARD_GROUPS <= n_hazard_groups < FEW_HAZARD_GROUPS:
        return (f"hazard patches sit in only {n_hazard_groups} groups; with fewer than {FEW_HAZARD_GROUPS} "
                "the intervals for hazard statistics are likely too narrow")
    return None


def _group_draws(groups, n: int, n_boot: int, seed: int):
    """Group id per sample and, per bootstrap replicate, how often each group was drawn."""
    groups = np.asarray(groups)
    if groups.shape != (n,):
        raise ValueError(f"groups must give one cluster id per sample: expected shape ({n},), got {groups.shape}")
    _, group_id = np.unique(groups, return_inverse=True)
    n_groups = int(group_id.max()) + 1 if group_id.size else 0
    if n_groups == 0 or n_boot <= 0:
        return group_id, n_groups, np.zeros((0, n_groups))
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=n_boot).astype(np.float64)
    return group_id, n_groups, draws


def _hazard_groups(y_true, group_id, n_classes: int) -> int:
    return int(np.unique(group_id[y_true == n_classes - 1]).size)


def _decision_intervals(y_true, y_pred, group_id, draws, n_classes: int, confidence: float) -> dict:
    """Intervals for hard decisions. ``draws`` is ``[n_boot, n_groups]`` group multiplicities."""
    n_groups = draws.shape[1]
    cell = group_id * n_classes * n_classes + y_true * n_classes + y_pred
    per_group = np.bincount(cell, minlength=n_groups * n_classes * n_classes).reshape(n_groups, n_classes, n_classes)
    replicates = (draws @ per_group.reshape(n_groups, -1)).reshape(len(draws), n_classes, n_classes)
    s = _stats(replicates)
    # A replicate that lost a class averages over fewer classes: a different statistic. Leave it out.
    present = per_group.sum(axis=(0, 2)) > 0
    lost_a_class = (replicates.sum(axis=-1)[:, present] == 0).any(axis=1)
    for key in ("macro_f1", "balanced_accuracy"):
        s[key] = np.where(lost_a_class, np.nan, s[key])
    out = {key: _interval(s[key], confidence) for key in _CI_KEYS}
    out["hazard_free_replicates"] = int(np.isnan(s["hazard_recall"]).sum())
    out["class_missing_replicates"] = int(lost_a_class.sum())
    if 0 < _hazard_groups(y_true, group_id, n_classes) < MIN_HAZARD_GROUPS:
        out.update({key: list(_EMPTY) for key in _HAZARD_KEYS})
    return out


def _ranked_replicates(is_hazard, score, group_id, draws, target_recalls=(), alert_budgets=()) -> dict:
    """Per-replicate values of everything that needs the ranking of the scores.

    ``auprc``; for each target recall the precision, alert rate and threshold of
    the tuned point; for each alert budget the recall. A tuned threshold is
    chosen again inside every replicate, so the spread covers the uncertainty of
    "precision at the target recall" and not only of one fixed threshold.
    """
    order, sorted_score, tie_end = _ranking(score)
    hazard_sorted, group_sorted = is_hazard[order].astype(np.float64), group_id[order]
    thresholds = sorted_score[tie_end]
    blank = np.full(len(draws), np.nan)
    out = {"auprc": blank.copy(),
           "tuned": [{"precision": blank.copy(), "alert_rate": blank.copy(), "threshold": blank.copy()}
                     for _ in target_recalls],
           "budgets": [blank.copy() for _ in alert_budgets]}
    for b, draw in enumerate(draws):
        caught, flagged = _cumulative(hazard_sorted, tie_end, draw[group_sorted])
        if caught[-1] <= 0:
            continue
        out["auprc"][b] = _area(caught, flagged)
        for values, target in zip(out["tuned"], target_recalls):
            at = _first_reaching(caught, target)
            values["precision"][b] = caught[at] / flagged[at]
            values["alert_rate"][b] = flagged[at] / flagged[-1]
            values["threshold"][b] = thresholds[at]
        for values, budget in zip(out["budgets"], alert_budgets):
            values[b] = _recall_at_budget(caught, flagged, budget)
    return out


def bootstrap_decisions(y_true, y_pred, groups, *, n_classes: int = len(TIERS), n_boot: int = 1000,
                        confidence: float = 0.95, seed: int = 0) -> dict:
    """Cluster-bootstrap intervals for hard decisions ``y_pred``.

    Whole groups (rover stops, or images) are resampled with replacement.
    Returns an interval per statistic: accuracy, balanced accuracy, macro-F1,
    hazard recall, hazard precision and alert rate. ``n_hazard_groups`` says how
    many groups hold hazard patches; below ``MIN_HAZARD_GROUPS`` the hazard
    intervals are NaN and a ``note`` says why.
    """
    y_true = _labels(y_true, "y_true", n_classes)
    y_pred = _labels(y_pred, "y_pred", n_classes)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true {y_true.shape} and y_pred {y_pred.shape} differ in shape")
    group_id, n_groups, draws = _group_draws(groups, len(y_true), n_boot, seed)
    n_hazard_groups = _hazard_groups(y_true, group_id, n_classes)
    out = {"method": "percentile bootstrap over groups", "n_groups": n_groups, "n_hazard_groups": n_hazard_groups,
           "n_boot": n_boot, "confidence": confidence}
    if len(draws):
        out.update(_decision_intervals(y_true, y_pred, group_id, draws, n_classes, confidence))
        if _few_groups_note(n_hazard_groups):
            out["note"] = _few_groups_note(n_hazard_groups)
    return out


def bootstrap_ci(
    y_true,
    proba,
    groups,
    *,
    threshold: float | None = None,
    target_recalls=(),
    alert_budgets=(),
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Cluster-bootstrap intervals for predicted probabilities.

    ``groups`` gives each sample's cluster (time window, rover stop or image). Returns:

    * ``argmax``: intervals when each sample gets its likeliest class;
    * ``at_threshold``: intervals for the decision at ``threshold``, held fixed;
    * ``tuned``: for each target recall, intervals for precision, alert rate and
      threshold when the threshold is chosen again in every replicate;
    * ``budgets``: for each alert budget, an interval for the recall;
    * ``auprc``.
    """
    proba = np.asarray(proba, dtype=np.float64)
    n_classes = proba.shape[1]
    y_true = _labels(y_true, "y_true", n_classes)
    for target in target_recalls:
        _check_target(target)
    group_id, n_groups, draws = _group_draws(groups, len(y_true), n_boot, seed)
    n_hazard_groups = _hazard_groups(y_true, group_id, n_classes)
    out = {"method": "percentile bootstrap over groups", "n_groups": n_groups, "n_hazard_groups": n_hazard_groups,
           "n_boot": n_boot, "confidence": confidence, "argmax": None, "at_threshold": None,
           "tuned": [{"target_recall": t, "precision": list(_EMPTY), "alert_rate": list(_EMPTY),
                      "threshold": list(_EMPTY)} for t in target_recalls],
           "budgets": [{"alert_rate": b, "recall": list(_EMPTY)} for b in alert_budgets],
           "auprc": list(_EMPTY)}
    if not len(draws):
        return out
    out["argmax"] = _decision_intervals(y_true, proba.argmax(axis=1), group_id, draws, n_classes, confidence)
    if threshold is not None and not math.isnan(threshold):
        out["at_threshold"] = _decision_intervals(
            y_true, predict_with_threshold(proba, threshold), group_id, draws, n_classes, confidence)
    if _few_groups_note(n_hazard_groups):
        out["note"] = _few_groups_note(n_hazard_groups)
    if n_hazard_groups >= MIN_HAZARD_GROUPS:
        values = _ranked_replicates(y_true == n_classes - 1, _scores(proba[:, -1]), group_id, draws,
                                    target_recalls, alert_budgets)
        out["auprc"] = _interval(values["auprc"], confidence)
        for entry, tuned in zip(out["tuned"], values["tuned"]):
            entry.update({key: _interval(v, confidence) for key, v in tuned.items()})
        for entry, recalls in zip(out["budgets"], values["budgets"]):
            entry["recall"] = _interval(recalls, confidence)
    return out


def _ranking_statistics(caught, flagged, target_recalls, alert_budgets) -> dict:
    """AUPRC, recall at each alert budget, and alert rate and precision at each target recall."""
    out = {"auprc": _area(caught, flagged)}
    for budget in alert_budgets:
        out["budget", budget] = _recall_at_budget(caught, flagged, budget)
    for target in target_recalls:
        at = _first_reaching(caught, target) if caught.size and caught[-1] > 0 else None
        out["tuned", target, "alert_rate"] = flagged[at] / flagged[-1] if at is not None else math.nan
        out["tuned", target, "precision"] = caught[at] / flagged[at] if at is not None else math.nan
    return out


def compare(
    y_true,
    proba_a,
    proba_b,
    groups,
    *,
    target_recalls=(0.95,),
    alert_budgets=DEFAULT_ALERT_BUDGETS,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Paired comparison of two models scored on the same samples (b minus a).

    Both models are evaluated on the same resampled groups, so what the two share
    (hard windows, easy windows) cancels out of the difference. Two models whose
    separate intervals overlap can still differ clearly here. Reports AUPRC,
    recall at each alert budget, and the alert rate and precision at each target
    recall, each with both values, the difference and its interval.
    """
    proba_a, proba_b = np.asarray(proba_a, dtype=np.float64), np.asarray(proba_b, dtype=np.float64)
    if proba_a.shape[0] != proba_b.shape[0]:
        raise ValueError("the two models must be scored on the same samples")
    n_classes = proba_a.shape[1]
    y_true = _labels(y_true, "y_true", n_classes)
    for target in target_recalls:
        _check_target(target)
    is_hazard = y_true == n_classes - 1
    group_id, n_groups, draws = _group_draws(groups, len(y_true), n_boot, seed)
    n_hazard_groups = _hazard_groups(y_true, group_id, n_classes)
    usable = len(draws) > 0 and n_hazard_groups >= MIN_HAZARD_GROUPS

    points, replicates = [], []
    for proba in (proba_a, proba_b):
        order, sorted_score, tie_end = _ranking(_scores(proba[:, -1]))
        hazard_sorted, group_sorted = is_hazard[order].astype(np.float64), group_id[order]
        points.append(_ranking_statistics(*_cumulative(hazard_sorted, tie_end), target_recalls, alert_budgets))
        if usable:
            per_draw = [_ranking_statistics(*_cumulative(hazard_sorted, tie_end, draw[group_sorted]),
                                            target_recalls, alert_budgets) for draw in draws]
            replicates.append({key: np.array([values[key] for values in per_draw]) for key in points[-1]})

    def entry(key) -> dict:
        a, b = points[0][key], points[1][key]
        ci = _interval(replicates[1][key] - replicates[0][key], confidence) if usable else list(_EMPTY)
        return {"a": float(a), "b": float(b), "difference": float(b - a), "ci": ci}

    out = {
        "method": "paired percentile bootstrap over groups (b minus a)",
        "n_groups": n_groups, "n_hazard_groups": n_hazard_groups, "n_boot": n_boot, "confidence": confidence,
        "auprc": entry("auprc"),
        "budgets": [{"alert_rate": budget, "recall": entry(("budget", budget))} for budget in alert_budgets],
        "tuned": [{"target_recall": target, "alert_rate": entry(("tuned", target, "alert_rate")),
                   "precision": entry(("tuned", target, "precision"))} for target in target_recalls],
    }
    if _few_groups_note(n_hazard_groups):
        out["note"] = _few_groups_note(n_hazard_groups)
    return out


def evaluate(
    y_true,
    proba,
    *,
    class_names=TIERS,
    groups=None,
    target_recalls=(0.95,),
    alert_budgets=DEFAULT_ALERT_BUDGETS,
    threshold: float | None = None,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
    max_curve_points: int = 200,
) -> dict:
    """Full evaluation of predicted class probabilities. Returns a JSON-ready dict.

    * ``argmax``: summary when each patch gets its likeliest class.
    * ``hazard_curve``: precision-recall curve and AUPRC of the hazard score.
    * ``tuned``: for each target recall, the threshold that reaches it on these
      same data, and the summary at that threshold. The threshold has seen the
      labels it is scored on, so the recall is reached by construction and says
      nothing about how the threshold carries over to other data.
    * ``transferred``: the operating point and summary at ``threshold``, a value
      chosen on other data. This is what a deployed threshold would deliver.
    * ``budgets``: hazard recall when a fixed share of all patches is flagged.
      Use these to compare models.
    * ``ci``: cluster-bootstrap intervals when ``groups`` is given. Each tuned
      point also gets a ``ci`` (threshold chosen again in every replicate) and
      the transferred point a ``ci`` for its fixed threshold.

    ``proba`` is ``[n, K]`` with columns in ``class_names`` order, hazard last.
    """
    proba = np.asarray(proba, dtype=np.float64)
    n_classes = len(class_names)
    y_true = _labels(y_true, "y_true", n_classes)
    if proba.ndim != 2 or proba.shape != (len(y_true), n_classes):
        raise ValueError(f"proba must be [{len(y_true)}, {n_classes}], got {proba.shape}")
    if not np.isfinite(proba).all():
        raise ValueError("proba contains NaN or infinity")
    is_hazard, score = y_true == n_classes - 1, proba[:, -1]

    def summary_at(y_pred):
        return summarize(confusion_matrix(y_true, y_pred, n_classes), class_names, confidence)

    result = {
        "n": int(len(y_true)),
        "classes": list(class_names),
        "confidence": confidence,
        "support": {name: int((y_true == k).sum()) for k, name in enumerate(class_names)},
        "argmax": summary_at(proba.argmax(axis=1)) if len(y_true) else None,
        "hazard_curve": hazard_curve(is_hazard, score, max_curve_points),
        "tuned": [],
        "transferred": None,
        "budgets": [{"alert_rate": b, "recall": recall_at_alert_rate(is_hazard, score, b)} for b in alert_budgets],
        "ci": None,
    }
    for target in target_recalls:
        point = threshold_for_recall(is_hazard, score, target, confidence)
        point["threshold_source"] = TUNED_SOURCE
        if point["n_hazard"]:
            point["summary"] = summary_at(predict_with_threshold(proba, point["threshold"]))
        result["tuned"].append(point)
    if threshold is not None and not math.isnan(threshold):
        point = operating_point(is_hazard, score, threshold, confidence)
        point["threshold_source"] = TRANSFERRED_SOURCE
        point["summary"] = summary_at(predict_with_threshold(proba, threshold))
        result["transferred"] = point
    if groups is not None:
        ci = bootstrap_ci(y_true, proba, groups, threshold=threshold, target_recalls=tuple(target_recalls),
                          alert_budgets=tuple(alert_budgets), n_boot=n_boot, confidence=confidence, seed=seed)
        for point, intervals in zip(result["tuned"], ci.pop("tuned")):
            point["ci"] = {k: v for k, v in intervals.items() if k != "target_recall"}
            point["ci"]["method"] = "threshold chosen again in every replicate"
        for point, intervals in zip(result["budgets"], ci.pop("budgets")):
            point["ci"] = intervals["recall"]
        at_threshold = ci.pop("at_threshold")
        if result["transferred"] is not None:
            result["transferred"]["ci"] = at_threshold
        result["ci"] = ci
    return result


def to_jsonable(obj):
    """Convert numpy values to plain Python, and NaN or infinity to None, for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def check_probabilities(proba, source: str = "the model") -> np.ndarray:
    """``proba`` as a float array, after checking that every row is a probability distribution.

    Scores that are not probabilities would still rank patches, and every
    number downstream would come out different without an error: summing the
    scores of two terrain classes into a tier only means something for
    probabilities. The usual way to get here is a network that returns its
    outputs before the softmax.
    """
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2:
        raise ValueError(f"{source} must return a 2-D array of class probabilities, got shape {proba.shape}")
    if not np.isfinite(proba).all():
        raise ValueError(f"{source} returned NaN or infinite probabilities")
    if proba.size and (proba.min() < -1e-6 or proba.max() > 1 + 1e-6
                       or not np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)):
        raise ValueError(f"{source} must return probabilities: every row non-negative and summing to 1 "
                         "(a network has to apply the softmax to its outputs first)")
    return proba


def _settings(result: dict, keys) -> dict:
    """The settings ``keys`` of a result as they read after a JSON round trip, without the number of workers."""
    settings = json.loads(json.dumps(to_jsonable({key: result.get(key) for key in keys}), allow_nan=False))
    if isinstance(settings.get("params"), dict):  # n_jobs changes how fast a model is fitted, not what it is
        settings["params"] = {key: value for key, value in settings["params"].items() if key != "n_jobs"}
    return settings


def differing_settings(saved: dict, result: dict, keys) -> list[str]:
    """Those of ``keys`` on which a result read back from disk and a new result disagree.

    Used before a result file is replaced: a rerun with the same settings may
    overwrite it, a run with other settings (another label level, a subset of
    the rows, other model parameters) should not do so unnoticed. ``n_jobs``
    among the model parameters is not counted.
    """
    old, new = _settings(saved, keys), _settings(result, keys)
    return [key for key in keys if old[key] != new[key]]


def refuse_other_settings(path, result: dict, keys, *, overwrite: bool = False) -> None:
    """Raise FileExistsError if ``path`` holds a result whose settings ``keys`` differ from those of ``result``.

    ``result`` needs to hold the settings only, so this can run before any
    model is fitted. Nothing is raised for a missing file, for equal settings
    (a rerun) or with ``overwrite``.
    """
    path = Path(path)
    if overwrite or not path.exists():
        return
    differing = differing_settings(load_json(path), result, keys)
    if differing:
        raise FileExistsError(
            f"{path} holds a result with other settings ({', '.join(differing)}). Give this run its own name "
            "(--tag on the command line) or pass overwrite=True (--overwrite) to replace it.")


def save_json(obj, path) -> Path:
    """Write a result dict as strict JSON (NaN becomes null)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written under another name and moved into place: a write cut short must not leave half a result behind,
    # because scripts take "the file exists" for "the run is done".
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(to_jsonable(obj), indent=2, allow_nan=False) + "\n")
    os.replace(partial, path)
    return path


def load_json(path) -> dict:
    return json.loads(Path(path).read_text())
