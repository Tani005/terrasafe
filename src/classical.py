"""Classical baselines: logistic regression and a random forest on handcrafted features.

These are the two cheap models the CNN is compared against. Each one reads a
single row of numbers per patch (the handcrafted features), which is what makes
them small and fast, and the project question is how much hazard recall that
economy costs.

The module holds the two model definitions and two ways of scoring them:

* ``run_split`` fits on the training split and scores another split, validation
  by default. It is quick, but hazard patches are spread so unevenly over the
  mission that one validation split is a noisy estimate.
* ``run_cv`` is blocked cross-validation over the time windows. Every train/val
  patch is scored once, by a model that never saw its window. The hazard
  threshold of each fold is chosen on the held-out scores of the other folds,
  so the recall and precision at that threshold show what a threshold tuned on
  some terrain delivers on other terrain. Results are also broken down by
  window, because the pooled figure averages over very different stretches.
* ``run_forward`` fits on the earliest windows and scores the latest, which is
  the situation of a rover: it has only seen the terrain behind it.

Confidence intervals resample whole time windows. The split and the folds were
drawn window by window, so that is the unit that varies; resampling images or
patches would understate the uncertainty several times over.

A model predicts either the four terrain classes (``level="terrain"``, the
proposal's design, where the risk tier follows from the terrain class) or the
three tiers directly (``level="tier"``). The main evaluation is on tiers in both
cases.

Every function takes the patch index and an array ``X`` aligned with it row for
row: the feature matrix for these two models, or the pixel array for a model
that reads pixels. Anything with ``fit``, ``predict_proba`` and ``classes_``
can be run through the same protocols, which is how the CNN is meant to plug
in. Rows are addressed by position, never by ``patch_id``.

Timings (``fit_seconds``, ``predict_seconds``, ``predict_ms_per_1k``) are
wall-clock times of the classifier alone, on features that are already
computed and in whole batches. The logistic regression is fitted on one
thread; the forest fits and predicts on as many cores as its ``n_jobs``
allows. They are not the single-thread latency per frame, which
scripts/benchmark_classical.py measures, feature extraction included.

``X`` may be a memory map. Each fit reads its rows into memory, and so does
each prediction, one after the other: the peak is the larger of the two
copies, not the whole array.
"""
from __future__ import annotations

import json
import math
import pickle
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

import labels
import metrics
import patch_index

LEVELS = {"terrain": labels.TERRAIN, "tier": labels.TIERS}  # label level -> class names, hazard class last
CV_SPLITS = ("train", "val")  # cross-validation never touches the test splits

# Size assumed for one tree node in a compact, deployable forest (see model_footprint).
RF_NODE_BYTES = 16

# A window needs this many hazard patches before its own recall is worth quoting.
MIN_WINDOW_HAZARD = 40


class OneThreadLogisticRegression(LogisticRegression):
    """scikit-learn's logistic regression, fitted with BLAS held to one thread.

    The lbfgs solver calls BLAS twice per iteration on the whole training
    matrix, a few hundred times in a row. With one BLAS thread per core those
    short calls mostly wait on each other, worst of all on a busy machine.
    Measured on the 468,097 training patches with other jobs running: 221 s
    (648 CPU-seconds) per fit with ten BLAS threads, 27 s (16 CPU-seconds) with
    one. The two fits agree to within the solver's stopping tolerance.
    """

    def fit(self, X, y, sample_weight=None):
        with threadpool_limits(limits=1, user_api="blas"):
            return super().fit(X, y, sample_weight=sample_weight)


def make_logreg(C: float = 1.0, class_weight="balanced", max_iter: int = 1000, seed: int = 0) -> Pipeline:
    """Standardized features into multinomial (softmax) logistic regression.

    ``class_weight="balanced"`` weights each class inversely to its frequency, so
    the rare hazard class counts as much in the loss as the common ones.
    """
    classifier = OneThreadLogisticRegression(
        C=C, class_weight=class_weight, max_iter=max_iter, solver="lbfgs", random_state=seed
    )
    return Pipeline([("standardscaler", StandardScaler()), ("logisticregression", classifier)])


def make_random_forest(
    n_estimators: int = 300,
    class_weight="balanced_subsample",
    max_depth: int | None = None,
    min_samples_leaf: int = 5,
    max_features="sqrt",
    max_samples=None,
    n_jobs: int = -1,
    seed: int = 0,
) -> RandomForestClassifier:
    """Random forest; class weights are recomputed on each tree's bootstrap sample."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight=class_weight,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        max_samples=max_samples,
        n_jobs=n_jobs,
        random_state=seed,
    )


MODELS = {"logreg": make_logreg, "rf": make_random_forest}


def predict_proba_aligned(model, X, n_classes: int) -> np.ndarray:
    """Class probabilities as ``[n, n_classes]``, column ``k`` for class id ``k``.

    scikit-learn returns one column per class it saw while fitting. A class that
    was missing from the fit rows gets probability zero here, so the columns
    always line up with the class ids.
    """
    proba = metrics.check_probabilities(model.predict_proba(X), "predict_proba")
    classes = np.asarray(model.classes_)
    if not np.issubdtype(classes.dtype, np.integer) or classes.min() < 0 or classes.max() >= n_classes:
        raise ValueError(f"model classes {classes.tolist()} are not class ids in 0..{n_classes - 1}")
    aligned = np.zeros((len(proba), n_classes))
    aligned[:, classes] = proba
    return aligned


class _ByteCounter:
    """File-like sink that only counts, so a large model is never copied to measure its pickle."""

    def __init__(self) -> None:
        self.n = 0

    def write(self, data) -> int:
        size = memoryview(data).nbytes  # large arrays arrive as buffers, which have no len()
        self.n += size
        return size


def model_footprint(model) -> dict:
    """How big a fitted model is.

    * Logistic regression: ``n_parameters`` counts the coefficients, the
      intercepts and the scaler's mean and scale, the numbers needed to score a
      raw feature vector. ``bytes_float32`` stores each as a 4-byte float.
    * Random forest: ``bytes_estimate`` assumes a flat array of ``RF_NODE_BYTES``
      (16) bytes per node. A split node holds the feature id (int32), the
      threshold (float32) and two child indices (int32 each); a leaf uses the
      same 16 bytes for its class probabilities as float32, which fits up to
      four classes (more classes widen the record to 4 bytes per class).
      scikit-learn 1.6 itself keeps 64 bytes per node plus 8 bytes per class.

    ``pickle_bytes`` is the size of the model as scikit-learn pickles it, or
    None for a model that cannot be pickled (a wrapper that holds a lambda or
    an open handle, say): the size is a detail and must not cost a finished
    run. Other estimators get their class name as ``kind``, ``pickle_bytes``
    and, if the model has an ``n_parameters`` attribute, that number.
    """
    final = model[-1] if isinstance(model, Pipeline) else model
    if isinstance(final, (LogisticRegression, RandomForestClassifier)):
        check_is_fitted(final)
    if isinstance(final, LogisticRegression):
        arrays = [final.coef_, final.intercept_]
        if isinstance(model, Pipeline):
            for _, step in model.steps[:-1]:
                if isinstance(step, StandardScaler):
                    arrays += [a for a in (step.mean_, step.scale_) if a is not None]
        n_parameters = int(sum(a.size for a in arrays))
        out = {"kind": "logreg", "n_parameters": n_parameters, "bytes_float32": 4 * n_parameters}
    elif isinstance(final, RandomForestClassifier):
        trees = [estimator.tree_ for estimator in final.estimators_]
        n_nodes = int(sum(tree.node_count for tree in trees))
        out = {
            "kind": "rf",
            "n_trees": len(trees),
            "n_nodes": n_nodes,
            "max_depth": int(max(tree.max_depth for tree in trees)),
            "bytes_estimate": n_nodes * max(RF_NODE_BYTES, 4 * int(final.n_classes_)),
        }
    else:
        out = {"kind": type(final).__name__}
        if isinstance(getattr(model, "n_parameters", None), (int, np.integer)):
            out["n_parameters"] = int(model.n_parameters)
    counter = _ByteCounter()
    try:
        pickle.dump(model, counter, protocol=pickle.HIGHEST_PROTOCOL)
        out["pickle_bytes"] = counter.n
    except Exception:  # pickle raises whatever the object's own __reduce__ raises
        out["pickle_bytes"] = None
    return out


def cv_fold_ids(index: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Cross-validation fold of every index row; -1 for rows outside train and val (``patch_index.fold_ids``)."""
    return patch_index.fold_ids(index, n_folds)


def _aligned(X, index: pd.DataFrame) -> np.ndarray:
    """``X`` as an array, checked to have one row per index row.

    Feature matrices are ``[len(index), n_features]``. Anything with further
    axes passes too, so a pixel array ``[len(index), 128, 128]`` (in memory or
    memory-mapped) can be handed to a model that reads pixels, such as the CNN.
    """
    X = X if isinstance(X, np.ndarray) else np.asarray(X)
    if X.ndim < 2 or len(X) != len(index):
        raise ValueError(
            f"X must be [len(index), ...] = [{len(index)}, ...], aligned with the index row for row; "
            f"got shape {X.shape}"
        )
    return X


def _targets(index: pd.DataFrame, level: str, hazard_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Labels the model is fitted on at ``level``, and the tier labels it is scored on."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {tuple(LEVELS)}, got {level!r}")
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy()
    y_tier = labels.tier_labels(counts, hazard_threshold)
    y_model = labels.terrain_labels(counts, hazard_threshold) if level == "terrain" else y_tier
    return y_model, y_tier


def _fit_mask(fit_positions, n_rows: int) -> np.ndarray:
    """Boolean mask over index rows: the rows a model may be fitted on."""
    if fit_positions is None:
        return np.ones(n_rows, dtype=bool)
    positions = np.asarray(fit_positions)
    if positions.size == 0:
        positions = positions.astype(np.int64)
    if positions.ndim != 1 or not np.issubdtype(positions.dtype, np.integer):
        raise ValueError("fit_positions must be a 1-D array of integer row positions into the index")
    if positions.size and (positions.min() < 0 or positions.max() >= n_rows):
        raise ValueError(f"fit_positions must lie in 0..{n_rows - 1}")
    mask = np.zeros(n_rows, dtype=bool)
    mask[positions] = True
    return mask


def _to_tiers(proba: np.ndarray, level: str) -> np.ndarray:
    return metrics.collapse_to_tiers(proba) if level == "terrain" else proba


def _fit_predict(model_factory: Callable, X, y, fit_pos, predict_pos, n_classes: int):
    """Fit a fresh model on ``fit_pos`` and predict ``predict_pos``, timing both steps.

    The rows to predict are read only after the fit rows have been released, so
    that a memory-mapped pixel array never has both copies in memory at once.
    """
    model = model_factory()
    X_fit, y_fit = X[fit_pos], y[fit_pos]
    start = time.perf_counter()
    model.fit(X_fit, y_fit)
    fit_seconds = time.perf_counter() - start
    del X_fit
    X_predict = X[predict_pos]
    start = time.perf_counter()
    proba = predict_proba_aligned(model, X_predict, n_classes)
    predict_seconds = time.perf_counter() - start
    return model, proba, fit_seconds, predict_seconds


def _stop_seen(index: pd.DataFrame, eval_pos: np.ndarray, fit_pos: np.ndarray) -> np.ndarray:
    """For each evaluation row: was it taken at a rover stop that also supplied fit rows?"""
    position = index[["site", "drive"]]
    return patch_index.at_seen_position(position.iloc[eval_pos], position.iloc[fit_pos])


def _pooled_point(is_hazard: np.ndarray, flagged: np.ndarray) -> dict:
    """Hazard recall, precision and alert rate of a set of hard decisions."""
    n_hazard, n_flagged = int(is_hazard.sum()), int(flagged.sum())
    caught = int((is_hazard & flagged).sum())
    return {
        "recall": caught / n_hazard if n_hazard else math.nan,
        "precision": caught / n_flagged if n_flagged else math.nan,
        "alert_rate": n_flagged / len(flagged) if len(flagged) else math.nan,
        "n_hazard": n_hazard,
        "n_flagged": n_flagged,
        "missed": n_hazard - caught,
        "recall_wilson": list(metrics.wilson_interval(caught, n_hazard)),
    }


def fold_thresholds(score: np.ndarray, is_hazard: np.ndarray, fold: np.ndarray, target_recall: float,
                    weights: np.ndarray | None = None) -> np.ndarray:
    """One hazard-score threshold per fold, chosen on the held-out scores of all the other folds.

    Fold ``k``'s threshold is the highest one that catches ``target_recall`` of
    the hazard patches outside fold ``k``. Every score involved comes from a
    model that did not see the patch it scores, and none of fold ``k``'s own
    labels takes part. ``weights`` (one per sample) turns it into the weighted
    version a bootstrap replicate needs.
    """
    hazard_score, hazard_fold = score[is_hazard], fold[is_hazard]
    order = np.argsort(-hazard_score, kind="stable")
    hazard_score, hazard_fold = hazard_score[order], hazard_fold[order]
    w = np.ones(len(hazard_score)) if weights is None else weights[is_hazard][order]
    thresholds = np.full(int(fold.max()) + 1, np.nan)
    for k in range(len(thresholds)):
        w_other = np.where(hazard_fold != k, w, 0.0)
        caught = np.cumsum(w_other)
        if caught.size == 0 or caught[-1] <= 0:
            continue
        # The first position whose cumulative share reaches the target always has positive weight.
        reached = int(np.searchsorted(caught / caught[-1], target_recall, side="left"))
        thresholds[k] = hazard_score[min(reached, len(hazard_score) - 1)]
    return thresholds


def _transferred_bootstrap(score, is_hazard, fold, window, target_recall: float, n_boot: int,
                           confidence: float, seed: int) -> dict:
    """Window bootstrap of the pooled transferred operating point.

    Each replicate draws whole windows with replacement, chooses every fold's
    threshold again from the replicate's other folds, and applies it to the
    fold. The interval therefore includes the noise in choosing the thresholds,
    not only the noise in scoring them.
    """
    windows, window_id = np.unique(window, return_inverse=True)
    out = {"method": "percentile bootstrap over time windows, thresholds chosen again in every replicate",
           "n_groups": int(len(windows)), "n_hazard_groups": int(np.unique(window_id[is_hazard]).size),
           "n_boot": n_boot, "confidence": confidence}
    if n_boot <= 0 or not len(windows):
        return out
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(windows), np.full(len(windows), 1 / len(windows)), size=n_boot).astype(np.float64)
    # Sort once by window, then by score, so counts above a threshold are a binary search per window.
    by_window = [np.flatnonzero(window_id == w) for w in range(len(windows))]
    all_sorted = [np.sort(score[rows]) for rows in by_window]
    hazard_sorted = [np.sort(score[rows][is_hazard[rows]]) for rows in by_window]
    window_fold = np.array([fold[rows[0]] for rows in by_window])
    n_all = np.array([len(a) for a in all_sorted], dtype=np.float64)
    n_hazard = np.array([len(h) for h in hazard_sorted], dtype=np.float64)
    values = {key: np.full(n_boot, np.nan) for key in ("recall", "precision", "alert_rate")}
    for b, draw in enumerate(draws):
        thresholds = fold_thresholds(score, is_hazard, fold, target_recall, weights=draw[window_id])
        caught = flagged = 0.0
        for w in np.flatnonzero(draw > 0):
            t = thresholds[window_fold[w]]
            if np.isnan(t):
                continue
            flagged += draw[w] * (n_all[w] - np.searchsorted(all_sorted[w], t, side="left"))
            caught += draw[w] * (n_hazard[w] - np.searchsorted(hazard_sorted[w], t, side="left"))
        total_hazard, total = float(draw @ n_hazard), float(draw @ n_all)
        if total_hazard > 0:
            values["recall"][b] = caught / total_hazard
        if flagged > 0:
            values["precision"][b] = caught / flagged
        if total > 0:
            values["alert_rate"][b] = flagged / total
    tail = (1 - confidence) / 2
    for key, replicate in values.items():
        out[key] = ([float(v) for v in np.nanquantile(replicate, [tail, 1 - tail])]
                    if not np.isnan(replicate).all() else [math.nan, math.nan])
    return out


def window_table(index_rows: pd.DataFrame, is_hazard, flagged, fold=None) -> list[dict]:
    """Per time window: patches, hazard patches, share flagged and hazard recall of a set of decisions."""
    frame = pd.DataFrame({"window": index_rows["window"].to_numpy(), "hazard": is_hazard, "flagged": flagged,
                          "caught": is_hazard & flagged})
    if fold is not None:
        frame["fold"] = fold
    records = []
    for window, rows in frame.groupby("window", sort=True):
        n_hazard = int(rows["hazard"].sum())
        record = {"window": int(window), "n": int(len(rows)), "n_hazard": n_hazard,
                  "flagged_share": float(rows["flagged"].mean()),
                  "recall": float(rows["caught"].sum() / n_hazard) if n_hazard else math.nan,
                  "missed": int(n_hazard - rows["caught"].sum())}
        if fold is not None:
            record["fold"] = int(rows["fold"].iloc[0])
        records.append(record)
    return records


def window_spread(windows: list[dict], min_hazard: int = MIN_WINDOW_HAZARD) -> dict:
    """How unevenly recall is spread over the windows that hold enough hazard patches to judge."""
    rich = [w for w in windows if w["n_hazard"] >= min_hazard]
    if not rich:
        return {"min_hazard": min_hazard, "n_windows": 0}
    recall = np.array([w["recall"] for w in rich])
    share = np.array([w["flagged_share"] for w in windows])
    worst = min(rich, key=lambda w: w["recall"])
    return {
        "min_hazard": min_hazard,
        "n_windows": len(rich),
        "recall_min": float(recall.min()),
        "recall_quartiles": [float(q) for q in np.quantile(recall, [0.25, 0.5, 0.75])],
        "recall_max": float(recall.max()),
        "n_windows_below_0.90": int((recall < 0.90).sum()),
        "worst_window": {key: worst[key] for key in ("window", "n_hazard", "recall", "flagged_share")},
        "flagged_share_min": float(share.min()),
        "flagged_share_max": float(share.max()),
    }


def run_split(
    model_factory: Callable,
    X,
    index: pd.DataFrame,
    *,
    name: str,
    level: str = "terrain",
    hazard_threshold: float = labels.DEFAULT_HAZARD_THRESHOLD,
    train_split: str = "train",
    eval_split: str = "val",
    fit_positions=None,
    threshold: float | None = None,
    target_recall: float = 0.95,
    n_boot: int = 1000,
    seed: int = 0,
    params: dict | None = None,
    return_predictions: bool = False,
):
    """Fit on the rows of ``train_split`` and score the rows of ``eval_split``.

    * ``eval``: ``metrics.evaluate`` on every evaluation row, at tier level.
    * ``eval_strict``: the same without the rows taken at a rover position that
      also supplied fit rows; ``n_dropped`` patches from ``n_dropped_images``
      images are left out.
    * ``eval_terrain`` (``level="terrain"`` only): the four-class evaluation.

    ``fit_positions`` restricts the rows the model may be fitted on; evaluation
    rows are never thinned. ``threshold`` is a hazard-score threshold chosen on
    other data and gives the ``transferred`` entries of the evaluations.
    Intervals resample time windows (``patch_index.bootstrap_groups``); validation has only
    eight, so its intervals come with a note that they are likely too narrow.
    With ``return_predictions`` the tier probabilities of the evaluation rows
    are returned as well, as ``(result, {"positions", "tier_proba"})``.
    """
    X = _aligned(X, index)
    y_model, y_tier = _targets(index, level, hazard_threshold)
    fit_pos = np.flatnonzero((index["split"] == train_split).to_numpy() & _fit_mask(fit_positions, len(index)))
    eval_pos = np.flatnonzero((index["split"] == eval_split).to_numpy())
    if not len(fit_pos):
        raise ValueError(f"no rows to fit on: split {train_split!r} has no rows among the allowed fit positions")
    if not len(eval_pos):
        raise ValueError(f"no rows to evaluate: split {eval_split!r} is empty")

    model, proba, fit_seconds, predict_seconds = _fit_predict(
        model_factory, X, y_model, fit_pos, eval_pos, len(LEVELS[level])
    )
    tier_proba = _to_tiers(proba, level)
    y_eval = y_tier[eval_pos]
    eval_rows = index.iloc[eval_pos]
    groups = patch_index.bootstrap_groups(eval_rows)
    seen = _stop_seen(index, eval_pos, fit_pos)
    scoring = {"target_recalls": (target_recall,), "threshold": threshold, "n_boot": n_boot, "seed": seed}
    eval_strict = metrics.evaluate(y_eval[~seen], tier_proba[~seen], groups=groups[~seen], **scoring)
    eval_strict["n_dropped"] = int(seen.sum())
    eval_strict["n_dropped_images"] = int(eval_rows["image_id"][seen].nunique())

    result = {
        "name": name,
        "protocol": "split",
        "level": level,
        "hazard_threshold": hazard_threshold,
        "target_recall": target_recall,
        "train_split": train_split,
        "eval_split": eval_split,
        "params": dict(params or {}),
        "n_features": int(np.prod(X.shape[1:])),
        "footprint": model_footprint(model),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "predict_ms_per_1k": 1e6 * predict_seconds / len(eval_pos),
        "counts": {"fit": labels.tier_counts(y_tier[fit_pos]), "eval": labels.tier_counts(y_eval)},
        "bootstrap_unit": "time window (image for rows without one)",
        "eval": metrics.evaluate(y_eval, tier_proba, groups=groups, **scoring),
        "eval_strict": eval_strict,
    }
    if level == "terrain":
        result["eval_terrain"] = metrics.evaluate(
            y_model[eval_pos], proba, class_names=labels.TERRAIN, target_recalls=(target_recall,), n_boot=0
        )
    if return_predictions:
        return result, {"positions": eval_pos, "tier_proba": tier_proba.astype(np.float32)}
    return result


def run_cv(
    model_factory: Callable,
    X,
    index: pd.DataFrame,
    *,
    name: str,
    level: str = "terrain",
    hazard_threshold: float = labels.DEFAULT_HAZARD_THRESHOLD,
    n_folds: int = 5,
    fit_positions=None,
    target_recall: float = 0.95,
    n_boot: int = 1000,
    seed: int = 0,
    params: dict | None = None,
    return_predictions: bool = False,
):
    """Blocked cross-validation over time windows, on the train and val rows.

    Round ``k`` fits one model on every fold but ``k`` and scores fold ``k``, so
    each patch is scored once, by a model that never saw its window. With the
    default settings round 0 is the model fitted on the training split and
    scored on validation.

    The hazard threshold of fold ``k`` is then chosen on the held-out scores of
    the other folds (``fold_thresholds``): it reaches the target recall on
    terrain that is not fold ``k``, and how it does on fold ``k`` is the
    transferred result.

    * ``eval``: ``metrics.evaluate`` on the pooled held-out predictions.
    * ``transferred``: the pooled decisions, each fold at its own threshold:
      recall, precision and alert rate, a full ``summary``, and ``ci`` from a
      window bootstrap that chooses the thresholds again in every replicate.
    * ``transferred_strict``: the same without evaluation rows taken at a rover
      stop that also supplied fit rows.
    * ``transferred_unselected``: the same over folds 1 and up only. Fold 0 is
      the validation split, which model choices are made on.
    * ``windows`` and ``window_spread``: the transferred result per time window.
      The pooled recall is an average over mission time; these show the range.
    * ``folds``: one compact record per round.
    * ``final_threshold``: the threshold reaching the target on all held-out
      scores together, the one to deploy with a model fitted on everything.
    * ``eval_terrain`` (``level="terrain"`` only): the pooled four-class evaluation.

    ``fit_positions`` restricts the fit rows only; every row of a fold is
    scored. ``fit_seconds`` and ``predict_seconds`` are totals over the rounds.
    With ``return_predictions`` the held-out tier probabilities are returned as
    well, as ``(result, {"positions", "tier_proba"})``.
    """
    X = _aligned(X, index)
    y_model, y_tier = _targets(index, level, hazard_threshold)
    if n_folds < 2:
        raise ValueError("run_cv needs at least 2 folds")
    fold_all = cv_fold_ids(index, n_folds)
    may_fit = _fit_mask(fit_positions, len(index)) & (fold_all >= 0)
    rows = np.flatnonzero(fold_all >= 0)
    for k in range(n_folds):
        if not (may_fit & (fold_all != k)).any():
            raise ValueError(f"no rows to fit on in round {k}: the allowed fit positions miss its fitting folds")
        if not (y_tier[rows][fold_all[rows] != k] == labels.HAZARD).any():
            raise ValueError(f"no hazard patch outside fold {k} at hazard threshold {hazard_threshold}: "
                             "its threshold cannot be chosen; use fewer folds")

    n_classes = len(LEVELS[level])
    pooled = np.zeros((len(index), n_classes))
    seen_stop = np.zeros(len(index), dtype=bool)
    n_fit, fit_seconds, predict_seconds, model = [], 0.0, 0.0, None
    for k in range(n_folds):
        fit_pos, eval_pos = np.flatnonzero(may_fit & (fold_all != k)), np.flatnonzero(fold_all == k)
        model = None  # let go of the previous round's model before fitting the next one
        model, proba, fit_s, predict_s = _fit_predict(model_factory, X, y_model, fit_pos, eval_pos, n_classes)
        pooled[eval_pos] = proba
        seen_stop[eval_pos] = _stop_seen(index, eval_pos, fit_pos)
        n_fit.append(len(fit_pos))
        fit_seconds += fit_s
        predict_seconds += predict_s

    cv_rows = index.iloc[rows]
    fold, window = fold_all[rows], cv_rows["window"].to_numpy()
    y_true, tier_proba = y_tier[rows], _to_tiers(pooled[rows], level)
    is_hazard, score = y_true == labels.HAZARD, tier_proba[:, -1]
    thresholds = fold_thresholds(score, is_hazard, fold, target_recall)
    flagged = score >= thresholds[fold]
    decisions = np.where(flagged, labels.HAZARD, tier_proba[:, :-1].argmax(axis=1))

    transferred = _pooled_point(is_hazard, flagged)
    transferred["thresholds"] = thresholds.tolist()
    transferred["threshold_source"] = "each fold: chosen on the held-out scores of the other folds"
    transferred["summary"] = metrics.summarize(metrics.confusion_matrix(y_true, decisions))
    transferred["ci"] = _transferred_bootstrap(score, is_hazard, fold, window, target_recall, n_boot, 0.95, seed)
    strict = ~seen_stop[rows]
    transferred_strict = _pooled_point(is_hazard[strict], flagged[strict])
    transferred_strict["n_dropped"] = int((~strict).sum())
    transferred_strict["n_dropped_images"] = int(cv_rows["image_id"][~strict].nunique())
    transferred_strict["n_dropped_hazard"] = int(is_hazard[~strict].sum())
    unselected = fold > 0
    windows = window_table(cv_rows, is_hazard, flagged, fold)

    records = []
    for k in range(n_folds):
        in_fold = fold == k
        scored = metrics.evaluate(y_true[in_fold], tier_proba[in_fold], target_recalls=(target_recall,),
                                  threshold=float(thresholds[k]), n_boot=0)
        records.append({
            "fold": k,
            "windows": np.unique(window[in_fold]).tolist(),
            "n_fit": n_fit[k],
            "n_eval": int(in_fold.sum()),
            "n_hazard_eval": int(is_hazard[in_fold].sum()),
            "hazard_share": float(is_hazard[in_fold].mean()),
            "threshold": float(thresholds[k]),
            "auprc": scored["hazard_curve"]["auprc"],
            "macro_f1": scored["argmax"]["macro_f1"],
            "hazard_recall": scored["argmax"]["hazard_recall"],
            "hazard_precision": scored["argmax"]["hazard_precision"],
            "budgets": [{key: point[key] for key in ("alert_rate", "recall")} for point in scored["budgets"]],
            "tuned": {key: scored["tuned"][0][key] for key in ("recall", "precision", "alert_rate", "threshold")},
            "transferred": {key: scored["transferred"][key] for key in ("recall", "precision", "alert_rate", "missed")},
        })

    result = {
        "name": name,
        "protocol": f"cv{n_folds}",
        "level": level,
        "hazard_threshold": hazard_threshold,
        "target_recall": target_recall,
        "params": dict(params or {}),
        "n_features": int(np.prod(X.shape[1:])),
        "footprint": model_footprint(model),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "predict_ms_per_1k": 1e6 * predict_seconds / len(rows),
        "counts": {"fit": labels.tier_counts(y_tier[may_fit]), "eval": labels.tier_counts(y_true)},
        "bootstrap_unit": "time window",
        "eval": metrics.evaluate(y_true, tier_proba, groups=window, target_recalls=(target_recall,),
                                 n_boot=n_boot, seed=seed),
        "transferred": transferred,
        "transferred_strict": transferred_strict,
        "transferred_unselected": _pooled_point(is_hazard[unselected], flagged[unselected]),
        "final_threshold": metrics.threshold_for_recall(is_hazard, score, target_recall)["threshold"],
        "folds": records,
        "windows": windows,
        "window_spread": window_spread(windows),
    }
    if level == "terrain":
        result["eval_terrain"] = metrics.evaluate(
            y_model[rows], pooled[rows], class_names=labels.TERRAIN, target_recalls=(target_recall,), n_boot=0
        )
    if return_predictions:
        return result, {"positions": rows, "tier_proba": tier_proba.astype(np.float32)}
    return result


def run_forward(
    model_factory: Callable,
    X,
    index: pd.DataFrame,
    *,
    name: str,
    level: str = "terrain",
    hazard_threshold: float = labels.DEFAULT_HAZARD_THRESHOLD,
    n_fit_windows: int | None = None,
    n_calibration_windows: int | None = None,
    fit_positions=None,
    target_recall: float = 0.95,
    n_boot: int = 1000,
    seed: int = 0,
    params: dict | None = None,
) -> dict:
    """Forward-in-time check: fit on the earliest windows, score the latest.

    The cross-validation scores every stretch of the mission with a model that
    has seen terrain on both sides of it. A rover has only seen what lies behind
    it. Here one model is fitted on the first ``n_fit_windows`` time windows, the
    hazard threshold is chosen on the next ``n_calibration_windows``, and both
    are applied to all later windows. Defaults: 60%, 20% and 20% of the windows.
    """
    X = _aligned(X, index)
    y_model, y_tier = _targets(index, level, hazard_threshold)
    in_cv = index["split"].isin(CV_SPLITS).to_numpy()
    window = index["window"].to_numpy()
    n_windows = int(window[in_cv].max()) + 1
    n_fit_windows = round(0.6 * n_windows) if n_fit_windows is None else n_fit_windows
    n_calibration_windows = round(0.2 * n_windows) if n_calibration_windows is None else n_calibration_windows
    if not 0 < n_fit_windows < n_fit_windows + n_calibration_windows < n_windows:
        raise ValueError(f"cannot cut {n_windows} windows into {n_fit_windows} to fit, "
                         f"{n_calibration_windows} to calibrate and at least one to score")
    fit_pos = np.flatnonzero(in_cv & (window < n_fit_windows) & _fit_mask(fit_positions, len(index)))
    cal_pos = np.flatnonzero(in_cv & (window >= n_fit_windows) & (window < n_fit_windows + n_calibration_windows))
    eval_pos = np.flatnonzero(in_cv & (window >= n_fit_windows + n_calibration_windows))
    is_hazard = y_tier == labels.HAZARD
    if not len(fit_pos) or not is_hazard[cal_pos].any():
        raise ValueError("the forward check needs fit rows and at least one hazard patch in the calibration windows")

    n_classes = len(LEVELS[level])
    model, proba, fit_seconds, predict_seconds = _fit_predict(
        model_factory, X, y_model, fit_pos, np.concatenate([cal_pos, eval_pos]), n_classes
    )
    tier_proba = _to_tiers(proba, level)
    cal_proba, eval_proba = tier_proba[: len(cal_pos)], tier_proba[len(cal_pos):]
    threshold = metrics.threshold_for_recall(is_hazard[cal_pos], cal_proba[:, -1], target_recall)["threshold"]
    eval_rows = index.iloc[eval_pos]
    scored = metrics.evaluate(y_tier[eval_pos], eval_proba, groups=patch_index.bootstrap_groups(eval_rows),
                              target_recalls=(target_recall,), threshold=threshold, n_boot=n_boot, seed=seed)
    windows = window_table(eval_rows, is_hazard[eval_pos], eval_proba[:, -1] >= threshold)
    return {
        "name": name,
        "protocol": "forward",
        "level": level,
        "hazard_threshold": hazard_threshold,
        "target_recall": target_recall,
        "params": dict(params or {}),
        "n_features": int(np.prod(X.shape[1:])),
        "fit_windows": [0, n_fit_windows - 1],
        "calibration_windows": [n_fit_windows, n_fit_windows + n_calibration_windows - 1],
        "eval_windows": [n_fit_windows + n_calibration_windows, n_windows - 1],
        "footprint": model_footprint(model),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "predict_ms_per_1k": 1e6 * predict_seconds / len(proba),
        "counts": {"fit": labels.tier_counts(y_tier[fit_pos]), "calibration": labels.tier_counts(y_tier[cal_pos]),
                   "eval": labels.tier_counts(y_tier[eval_pos])},
        "bootstrap_unit": "time window",
        "threshold": threshold,
        "eval": scored,
        "windows": windows,
        "window_spread": window_spread(windows),
    }


def save_predictions(predictions: dict, path, result: dict | None = None) -> Path:
    """Store held-out tier probabilities with the index positions they belong to (``.npz``).

    With ``result`` (the run they come from), its name, protocol and settings
    are stored too, so that the file says which experiment it belongs to.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    described = {} if result is None else {key: result.get(key) for key in ("name", "protocol", *RESULT_SETTINGS)}
    np.savez_compressed(path, positions=predictions["positions"], tier_proba=predictions["tier_proba"],
                        settings=np.array(json.dumps(metrics.to_jsonable(described))))
    return path


def refuse_other_predictions(path, planned: dict, *, overwrite: bool = False) -> None:
    """Raise FileExistsError if ``path`` holds predictions of a run whose settings differ from ``planned``.

    The stored predictions of a model are what the paired comparisons read, so
    a run with other settings must not replace them unnoticed, wherever that
    run writes its result file. Predictions stored without settings are refused
    as well. Nothing is raised for a missing file or with ``overwrite``.
    """
    path = Path(path)
    if overwrite or not path.exists():
        return
    differing = metrics.differing_settings(load_predictions(path)["settings"], planned, RESULT_SETTINGS)
    if differing:
        raise FileExistsError(f"{path} holds the held-out predictions of a run with other settings "
                              f"({', '.join(differing)}). Give this run a --tag, or pass --overwrite to replace them.")


def load_predictions(path) -> dict:
    """Positions and tier probabilities of ``save_predictions``, and under ``settings`` what was stored with them."""
    with np.load(path) as stored:
        settings = json.loads(str(stored["settings"])) if "settings" in stored.files else {}
        return {"positions": stored["positions"], "tier_proba": stored["tier_proba"], "settings": settings}


def compare_models(index: pd.DataFrame, predictions_a: dict, predictions_b: dict, *,
                   hazard_threshold: float = labels.DEFAULT_HAZARD_THRESHOLD, target_recall: float = 0.95,
                   n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired comparison (b minus a) of two models' held-out predictions on the same patches.

    Both must come from the same protocol, so that they cover the same index
    rows. Time windows are resampled, the same ones for both models.
    """
    if not np.array_equal(predictions_a["positions"], predictions_b["positions"]):
        raise ValueError("the two sets of predictions cover different patches")
    rows = index.iloc[predictions_a["positions"]]
    y_tier = labels.tier_labels(rows[list(labels.COUNT_COLUMNS)].to_numpy(), hazard_threshold)
    return metrics.compare(y_tier, predictions_a["tier_proba"], predictions_b["tier_proba"],
                           patch_index.bootstrap_groups(rows),
                           target_recalls=(target_recall,), n_boot=n_boot, seed=seed)


# What makes two results of one model and protocol different experiments.
RESULT_SETTINGS = ("level", "hazard_threshold", "target_recall", "params", "n_features", "fit_selection")


def result_path(out_dir, name: str, protocol: str) -> Path:
    """Where ``save_result`` puts the result of ``name`` under ``protocol`` ("split", "cv5", "forward")."""
    return Path(out_dir) / f"{name}__{protocol}.json"


def save_result(result: dict, out_dir, *, overwrite: bool = False) -> Path:
    """Write one result as ``<out_dir>/<name>__<protocol>.json``.

    A file that is already there is replaced by a rerun with the same settings.
    If its settings differ (label level, hazard threshold, model parameters,
    features, the rows fitted on), this raises FileExistsError unless
    ``overwrite`` is set, so that a quick or variant run cannot silently take
    the place of a reference result. Give such a run its own name.
    """
    name = str(result["name"])
    if not name or "/" in name or "\\" in name:
        raise ValueError(f"result name {name!r} cannot be used as a file name")
    path = result_path(out_dir, name, result["protocol"])
    metrics.refuse_other_settings(path, result, RESULT_SETTINGS, overwrite=overwrite)
    return metrics.save_json(result, path)


def load_results(out_dir) -> list[dict]:
    """Every model result saved in ``out_dir`` by ``save_result``, in file-name order.

    Paired comparisons (``*__compare.json``) live in the same folder and are skipped.
    """
    loaded = (metrics.load_json(path) for path in sorted(Path(out_dir).glob("*__*.json")))
    return [result for result in loaded
            if isinstance(result, dict) and result.get("protocol") not in (None, "compare")]
