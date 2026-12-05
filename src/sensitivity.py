"""Hazard-threshold sensitivity: how much do the results lean on the 20% rule?

A patch is labeled hazard when at least 20% of its labeled pixels are big
rock. That 20% is a judgment call, so the proposal promises to repeat the
experiment at 10% and 30%. The kept patches do not depend on the threshold (a
patch is dropped for having too few labeled pixels, whatever they show), so
"re-extracting" at another threshold is a relabel of the saved patch index:
features and pixels stay as they are and only the labels move.

Two things are reported:

* ``label_shift_table``: how many patches of each split change tier when the
  threshold moves. This needs no model.
* ``run_sensitivity``: a grid of evaluations. A model is trained with labels at
  threshold a and scored against the evaluation labels at threshold b, for
  every pair. The diagonal (a == b) answers "what if the project had used a
  throughout". The other cells separate the two things a different threshold
  changes: what the model learned, and which patches the score counts as
  hazard. Predictions do not depend on b, so the grid costs one fit per
  threshold.

The harness does not know what a model is. It hands ``fit_predict`` row
positions into the index and the labels to fit, and gets probabilities back: a
classical model uses the positions to index a feature matrix, the CNN to index
a pixel array.

With ``protocol="split"`` each model is fitted on the training split and scored
on validation. Validation holds few hazard patches (and a different number at
each threshold), so small differences between cells are noise there. With
``protocol="cv"`` every training threshold goes through the blocked
cross-validation over time windows instead, and the cells are scored on the
held-out predictions for all train and val patches: five fits per threshold.

One training choice does follow the threshold. The proposal's training set
keeps every hazard patch and caps the rest per image, and which patches are
hazard is the very thing being varied. The rows to fit on can therefore be
given as a function of the threshold (``fit_positions``).

"Threshold" here always means the labeling threshold, a share of big-rock
pixels. The cut on a model's hazard score that reaches the target recall is
called the tuned threshold.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

import labels
import metrics
import patch_index

LEVELS = {"terrain": labels.TERRAIN, "tier": labels.TIERS}  # label level -> class names, hazard class last
SUMMARY_COLUMNS = ("train_threshold", "eval_threshold", "n_hazard_eval", "hazard_share", "auprc", "recall_at_10",
                   "tuned_flagged_share", "tuned_precision", "tuned_threshold", "hazard_recall", "hazard_precision",
                   "macro_f1")
_CURVE_ARRAYS = ("precision", "recall", "thresholds")

# fit_predict(fit_positions, y_fit, eval_positions) -> probabilities [len(eval_positions), K]
FitPredict = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def _check_thresholds(thresholds) -> list[float]:
    values = [float(t) for t in thresholds]
    if not values:
        raise ValueError("need at least one hazard threshold")
    if not all(0 < t <= 1 for t in values):
        raise ValueError(f"hazard thresholds are fractions in (0, 1], got {values}")
    if len(set(values)) != len(values):
        raise ValueError(f"hazard thresholds must be distinct, got {values}")
    return values


def label_shift_table(
    index: pd.DataFrame,
    thresholds=labels.SENSITIVITY_THRESHOLDS,
    reference: float = labels.DEFAULT_HAZARD_THRESHOLD,
) -> pd.DataFrame:
    """Tier counts per split at each hazard threshold, and how many patches change tier.

    One row per (split, threshold) with columns ``split, threshold, safe,
    caution, hazard, n_changed``. ``n_changed`` counts the patches whose tier
    differs from their tier at the ``reference`` threshold. Labels come from
    the pixel counts, so the stored ``label`` column plays no part.
    """
    thresholds = _check_thresholds(thresholds)
    _check_thresholds([reference])
    split = index["split"].astype(str).to_numpy()
    present = set(split)
    names = [s for s in patch_index.SPLITS if s in present] + sorted(present - set(patch_index.SPLITS))
    at_reference = patch_index.relabel(index, reference)
    at = {t: patch_index.relabel(index, t) for t in thresholds}
    rows = []
    for name in names:
        in_split = split == name
        for t in thresholds:
            y = at[t][in_split]
            rows.append({"split": name, "threshold": t, **labels.tier_counts(y),
                         "n_changed": int((y != at_reference[in_split]).sum())})
    return pd.DataFrame(rows, columns=["split", "threshold", *labels.TIERS, "n_changed"])


def _fit_rows(train_rows: np.ndarray, fit_positions, threshold: float, n_rows: int) -> np.ndarray:
    """Rows a model may be fitted on at one training threshold: the given rows, thinned if asked."""
    if fit_positions is None:
        return train_rows
    chosen = np.asarray(fit_positions(threshold) if callable(fit_positions) else fit_positions)
    if chosen.ndim != 1 or (chosen.size and not np.issubdtype(chosen.dtype, np.integer)):
        raise ValueError("fit_positions must be a 1-D array of integer row positions into the index")
    if chosen.size and (chosen.min() < 0 or chosen.max() >= n_rows):
        raise ValueError(f"fit_positions must lie in 0..{n_rows - 1}")
    return np.intersect1d(train_rows, chosen)


def run_sensitivity(
    fit_predict: FitPredict,
    index: pd.DataFrame,
    *,
    thresholds=labels.SENSITIVITY_THRESHOLDS,
    reference: float = labels.DEFAULT_HAZARD_THRESHOLD,
    level: str = "terrain",
    protocol: str = "split",
    n_folds: int = 5,
    train_split: str = "train",
    eval_split: str = "val",
    fit_positions: np.ndarray | Callable[[float], np.ndarray] | None = None,
    target_recall: float = 0.95,
    n_boot: int = 0,
    seed: int = 0,
    name: str = "",
) -> dict:
    """Train at every hazard threshold and score against labels at every threshold.

    ``fit_predict(fit_positions, y_fit, eval_positions)`` fits a fresh model on
    the given rows and returns ``[len(eval_positions), K]`` probabilities, with
    K = 4 terrain classes for ``level="terrain"`` (reduced to tiers here) and
    K = 3 tiers for ``level="tier"``.

    ``protocol="split"`` calls it once per threshold: fit on ``train_split``,
    score ``eval_split``. ``protocol="cv"`` calls it ``n_folds`` times per
    threshold, each time fitting on all folds but one and scoring that one, and
    the cells are evaluated on the pooled held-out predictions for every train
    and val patch (``patch_index.fold_ids``).

    ``fit_positions`` restricts the rows a model is fitted on (evaluation rows
    are never thinned). It is an array of row positions, used at every
    threshold, or a function ``threshold -> positions`` for a rule that depends
    on the labels, like the per-image cap.

    Returns a JSON-ready dict. ``cells`` holds one ``metrics.evaluate`` result
    per (train_threshold, eval_threshold) pair, with intervals over time windows
    when ``n_boot`` is set; the precision-recall curve arrays are kept on the
    diagonal only. ``fits`` records what the models of each threshold were
    trained on and how long their ``fit_predict`` calls took, ``label_shift``
    the rows of ``label_shift_table``.
    """
    if level not in LEVELS:
        raise ValueError(f"level must be one of {tuple(LEVELS)}, got {level!r}")
    if protocol not in ("split", "cv"):
        raise ValueError(f"protocol must be 'split' or 'cv', got {protocol!r}")
    thresholds = _check_thresholds(thresholds)
    label_shift = label_shift_table(index, thresholds, reference).to_dict("records")
    n_classes = len(LEVELS[level])
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy()
    split = index["split"].astype(str).to_numpy()
    if protocol == "split":
        rounds = [(np.flatnonzero(split == train_split), np.flatnonzero(split == eval_split))]
    else:
        fold = patch_index.fold_ids(index, n_folds)
        rounds = [(np.flatnonzero((fold >= 0) & (fold != k)), np.flatnonzero(fold == k)) for k in range(n_folds)]
    eval_rows = np.sort(np.concatenate([scored for _, scored in rounds]))
    if not len(eval_rows):
        raise ValueError(f"the index has no rows with split {eval_split!r} to evaluate on")
    where = np.full(len(index), -1, dtype=np.int64)  # index row -> row of the pooled predictions
    where[eval_rows] = np.arange(len(eval_rows))
    tier_at = {t: patch_index.relabel(index, t) for t in thresholds}
    groups = patch_index.bootstrap_groups(index.iloc[eval_rows])

    fits, cells = [], []
    for a in thresholds:
        proba = np.zeros((len(eval_rows), n_classes))
        fitted, seconds = [], 0.0
        for candidates, scored_rows in rounds:
            fit_rows = _fit_rows(candidates, fit_positions, a, len(index))
            if not len(fit_rows):
                raise ValueError(f"no rows to fit on at threshold {a} (split {train_split!r}, protocol {protocol})")
            y_fit = labels.terrain_labels(counts[fit_rows], a) if level == "terrain" else tier_at[a][fit_rows]
            start = time.perf_counter()
            predicted = np.asarray(fit_predict(fit_rows, y_fit, scored_rows), dtype=np.float64)
            seconds += time.perf_counter() - start
            if predicted.shape != (len(scored_rows), n_classes):
                raise ValueError(
                    f"fit_predict must return [{len(scored_rows)}, {n_classes}] probabilities at level {level!r}, "
                    f"got {predicted.shape}"
                )
            proba[where[scored_rows]] = metrics.check_probabilities(predicted, "fit_predict")
            fitted.append(fit_rows)
        tier_proba = metrics.collapse_to_tiers(proba) if level == "terrain" else proba
        used = np.unique(np.concatenate(fitted))
        fits.append({"train_threshold": a, "n_fit": int(len(used)), "n_fits": len(rounds),
                     "counts": labels.tier_counts(tier_at[a][used]), "seconds": seconds})
        for b in thresholds:
            scored = metrics.evaluate(tier_at[b][eval_rows], tier_proba, groups=groups,
                                      target_recalls=(target_recall,), n_boot=n_boot, seed=seed)
            if a != b:  # the curve is only drawn where a model is scored on the labels it was trained for
                for key in _CURVE_ARRAYS:
                    del scored["hazard_curve"][key]
            cells.append({"train_threshold": a, "eval_threshold": b, "eval": scored})
    return {
        "name": name,
        "level": level,
        "protocol": "split" if protocol == "split" else f"cv{n_folds}",
        "thresholds": thresholds,
        "reference": float(reference),
        "target_recall": float(target_recall),
        "train_split": train_split if protocol == "split" else "train + val, all folds but the scored one",
        "eval_split": eval_split if protocol == "split" else "train + val, held out",
        "bootstrap_unit": "time window (image for rows without one)",
        "label_shift": label_shift,
        "fits": fits,
        "cells": cells,
    }


def sklearn_fit_predict(model_factory: Callable[[], object], X, n_classes: int) -> FitPredict:
    """A ``fit_predict`` for scikit-learn models on a feature matrix aligned with the index rows.

    Each call fits ``model_factory()`` on ``X[fit_positions]`` and returns its
    probabilities for ``X[eval_positions]`` in ``n_classes`` columns, with zeros
    for a class the fit labels did not contain.
    """

    def fit_predict(fit_positions, y_fit, eval_positions) -> np.ndarray:
        from classical import predict_proba_aligned  # imported here so this module loads without classical.py

        model = model_factory()
        model.fit(X[fit_positions], y_fit)
        return predict_proba_aligned(model, X[eval_positions], n_classes)

    return fit_predict


# What makes two sensitivity grids of one model different experiments.
RESULT_SETTINGS = ("protocol", "level", "thresholds", "reference", "target_recall", "params", "n_features",
                   "fit_selection")


def save_result(result: dict, out_dir, *, overwrite: bool = False) -> Path:
    """Write a grid as ``<out_dir>/<name>__sensitivity.json``.

    As with ``classical.save_result``, a file with other settings (protocol,
    label level, model parameters, the rows fitted on) is not replaced unless
    ``overwrite`` is set: the report is built from this file.
    """
    name = str(result["name"])
    if not name or "/" in name or "\\" in name:
        raise ValueError(f"result name {name!r} cannot be used as a file name")
    path = Path(out_dir) / f"{name}__sensitivity.json"
    if path.exists() and not overwrite:
        differing = metrics.differing_settings(metrics.load_json(path), result, RESULT_SETTINGS)
        if differing:
            raise FileExistsError(
                f"{path} holds a grid with other settings ({', '.join(differing)}). Give this run its own name "
                "(--tag on the command line) or pass overwrite=True (--overwrite) to replace it.")
    return metrics.save_json(result, path)


def summary_table(result: dict) -> pd.DataFrame:
    """The headline numbers of each cell, one row per (train_threshold, eval_threshold).

    ``hazard_share`` is the share of evaluation patches that are hazard under
    the cell's evaluation threshold; precision and AUPRC rise with it, so
    compare those only between cells with the same evaluation threshold.
    ``recall_at_10`` is the hazard recall when a tenth of all patches is
    flagged. ``tuned_threshold`` is the hazard-score cut that reaches the target
    recall on the evaluation rows themselves, ``tuned_flagged_share`` and
    ``tuned_precision`` what that cut costs. ``hazard_recall``,
    ``hazard_precision`` and ``macro_f1`` are at the argmax decision. Also reads
    a result loaded back from JSON, where undefined values are null.
    """
    rows = []
    for cell in result["cells"]:
        scored = cell["eval"]
        argmax, tuned = scored["argmax"], scored["tuned"][0]
        at_ten = next((b["recall"] for b in scored.get("budgets", ()) if abs(b["alert_rate"] - 0.10) < 1e-9), None)
        rows.append((cell["train_threshold"], cell["eval_threshold"], scored["support"][labels.TIERS[labels.HAZARD]],
                     scored["hazard_curve"]["prevalence"], scored["hazard_curve"]["auprc"], at_ten,
                     tuned["alert_rate"], tuned["precision"], tuned["threshold"], argmax["hazard_recall"],
                     argmax["hazard_precision"], argmax["macro_f1"]))
    table = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
    as_float = [c for c in SUMMARY_COLUMNS if c != "n_hazard_eval"]
    table[as_float] = table[as_float].astype(float)
    table["n_hazard_eval"] = table["n_hazard_eval"].astype(int)
    return table
