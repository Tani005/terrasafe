#!/usr/bin/env python
"""The one evaluation on the expert-labeled test sets. Run it once, when everything else is final.

    python scripts/evaluate_test.py

For each model with a cross-validation result, this fits the model one last
time on all training and validation patches, with the settings of that result,
and scores the Curiosity expert test set and the MER expert test set. Nothing
is chosen here: the hazard threshold is the one the cross-validation fixed
(``final_threshold``, the threshold that reaches the target recall on all
held-out scores), and the default decision is the most probable risk level.

The two test sets are reported apart. The Curiosity set measures safe and
caution; it holds a handful of hazard patches, so hazard is reported as counts.
The MER set comes from other rovers and cameras, so what it measures is
transfer across missions.

A result that is already there is not replaced: the test sets are meant to be
looked at once. --overwrite exists for a rerun after a bug, and says so in the
file.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import classical  # noqa: E402
import labels  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402
import patch_store  # noqa: E402

DEFAULT_RUNS = ("results/classical/logreg__cv5.json", "results/classical/rf__cv5.json", "results/cnn/cnn__cv5.json")
SOURCES = {"curiosity": "test", "mer": "test_mer"}


def score_source(rows: pd.DataFrame, tier_proba: np.ndarray, y_tier: np.ndarray, threshold: float, n_boot: int) -> dict:
    """Results on one test set: the usual evaluation at the fixed threshold, and the hazard patches as counts."""
    hazard = y_tier == labels.HAZARD
    flagged = tier_proba[:, labels.HAZARD] >= threshold
    default = tier_proba.argmax(axis=1)
    images = rows["image_id"].to_numpy()
    out = {
        "n": int(len(rows)), "n_images": int(pd.unique(images).size),
        "support": labels.tier_counts(y_tier),
        "confusion_default": metrics.confusion_matrix(y_tier, default, n_classes=len(labels.TIERS)).tolist(),
        "accuracy_default": float((default == y_tier).mean()),
        "recall_default": {tier: (float((default[y_tier == k] == k).mean()) if (y_tier == k).any() else None)
                           for k, tier in enumerate(labels.TIERS)},
        "hazard": {
            "n": int(hazard.sum()), "n_images": int(pd.unique(images[hazard]).size),
            "caught_at_threshold": int((flagged & hazard).sum()),
            "caught_default": int((default[hazard] == labels.HAZARD).sum()),
        },
        "flagged_share_at_threshold": float(flagged.mean()),
        "flagged_share_default": float((default == labels.HAZARD).mean()),
        "threshold": float(threshold),
    }
    if hazard.any():
        lo, hi = metrics.wilson_interval(out["hazard"]["caught_at_threshold"], out["hazard"]["n"])
        out["hazard"]["recall_at_threshold_wilson"] = [lo, hi]  # as if the patches were independent, which they are not
    out["eval"] = metrics.evaluate(y_tier, tier_proba, class_names=labels.TIERS,
                                   groups=patch_index.bootstrap_groups(rows), threshold=threshold, n_boot=n_boot)
    return out


def build_model(result: dict, jobs: int | None, device: str | None):
    """A fresh model with the settings of a cross-validation result, and whether it reads pixels."""
    family, params = result["name"].split("-")[0], dict(result.get("params") or {})
    if family == "cnn":
        import cnn

        return cnn.CnnModel(device=device, **params), True
    if family not in classical.MODELS:
        raise ValueError(f"{result['name']}: no model of that name")
    if family == "rf" and jobs is not None:
        params["n_jobs"] = jobs
    return classical.MODELS[family](**params), False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset")
    parser.add_argument("--data", default=None)
    parser.add_argument("--features-cache", default="artifacts/cache/features_handcrafted.npy")
    parser.add_argument("--pixels", default="artifacts/cache/pixels.npy")
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS), metavar="RESULT.json",
                        help="cross-validation results of the models to evaluate")
    parser.add_argument("--out", default="results/test")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true", help="evaluate again although a test result exists")
    args = parser.parse_args(argv)

    runs = []
    for path in map(Path, args.runs):
        if not path.is_file():
            parser.error(f"{path} does not exist: every model needs its cross-validation result first")
        runs.append(json.loads(path.read_text()))
    out = Path(args.out)
    existing = [name for name in (run["name"] for run in runs) if (out / f"{name}__test.json").exists()]
    if existing and not args.overwrite:
        parser.error(f"the test sets were already evaluated for {', '.join(existing)} ({out}). They are meant to be "
                     "looked at once; pass --overwrite only to repeat a run that was wrong.")

    index, _, manifest = patch_index.load_index(args.artifacts)
    patch_size = manifest["params"]["patch_size"]
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy()
    is_dev = index["split"].isin(classical.CV_SPLITS).to_numpy()
    features = pixels = None
    for result in runs:
        name, level, rule = result["name"], result["level"], result["hazard_threshold"]
        model, reads_pixels = build_model(result, args.jobs, args.device)
        if reads_pixels:
            if pixels is None:
                pixels = patch_store.materialize_pixels(index, args.pixels, args.data, patch_size=patch_size)
            X = pixels
        else:
            if features is None:
                import features as feature_module

                features = patch_store.compute_features(index, feature_module.extract_features, args.data,
                                                        patch_size=patch_size, n_jobs=args.jobs,
                                                        cache_path=args.features_cache,
                                                        feature_names=feature_module.FEATURE_NAMES)
            groups = (result.get("fit_selection") or {}).get("feature_groups")
            if groups:
                raise ValueError(f"{name} was evaluated on a subset of the features; the test evaluation is for the main models")
            X = features
        y_tier = labels.tier_labels(counts, rule)
        y_model = labels.terrain_labels(counts, rule) if level == "terrain" else y_tier
        fit = is_dev.copy()
        cap = (result.get("fit_selection") or {}).get("cap_per_image")
        if cap is not None:  # the same rule the cross-validation fitted under
            kept = np.zeros(len(index), dtype=bool)
            kept[patch_store.cap_per_image(index.assign(label=y_tier), cap)] = True
            fit &= kept
        fit_rows = np.flatnonzero(fit)
        print(f"{name}: fitting on {len(fit_rows):,} training and validation patches", flush=True)
        model.fit(X[fit_rows], y_model[fit_rows])
        n_classes = len(classical.LEVELS[level])
        record = {"name": name, "protocol": "test", "level": level, "hazard_threshold": rule,
                  "params": result.get("params") or {}, "fit_selection": result.get("fit_selection"),
                  "n_fit": int(len(fit_rows)), "threshold_source": "final_threshold of the cross-validation",
                  "target_recall": result["target_recall"], "evaluated_on": date.today().isoformat(),
                  "repeated": bool(existing), "sources": {}}
        for source, split in SOURCES.items():
            rows = np.flatnonzero((index["split"] == split).to_numpy())
            if not len(rows):
                continue
            proba = classical.predict_proba_aligned(model, X[rows], n_classes)
            tier_proba = metrics.collapse_to_tiers(proba) if level == "terrain" else proba
            record["sources"][source] = score_source(index.iloc[rows], tier_proba, y_tier[rows],
                                                     result["final_threshold"], args.n_boot)
        path = metrics.save_json(record, out / f"{name}__test.json")
        for source, scored in record["sources"].items():
            hazard = scored["hazard"]
            print(f"  {source:<9s} {scored['n']:>5,} patches | accuracy {scored['accuracy_default']:.3f} | hazard caught "
                  f"{hazard['caught_at_threshold']} of {hazard['n']} at the threshold ({hazard['caught_default']} by "
                  f"default) | flagged {scored['flagged_share_at_threshold']:.1%}", flush=True)
        print(f"  -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
