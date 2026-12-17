#!/usr/bin/env python
"""Stored cross-validation predictions, scored on a stretch of time windows by itself.

    python scripts/score_windows.py logreg rf cnn

The forward check scores the latest windows of the mission with a model that
has only seen earlier ones. Its recall at the transferred threshold cannot be
set beside the cross-validated recall on the same windows, because the two
thresholds flag different shares of the patches there. This script gives the
like-for-like numbers: the cross-validated predictions of each model
(results/predictions/<name>__cv5.npz), restricted to those windows and ranked
among themselves, with hazard recall at 5%, 10% and 20% of these patches
flagged, the AUPRC, and the share that must be flagged for the target recall.
Nothing is fitted. Saves <out>/<name>__cv5.json.

Without --windows the stretch is the one the forward check scores: the last
fifth of the windows (see classical.run_forward).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import classical  # noqa: E402
import labels  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402


def score(index, predictions: dict, first: int, last: int, *, hazard_threshold: float, target_recall: float) -> dict:
    """The held-out predictions of the windows ``first`` to ``last`` (inclusive), scored among themselves."""
    rows = index.iloc[predictions["positions"]]
    window = rows["window"].to_numpy()
    inside = (window >= first) & (window <= last)
    if not inside.any():
        raise ValueError(f"the predictions hold no patch of the windows {first} to {last}")
    y_tier = labels.tier_labels(rows[list(labels.COUNT_COLUMNS)].to_numpy(), hazard_threshold)[inside]
    if not (y_tier == labels.HAZARD).any():
        raise ValueError(f"the windows {first} to {last} hold no hazard patch")
    scored = metrics.evaluate(y_tier, predictions["tier_proba"][inside], target_recalls=(target_recall,), n_boot=0)
    return {
        "n": int(inside.sum()),
        "n_hazard": int((y_tier == labels.HAZARD).sum()),
        "auprc": scored["hazard_curve"]["auprc"],
        "budgets": [{"alert_rate": b["alert_rate"], "recall": b["recall"]} for b in scored["budgets"]],
        "flagged_share_for_target": scored["tuned"][0]["alert_rate"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+", help="models whose stored predictions to score")
    parser.add_argument("--windows", nargs=2, type=int, metavar=("FIRST", "LAST"), default=None,
                        help="first and last window of the stretch; default: the windows the forward check scores")
    parser.add_argument("--protocol", default="cv5", help="protocol suffix of the prediction files")
    parser.add_argument("--artifacts", default="artifacts/patch_dataset", help="saved patch dataset")
    parser.add_argument("--predictions", default="results/predictions", help="folder of the .npz files")
    parser.add_argument("--hazard-threshold", type=float, default=labels.DEFAULT_HAZARD_THRESHOLD)
    parser.add_argument("--target-recall", type=float, default=0.95)
    parser.add_argument("--out", default="results/forward_windows")
    args = parser.parse_args(argv)

    files = {name: Path(args.predictions) / f"{name}__{args.protocol}.npz" for name in args.names}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        parser.error(f"no stored predictions at {', '.join(missing)} (run the cross-validation first)")
    index, _, _ = patch_index.load_index(args.artifacts)
    if args.windows is None:
        n_windows = int(index.loc[index["split"].isin(classical.CV_SPLITS), "window"].max()) + 1
        first, last = round(0.6 * n_windows) + round(0.2 * n_windows), n_windows - 1
    else:
        first, last = args.windows
    for name, path in files.items():
        predictions = classical.load_predictions(path)
        try:
            scored = score(index, predictions, first, last, hazard_threshold=args.hazard_threshold,
                           target_recall=args.target_recall)
        except ValueError as error:
            parser.error(f"{name}: {error}")
        # "scored", not "eval": the figure and table scripts take any file with an "eval" entry for a model run.
        result = {"name": name, "protocol": "windows", "predictions": args.protocol, "windows": [first, last],
                  "hazard_threshold": args.hazard_threshold, "target_recall": args.target_recall,
                  "settings": predictions["settings"], "scored": scored}
        metrics.save_json(result, Path(args.out) / f"{name}__{args.protocol}.json")
        at = {round(100 * b["alert_rate"]): b["recall"] for b in scored["budgets"]}
        print(f"{name}, windows {first} to {last} ({scored['n']:,} patches, {scored['n_hazard']} hazard): AUPRC "
              f"{scored['auprc']:.3f} | recall at 5 / 10 / 20% flagged {at[5]:.1%} / {at[10]:.1%} / {at[20]:.1%} | "
              f"flagged for {args.target_recall:.0%} recall {scored['flagged_share_for_target']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
