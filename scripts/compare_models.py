#!/usr/bin/env python
"""Paired comparison of two models from their stored held-out predictions.

    python scripts/compare_models.py rf rf-compact --out results/ablations

Reads artifacts/cache/predictions/<name>__cv5.npz for both names (written by
scripts/train_classical.py --protocol cv) and scores both models on the same
resampled time windows, so that what the two share cancels out of the
difference. Saves <out>/<a>_vs_<b>__compare.json and prints one line:
differences are the second model minus the first.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import classical  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402
from labels import DEFAULT_HAZARD_THRESHOLD  # noqa: E402


def describe(a: str, b: str, comparison: dict) -> str:
    def entry(e, scale=1.0, digits=3):
        lo, hi = e["ci"]
        return f"{scale * e['difference']:+.{digits}f} [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"

    at_ten = next(x["recall"] for x in comparison["budgets"] if abs(x["alert_rate"] - 0.10) < 1e-9)
    return (f"{b} minus {a}: AUPRC {entry(comparison['auprc'])} | recall at 10% flagged {entry(at_ten, 100, 1)} points"
            f" | patches flagged at the target recall {entry(comparison['tuned'][0]['alert_rate'], 100, 1)} points")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", help="name of the first model's predictions")
    parser.add_argument("b", help="name of the second model's predictions")
    parser.add_argument("--protocol", default="cv5", help="protocol suffix of the prediction files")
    parser.add_argument("--artifacts", default="artifacts/patch_dataset", help="saved patch dataset")
    parser.add_argument("--predictions", default="artifacts/cache/predictions", help="folder of the .npz files")
    parser.add_argument("--hazard-threshold", type=float, default=DEFAULT_HAZARD_THRESHOLD)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out", default="results/classical")
    args = parser.parse_args(argv)

    files = [Path(args.predictions) / f"{name}__{args.protocol}.npz" for name in (args.a, args.b)]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        parser.error(f"no stored predictions at {', '.join(missing)} (run scripts/train_classical.py --protocol cv)")
    index, _, _ = patch_index.load_index(args.artifacts)
    stored = [classical.load_predictions(path) for path in files]
    for name, predictions in zip((args.a, args.b), stored):
        rule = predictions["settings"].get("hazard_threshold")
        if rule is not None and rule != args.hazard_threshold:
            print(f"note: {name} was trained with the hazard rule {rule:g} and is scored here against {args.hazard_threshold:g}")
    comparison = classical.compare_models(index, *stored, hazard_threshold=args.hazard_threshold, n_boot=args.n_boot)
    comparison.update(a=args.a, b=args.b, protocol="compare", hazard_threshold=args.hazard_threshold,
                      settings={name: predictions["settings"] for name, predictions in zip((args.a, args.b), stored)})
    metrics.save_json(comparison, Path(args.out) / f"{args.a}_vs_{args.b}__compare.json")
    print(describe(args.a, args.b, comparison))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
