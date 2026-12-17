#!/usr/bin/env python
"""Train and evaluate the CNN under the same protocols as the classical models.

    python scripts/train_cnn.py                    # fit on train, score on validation
    python scripts/train_cnn.py --protocol cv      # blocked 5-fold cross-validation over the 40 time windows
    python scripts/train_cnn.py --protocol forward # fit on the earliest windows, score the latest

The CNN reads pixels. On the first run the patches of the whole index are
written to one memory-mapped file (9.9 GB, artifacts/cache/pixels.npy); later
runs reuse it. As the proposal says, a model is fitted on every hazard patch
and at most 20 other patches per image (--cap-per-image); it is scored on every
patch of the held-out part. Results go to results/cnn/, the held-out
predictions of a cross-validation to results/predictions/, in the form the
figures, the tables and scripts/compare_models.py read.

Needs PyTorch. Training uses the GPU if there is one (Apple's or CUDA).
"""
from __future__ import annotations

import argparse
import inspect
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import classical  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402
import patch_store  # noqa: E402
from labels import DEFAULT_HAZARD_THRESHOLD  # noqa: E402


def capped_rows(index, hazard_threshold: float, cap_per_image: int | None):
    """Row positions a model may be fitted on: every hazard patch at this rule, at most ``cap_per_image`` others per image."""
    if cap_per_image is None:
        return None
    relabeled = index.assign(label=patch_index.relabel(index, hazard_threshold))
    return patch_store.cap_per_image(relabeled, cap_per_image)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset", help="saved patch dataset")
    parser.add_argument("--data", default=None, help="dataset folder, read only to build the pixel file "
                                                     "(default: $TERRASAFE_DATA, then ./ai4mars_data)")
    parser.add_argument("--pixels", default="artifacts/cache/pixels.npy", help="memory-mapped pixel file")
    parser.add_argument("--protocol", choices=("split", "cv", "forward"), default="split")
    parser.add_argument("--level", choices=tuple(classical.LEVELS), default="terrain")
    parser.add_argument("--hazard-threshold", type=float, default=DEFAULT_HAZARD_THRESHOLD)
    parser.add_argument("--cap-per-image", type=int, default=20, metavar="N",
                        help="fit on every hazard patch plus at most N other patches per image (default 20)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hazard-oversample", type=float, default=5.0)
    parser.add_argument("--widths", type=int, nargs="+", default=None, metavar="N",
                        help="channels of the convolution blocks, one number per block (default: 32 64 128 128)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="mps, cuda or cpu (default: the first that is available)")
    parser.add_argument("--out", default="results/cnn", help="folder for the result files")
    parser.add_argument("--tag", default=None, help="appended to the model name, to keep variants apart")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing result file even if it was made with other settings")
    parser.add_argument("--predictions", default="results/predictions",
                        help="folder for the held-out predictions of a cross-validation run")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap replicates for the intervals")
    args = parser.parse_args(argv)

    import cnn

    index, _, manifest = patch_index.load_index(args.artifacts)
    name = "cnn" if args.tag is None else f"cnn-{args.tag}"
    params = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                  hazard_oversample=args.hazard_oversample, seed=args.seed)
    if args.widths is not None:  # recorded only when given, so that a default run keeps the settings of the stored results
        if min(args.widths) < 1:
            parser.error("--widths: every block needs at least one channel")
        params["widths"] = list(args.widths)
    run = {"split": classical.run_split, "cv": classical.run_cv, "forward": classical.run_forward}[args.protocol]
    defaults = inspect.signature(run).parameters
    protocol = f"cv{defaults['n_folds'].default}" if args.protocol == "cv" else args.protocol
    patch_size = manifest["params"]["patch_size"]
    fit_selection = {"cap_per_image": args.cap_per_image, "max_fit_rows": None, "feature_groups": None}
    planned = dict(level=args.level, hazard_threshold=args.hazard_threshold, params=params,
                   target_recall=defaults["target_recall"].default, n_features=patch_size * patch_size,
                   fit_selection=fit_selection)
    try:  # before the pixel file is built or anything is trained
        metrics.refuse_other_settings(classical.result_path(args.out, name, protocol), planned,
                                      classical.RESULT_SETTINGS, overwrite=args.overwrite)
        if args.protocol == "cv":  # the stored predictions belong to the same run as the result file
            classical.refuse_other_predictions(Path(args.predictions) / f"{name}__{protocol}.npz", planned,
                                               overwrite=args.overwrite)
    except FileExistsError as error:
        parser.error(str(error))

    pixels = patch_store.materialize_pixels(index, args.pixels, args.data, patch_size=patch_size)
    fit_positions = capped_rows(index, args.hazard_threshold, args.cap_per_image)
    pool = "train" if args.protocol == "split" else "train + val"  # each protocol fits on its own part of the pool
    in_pool = index["split"].isin(pool.split(" + ")).to_numpy()
    n_fit = int(in_pool.sum()) if fit_positions is None else int(in_pool[fit_positions].sum())
    print(f"{len(index):,} patches of {patch_size} x {patch_size} pixels | protocol {args.protocol}, level {args.level}, "
          f"hazard threshold {args.hazard_threshold:g} | {n_fit:,} rows of {pool} to fit on"
          + ("" if fit_positions is None else f" (at most {args.cap_per_image} non-hazard patches per image)"), flush=True)

    factory = partial(cnn.CnnModel, device=args.device, verbose=True, **params)
    settings = dict(name=name, level=args.level, hazard_threshold=args.hazard_threshold,
                    fit_positions=fit_positions, n_boot=args.n_boot, params=params)
    held_out = None
    if args.protocol == "cv":
        result, held_out = run(factory, pixels, index, return_predictions=True, **settings)
    else:
        result = run(factory, pixels, index, **settings)
    result["fit_selection"] = fit_selection
    result["n_features"] = int(np.prod(pixels.shape[1:]))
    try:
        path = classical.save_result(result, args.out, overwrite=args.overwrite)
    except FileExistsError as error:
        parser.error(str(error))
    if held_out is not None:
        classical.save_predictions(held_out, Path(args.predictions) / f"{name}__{result['protocol']}.npz", result)
    scored = result["eval"]
    at_ten = next((b["recall"] for b in scored["budgets"] if abs(b["alert_rate"] - 0.10) < 1e-9), float("nan"))
    print(f"{name} {result['protocol']}: AUPRC {scored['hazard_curve']['auprc']:.3f} | recall at 10% flagged {at_ten:.3f} "
          f"| fit {result['fit_seconds']:.0f} s -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
