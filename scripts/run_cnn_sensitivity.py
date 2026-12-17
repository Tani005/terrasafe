#!/usr/bin/env python
"""Hazard-rule sensitivity of the CNN: the same grid as scripts/run_sensitivity.py, on pixels.

    python scripts/run_cnn_sensitivity.py            # 3 rules x 5 folds = 15 trainings

Each training uses every patch that is hazard under the rule being trained and
at most 20 other patches per image, so the cap follows the rule. Saves
results/sensitivity/cnn__sensitivity.json.
"""
from __future__ import annotations

import argparse
import sys
from functools import cache, partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import labels  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402
import patch_store  # noqa: E402
import sensitivity  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset")
    parser.add_argument("--data", default=None)
    parser.add_argument("--pixels", default="artifacts/cache/pixels.npy")
    parser.add_argument("--protocol", choices=("split", "cv"), default="cv")
    parser.add_argument("--cap-per-image", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hazard-oversample", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="results/sensitivity")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)

    import cnn

    index, _, manifest = patch_index.load_index(args.artifacts)
    patch_size = manifest["params"]["patch_size"]
    name = "cnn" if args.tag is None else f"cnn-{args.tag}"
    params = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                  hazard_oversample=args.hazard_oversample, seed=args.seed)
    fit_selection = {"cap_per_image": args.cap_per_image, "max_fit_rows": None}
    thresholds = labels.SENSITIVITY_THRESHOLDS
    planned = dict(protocol="split" if args.protocol == "split" else "cv5", level="terrain", thresholds=list(thresholds),
                   reference=labels.DEFAULT_HAZARD_THRESHOLD, target_recall=0.95, params=params,
                   n_features=patch_size * patch_size, fit_selection=fit_selection)
    try:
        metrics.refuse_other_settings(sensitivity.result_path(args.out, name), planned, sensitivity.RESULT_SETTINGS,
                                      overwrite=args.overwrite)
    except FileExistsError as error:
        parser.error(str(error))

    pixels = patch_store.materialize_pixels(index, args.pixels, args.data, patch_size=patch_size)

    @cache
    def capped(rule: float) -> np.ndarray:  # which patches are hazard is the thing being varied
        return patch_store.cap_per_image(index.assign(label=patch_index.relabel(index, rule)), args.cap_per_image)

    factory = partial(cnn.CnnModel, device=args.device, verbose=True, **params)
    grid = sensitivity.run_sensitivity(sensitivity.sklearn_fit_predict(factory, pixels, 4), index, thresholds=thresholds,
                                       level="terrain", protocol=args.protocol, fit_positions=capped,
                                       n_boot=args.n_boot, name=name)
    grid.update(params=params, n_features=patch_size * patch_size, fit_selection=fit_selection)
    path = sensitivity.save_result(grid, args.out, overwrite=args.overwrite)
    print(sensitivity.summary_table(grid).to_string(index=False, float_format="{:.4f}".format))
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
