#!/usr/bin/env python
"""Hazard-threshold sensitivity of the classical models: relabel at 10%, 20% and 30% big rock.

    python scripts/run_sensitivity.py                                  # both models through the blocked cross-validation
    python scripts/run_sensitivity.py --protocol split --tag split     # fit on train, score on validation
    python scripts/run_sensitivity.py --models rf --cap-per-image 20 --set n_estimators=100 --tag small

Each model is trained five times per labeling threshold and scored on all train
and val patches, or with --protocol split once per threshold and scored against
the validation labels (see src/sensitivity.py). The flags and the feature cache
are those of scripts/train_classical.py, and the rows a model is fitted on at
threshold t are the rows that script fits on with --hazard-threshold t and the
same flags. Prints how many patches change tier and one summary table per
model, and saves <out>/<model>[-<tag>]__sensitivity.json.

The report is built from the untagged cross-validated grids. A run with other
settings (another protocol, a cap, fewer rows, other model parameters) will
not replace an existing file: give it a --tag, or pass --overwrite.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import sys
from functools import cache, partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import labels  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402
import sensitivity  # noqa: E402


def parse_overrides(pairs) -> dict:
    """``key=value`` strings as a dict. Values are read as Python literals, otherwise kept as text."""
    overrides = {}
    for pair in pairs:
        key, separator, text = pair.partition("=")
        if not key or not separator:
            raise ValueError(f"--set expects KEY=VALUE, got {pair!r}")
        try:
            overrides[key] = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            overrides[key] = text
    return overrides


def model_params(factory, overrides: dict, jobs: int | None) -> dict:
    """The overrides this model's factory accepts, plus ``n_jobs`` from ``--jobs`` where it applies."""
    accepted = inspect.signature(factory).parameters
    params = {key: value for key, value in overrides.items() if key in accepted}
    if jobs is not None and "n_jobs" in accepted:
        params.setdefault("n_jobs", jobs)
    return params


def fit_rows(
    index, threshold: float, cap_per_image: int | None, max_fit_rows: int | None, seed: int = 0,
    splits=("train",),
) -> np.ndarray:
    """Row positions of the patches of ``splits`` a model may be fitted on at one labeling threshold.

    The per-image cap keeps every hazard patch, so it is applied to the labels
    at ``threshold``, as a re-extraction at that threshold would. ``max_fit_rows``
    then keeps a seeded random subset of what is left. This is the selection
    scripts/train_classical.py makes for its train split at that threshold.
    """
    import patch_store

    rows = np.flatnonzero(index["split"].isin(splits).to_numpy())
    if cap_per_image is not None:
        relabeled = index.assign(label=patch_index.relabel(index, threshold))
        rows = np.intersect1d(rows, patch_store.cap_per_image(relabeled, cap_per_image))
    if max_fit_rows is not None and len(rows) > max_fit_rows:
        rows = np.sort(np.random.default_rng(seed).choice(rows, size=max_fit_rows, replace=False))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset", help="saved patch dataset")
    parser.add_argument("--data", default=None,
                        help="dataset folder, read only to build the feature cache "
                             "(default: $TERRASAFE_DATA, then ./ai4mars_data)")
    parser.add_argument("--features-cache", default="artifacts/cache/features_handcrafted.npy",
                        help="where the feature matrix is cached")
    parser.add_argument("--models", nargs="+", default=None, help="names from classical.MODELS (default: all of them)")
    parser.add_argument("--level", choices=tuple(sensitivity.LEVELS), default="terrain",
                        help="what the models predict: the four terrain classes or the three tiers")
    parser.add_argument("--protocol", choices=("split", "cv"), default="cv",
                        help="cv (default): blocked 5-fold cross-validation, scored on every train and val patch; "
                             "split: fit on train, score on val")
    parser.add_argument("--out", default="results/sensitivity", help="folder for the result files")
    parser.add_argument("--tag", default=None, help="appended to the model name in file names, to keep variants apart")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing result file even if it was made with other settings")
    parser.add_argument("--cap-per-image", type=int, default=None, metavar="N",
                        help="fit on every hazard patch plus at most N other patches per image; "
                             "hazard means hazard at the threshold being trained")
    parser.add_argument("--max-fit-rows", type=int, default=None, metavar="N",
                        help="fit on a random subset of at most N rows (quick runs)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="model parameter, repeatable; goes to every chosen model that has it")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap replicates for the intervals of each cell")
    parser.add_argument("--jobs", type=int, default=None,
                        help="worker processes for feature extraction and for the forest "
                             "(default: up to 8, forest: all cores)")
    args = parser.parse_args(argv)
    if args.cap_per_image is not None and args.cap_per_image < 0:
        parser.error("--cap-per-image cannot be negative")
    if args.max_fit_rows is not None and args.max_fit_rows < 1:
        parser.error("--max-fit-rows must be at least 1")

    import classical
    import features
    import patch_store

    models = list(classical.MODELS) if args.models is None else args.models
    unknown = sorted(set(models) - set(classical.MODELS))
    if unknown:
        parser.error(f"--models {', '.join(unknown)}: choose from {', '.join(sorted(classical.MODELS))}")
    try:
        overrides = parse_overrides(args.overrides)
    except ValueError as error:
        parser.error(str(error))
    params = {name: model_params(classical.MODELS[name], overrides, args.jobs) for name in models}
    unused = sorted(set(overrides) - {key for chosen in params.values() for key in chosen})
    if unused:
        parser.error(f"--set {', '.join(unused)}: not a parameter of the chosen models")

    index, _, manifest = patch_index.load_index(args.artifacts)
    Path(args.features_cache).parent.mkdir(parents=True, exist_ok=True)
    X = patch_store.compute_features(
        index, features.extract_features, args.data, patch_size=manifest["params"]["patch_size"],
        n_jobs=args.jobs, cache_path=args.features_cache, feature_names=features.FEATURE_NAMES,
    )

    thresholds = labels.SENSITIVITY_THRESHOLDS
    print(f"{len(index):,} patches x {X.shape[1]} features | level {args.level}, hazard thresholds "
          f"{', '.join(format(t, 'g') for t in thresholds)}")
    print(f"\npatches per tier at each hazard threshold "
          f"(n_changed: tier differs from the label at {labels.DEFAULT_HAZARD_THRESHOLD:g})")
    print(sensitivity.label_shift_table(index, thresholds).to_string(index=False), flush=True)

    fit_positions = None  # fit on every train patch
    if args.cap_per_image is not None or args.max_fit_rows is not None:
        splits = ("train",) if args.protocol == "split" else ("train", "val")
        fit_positions = cache(lambda threshold: fit_rows(index, threshold, args.cap_per_image, args.max_fit_rows,
                                                         splits=splits))
    n_classes = len(sensitivity.LEVELS[args.level])
    defaults = inspect.signature(sensitivity.run_sensitivity).parameters
    fit_selection = {"cap_per_image": args.cap_per_image, "max_fit_rows": args.max_fit_rows}
    names = {name: name if args.tag is None else f"{name}-{args.tag}" for name in models}
    # Before any model is fitted: a run that would be refused at the end should not cost its fits first.
    for name in models:
        planned = dict(protocol="split" if args.protocol == "split" else f"cv{defaults['n_folds'].default}",
                       level=args.level, thresholds=list(thresholds), reference=defaults["reference"].default,
                       target_recall=defaults["target_recall"].default, params=params[name],
                       n_features=int(X.shape[1]), fit_selection=fit_selection)
        try:
            metrics.refuse_other_settings(sensitivity.result_path(args.out, names[name]), planned,
                                          sensitivity.RESULT_SETTINGS, overwrite=args.overwrite)
        except FileExistsError as error:
            parser.error(str(error))
    for name in models:
        factory = partial(classical.MODELS[name], **params[name])
        result = sensitivity.run_sensitivity(
            sensitivity.sklearn_fit_predict(factory, X, n_classes), index, thresholds=thresholds, level=args.level,
            protocol=args.protocol, fit_positions=fit_positions, n_boot=args.n_boot, name=names[name],
        )
        result.update(params=params[name], n_features=int(X.shape[1]), fit_selection=fit_selection)
        try:
            path = sensitivity.save_result(result, args.out, overwrite=args.overwrite)
        except FileExistsError as error:
            parser.error(str(error))
        n_fit = " / ".join(format(fit["n_fit"], ",") for fit in result["fits"])
        seconds = sum(fit["seconds"] for fit in result["fits"])
        n_fits = sum(fit["n_fits"] for fit in result["fits"])
        print(f"\n{result['name']} ({result['protocol']}): fitted on {n_fit} rows, {seconds:.1f}s for {n_fits} fits "
              f"-> {path}")
        print(sensitivity.summary_table(result).to_string(
            index=False, float_format="{:.4f}".format,
            formatters={"train_threshold": "{:g}".format, "eval_threshold": "{:g}".format},
        ), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
