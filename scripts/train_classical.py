#!/usr/bin/env python
"""Train and score the classical baselines: logistic regression and a random forest.

    python scripts/train_classical.py                         # both models: fit on train, score on val
    python scripts/train_classical.py --protocol cv           # blocked cross-validation over time windows
    python scripts/train_classical.py --protocol forward      # fit on the earliest windows, score the latest
    python scripts/train_classical.py --models rf --cap-per-image 20 --set n_estimators=100 --tag cap20
    python scripts/train_classical.py --feature-groups histogram moments --tag intensity

The handcrafted features are computed from the images on the first run and
cached under artifacts/cache/; later runs load the cache and read no image.
Each model's result is saved as <out>/<model>[-<tag>]__<protocol>.json and
summarized in one printed line. Cross-validation also stores every model's
held-out predictions and, when two or more models are run, a paired comparison
of each pair as <out>/<a>_vs_<b>__compare.json.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import classical  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402
from labels import DEFAULT_HAZARD_THRESHOLD  # noqa: E402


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


def model_params(name: str, overrides: dict, jobs: int | None) -> dict:
    """The overrides this model's factory accepts, plus ``n_jobs`` from ``--jobs`` where it applies."""
    accepted = inspect.signature(classical.MODELS[name]).parameters
    params = {key: value for key, value in overrides.items() if key in accepted}
    if jobs is not None and "n_jobs" in accepted:
        params.setdefault("n_jobs", jobs)
    return params


def choose_fit_rows(index, splits, capped=None, max_rows: int | None = None, seed: int = 0):
    """Row positions the models may be fitted on, or None when nothing restricts them.

    ``capped`` holds the positions that survive the per-image cap. ``max_rows``
    then keeps a seeded random subset of the rows that are left in ``splits``.
    """
    if capped is None and max_rows is None:
        return None
    eligible = index["split"].isin(splits).to_numpy()
    if capped is not None:
        kept = np.zeros(len(index), dtype=bool)
        kept[capped] = True
        eligible &= kept
    positions = np.flatnonzero(eligible)
    if max_rows is not None and len(positions) > max_rows:
        positions = np.sort(np.random.default_rng(seed).choice(positions, size=max_rows, replace=False))
    return positions


def _number(value, spec: str = ".3f") -> str:
    return "n/a" if value is None or value != value else format(value, spec)


def format_result(result: dict) -> str:
    """One line per model. R and P are hazard recall and precision, "flag" the share of patches flagged.

    ``tuned`` is the threshold that reaches the target recall on the scored rows
    themselves; ``transferred`` is a threshold chosen on other data. ``R@10%`` is
    the recall when a tenth of all patches may be flagged, the number to compare
    models on.
    """
    scored = result["eval"]
    argmax, tuned = scored["argmax"], scored["tuned"][0]
    moved = result.get("transferred") or scored["transferred"]
    if moved is None:
        transferred = "n/a"
    else:
        transferred = (f"R {_number(moved['recall'])} P {_number(moved['precision'])} "
                       f"flag {_number(moved['alert_rate'])}")
    at_ten = next((b["recall"] for b in scored["budgets"] if abs(b["alert_rate"] - 0.10) < 1e-9), None)
    return (
        f"{result['name']:<12s} {result['protocol']:<8s}"
        f" AUPRC {_number(scored['hazard_curve']['auprc'])}"
        f" | R@10% {_number(at_ten)}"
        f" | argmax R {_number(argmax['hazard_recall'])} P {_number(argmax['hazard_precision'])}"
        f" | tuned R {_number(tuned['recall'])} P {_number(tuned['precision'])} flag {_number(tuned['alert_rate'])}"
        f" | transferred {transferred}"
        f" | fit {result['fit_seconds']:.1f}s"
    )


def format_comparison(a: str, b: str, comparison: dict) -> str:
    """One line for a paired comparison: differences are ``b`` minus ``a``, with their interval."""
    def entry(e, spec=".3f"):
        return f"{e['difference']:+{spec}} [{_number(e['ci'][0], '+' + spec)}, {_number(e['ci'][1], '+' + spec)}]"

    at_ten = next(x["recall"] for x in comparison["budgets"] if abs(x["alert_rate"] - 0.10) < 1e-9)
    return (f"{b} minus {a}: AUPRC {entry(comparison['auprc'])} | R@10% {entry(at_ten)}"
            f" | flagged share at the target recall {entry(comparison['tuned'][0]['alert_rate'])}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset", help="saved patch dataset")
    parser.add_argument("--data", default=None,
                        help="dataset folder, read only to build the feature cache "
                             "(default: $TERRASAFE_DATA, then ./ai4mars_data)")
    parser.add_argument("--features-cache", default="artifacts/cache/features_handcrafted.npy",
                        help="where the feature matrix is cached")
    parser.add_argument("--models", nargs="+", choices=sorted(classical.MODELS), default=list(classical.MODELS),
                        help="models to run (default: all)")
    parser.add_argument("--protocol", choices=("split", "cv", "forward"), default="split",
                        help="split: fit on train, score on val; "
                             "cv: blocked 5-fold cross-validation over train and val; "
                             "forward: fit on the earliest time windows, score the latest")
    parser.add_argument("--level", choices=tuple(classical.LEVELS), default="terrain",
                        help="what the models predict: the four terrain classes or the three tiers")
    parser.add_argument("--hazard-threshold", type=float, default=DEFAULT_HAZARD_THRESHOLD,
                        help="share of a patch's labeled pixels that must be big rock for it to be hazard")
    parser.add_argument("--out", default="results/classical", help="folder for the result files")
    parser.add_argument("--tag", default=None, help="appended to the model name in file names, to keep variants apart")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing result file even if it was made with other settings")
    parser.add_argument("--feature-groups", nargs="+", default=None, metavar="GROUP",
                        help="use only these feature groups (histogram, moments, gradient, lbp, glcm)")
    parser.add_argument("--predictions", default="results/predictions",
                        help="folder for the held-out predictions of a cross-validation run")
    parser.add_argument("--cap-per-image", type=int, default=None, metavar="N",
                        help="fit on every hazard patch plus at most N other patches per image")
    parser.add_argument("--max-fit-rows", type=int, default=None, metavar="N",
                        help="fit on a random subset of at most N rows (quick runs)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="model parameter, repeatable; goes to every chosen model that has it")
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap replicates for the intervals")
    parser.add_argument("--jobs", type=int, default=None,
                        help="parallel workers for feature extraction and the forest "
                             "(default: up to 8, and all cores for the forest)")
    args = parser.parse_args(argv)

    try:
        overrides = parse_overrides(args.overrides)
    except ValueError as error:
        parser.error(str(error))
    known = {key for name in args.models for key in inspect.signature(classical.MODELS[name]).parameters}
    if set(overrides) - known:
        parser.error(f"--set {', '.join(sorted(set(overrides) - known))}: not a parameter of the chosen models "
                     f"(known: {', '.join(sorted(known))})")
    if args.cap_per_image is not None and args.cap_per_image < 0:
        parser.error("--cap-per-image cannot be negative")
    if args.max_fit_rows is not None and args.max_fit_rows < 1:
        parser.error("--max-fit-rows must be at least 1")

    import features
    import patch_store

    index, _, manifest = patch_index.load_index(args.artifacts)
    X = patch_store.compute_features(
        index,
        features.extract_features,
        data_root=args.data,
        patch_size=manifest["params"]["patch_size"],
        n_jobs=args.jobs,
        cache_path=args.features_cache,
        feature_names=features.FEATURE_NAMES,
    )

    if args.feature_groups is not None:
        try:
            X = X[:, features.group_columns(*args.feature_groups)]
        except (KeyError, ValueError) as error:
            parser.error(f"--feature-groups: {error}")
        # Recorded in the order of the feature matrix, so that the same columns always read the same.
        args.feature_groups = [group for group in features.FEATURE_GROUPS if group in args.feature_groups]

    capped = None
    if args.cap_per_image is not None:
        # "Every hazard patch" means hazard at the threshold in use, not the one the index was saved with.
        relabeled = index.assign(label=patch_index.relabel(index, args.hazard_threshold))
        capped = patch_store.cap_per_image(relabeled, args.cap_per_image)
    fit_splits = ("train",) if args.protocol == "split" else classical.CV_SPLITS
    fit_positions = choose_fit_rows(index, fit_splits, capped, args.max_fit_rows)
    n_fit = "all rows" if fit_positions is None else f"{len(fit_positions):,} selected rows"
    print(f"{len(index):,} patches x {X.shape[1]} features | protocol {args.protocol}, level {args.level}, "
          f"hazard threshold {args.hazard_threshold:g} | fitting on {n_fit} of {' + '.join(fit_splits)}", flush=True)

    run = {"split": classical.run_split, "cv": classical.run_cv, "forward": classical.run_forward}[args.protocol]
    defaults = inspect.signature(run).parameters
    protocol = f"cv{defaults['n_folds'].default}" if args.protocol == "cv" else args.protocol
    fit_selection = {"cap_per_image": args.cap_per_image, "max_fit_rows": args.max_fit_rows,
                     "feature_groups": args.feature_groups}
    names = {model: model if args.tag is None else f"{model}-{args.tag}" for model in args.models}
    params = {model: model_params(model, overrides, args.jobs) for model in args.models}
    # Before any model is fitted: a run that would be refused at the end should not cost its fits first.
    for model in args.models:
        planned = dict(level=args.level, hazard_threshold=args.hazard_threshold, params=params[model],
                       target_recall=defaults["target_recall"].default, n_features=int(X.shape[1]),
                       fit_selection=fit_selection)
        try:
            metrics.refuse_other_settings(classical.result_path(args.out, names[model], protocol), planned,
                                          classical.RESULT_SETTINGS, overwrite=args.overwrite)
            if args.protocol == "cv":  # the stored predictions belong to the same run as the result file
                classical.refuse_other_predictions(Path(args.predictions) / f"{names[model]}__{protocol}.npz",
                                                   planned, overwrite=args.overwrite)
        except FileExistsError as error:
            parser.error(str(error))

    held_out = {}
    for model in args.models:
        name = names[model]
        settings = dict(name=name, level=args.level, hazard_threshold=args.hazard_threshold,
                        fit_positions=fit_positions, n_boot=args.n_boot, params=params[model])
        factory = partial(classical.MODELS[model], **params[model])
        if args.protocol == "cv":
            result, held_out[name] = run(factory, X, index, return_predictions=True, **settings)
        else:
            result = run(factory, X, index, **settings)
        result["fit_selection"] = fit_selection
        try:
            classical.save_result(result, args.out, overwrite=args.overwrite)
        except FileExistsError as error:
            parser.error(str(error))
        if name in held_out:  # only once the result is on disk, so the two files always belong together
            classical.save_predictions(held_out[name], Path(args.predictions) / f"{name}__{result['protocol']}.npz",
                                       result)
        print(format_result(result), flush=True)
    names = list(held_out)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            comparison = classical.compare_models(index, held_out[a], held_out[b],
                                                  hazard_threshold=args.hazard_threshold, n_boot=args.n_boot)
            comparison.update(a=a, b=b, protocol="compare", hazard_threshold=args.hazard_threshold)
            metrics.save_json(comparison, Path(args.out) / f"{a}_vs_{b}__compare.json")
            print(format_comparison(a, b, comparison), flush=True)
    print(f"results in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
