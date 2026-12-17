#!/usr/bin/env python
"""Build the report figures from the saved patch dataset and whatever results exist.

    python scripts/make_figures.py --data ai4mars_data

Each figure is written to report/figures/ as a vector PDF and a 300 dpi PNG. A
figure whose inputs are not there yet is skipped with a one-line note, so the
script can be run at any stage of the project. What each figure needs:

    class_balance, split_timeline    the patch dataset (--artifacts)
    patch_gallery                    the patch dataset and the Navcam images (--data)
    test_set_options                 <results>/audit/test_set_options.csv, from scripts/audit_dataset.py
    hazard_pr_<protocol>, confusion_<model>_<protocol>
                                     model results under <results>, from scripts/train_classical.py
    fold_variability_<protocol>, window_recall_<protocol>
                                     cross-validation results (scripts/train_classical.py --protocol cv)
    threshold_sensitivity            sensitivity results under <results>, from scripts/run_sensitivity.py
    recall_vs_compute                <results>/recall_vs_compute.csv with the columns
                                     model, recall_at_10, latency_ms (per frame), size_bytes,
                                     written by scripts/benchmark_classical.py

Result files are recognized by their content, not by their folder, so a CNN
result saved in the same form as the classical ones is picked up as well. The
exceptions are the folders named ablations/ and hyperparameters/, which hold
variants of the same models and are left out of the figures.
"""
from __future__ import annotations

import argparse
import re
import sys
from functools import partial
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import figures  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402
from labels import DEFAULT_HAZARD_THRESHOLD  # noqa: E402


class Skip(Exception):
    """A figure cannot be built because an input is missing; the message says which."""


def skipped(reason: str):
    """A figure job that only reports why it is skipped."""

    def make():
        raise Skip(reason)

    return make


def file_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", str(text))


def report_order(result: dict) -> tuple:
    """Sort key: the validation split before cross-validation, the three models in their fixed order, then the rest."""
    models, name, protocol = list(figures.MODEL_COLORS), str(result["name"]), str(result.get("protocol", ""))
    return protocol != "split", protocol, models.index(name) if name in models else len(models), name


VARIANT_FOLDERS = {"ablations", "hyperparameters"}


def load_results(results_dir: Path) -> tuple[list[dict], list[dict]]:
    """Model runs and sensitivity runs among the JSON files under ``results_dir``, in ``report_order``.

    A file counts by what it holds, not by where it is. If two files hold the
    same model under the same protocol, the one later in path order is used and
    a note says so.
    """
    runs, sensitivity = {}, {}
    for path in sorted(results_dir.rglob("*.json")):
        if VARIANT_FOLDERS & set(path.relative_to(results_dir).parts):  # variants of one model; they have their own tables
            continue
        try:
            result = metrics.load_json(path)
        except ValueError:  # cut off while it was written, or not JSON after all
            print(f"note   {path} is not valid JSON and is left out")
            continue
        if not isinstance(result, dict):
            continue
        if {"name", "thresholds", "cells"} <= result.keys():
            found, key = sensitivity, (str(result["name"]), "sensitivity")
        elif {"name", "protocol", "eval"} <= result.keys():
            found, key = runs, (str(result["name"]), str(result["protocol"]))
        else:
            continue
        if key in found:
            print(f"note   {path} is used instead of {found[key][0]}: both hold {key[0]} ({key[1]})")
        found[key] = (path, result)
    # The sensitivity figure shows the models themselves. A tagged grid (a quick or capped run) stays out of it,
    # unless tagged grids are all there is.
    reference = {key: value for key, value in sensitivity.items() if key[0] in figures.MODEL_COLORS}
    return tuple(sorted((result for _, result in found.values()), key=report_order)
                 for found in (runs, reference or sensitivity))


def dataset_jobs(artifacts: Path, data_root) -> tuple[list, float]:
    """Figures drawn from the patch dataset, and the hazard threshold it was saved with."""
    names = ("class_balance", "split_timeline", "patch_gallery")
    if not (artifacts / patch_index.MANIFEST_FILE).exists():
        reason = f"no patch dataset in {artifacts} (run scripts/build_patch_dataset.py)"
        return [(name, skipped(reason)) for name in names], DEFAULT_HAZARD_THRESHOLD
    try:
        index, images, manifest = patch_index.load_index(artifacts)
    except Exception as error:  # a damaged dataset costs its three figures, not the model figures
        def failed(error=error):
            raise RuntimeError(f"cannot load the patch dataset in {artifacts}: {type(error).__name__}: {error}")

        return [(name, failed) for name in names], DEFAULT_HAZARD_THRESHOLD
    params = manifest["params"]

    def gallery():
        try:
            return figures.plot_patch_gallery(index[index["split"] == "train"], data_root,
                                              patch_size=params["patch_size"])
        except (ImportError, FileNotFoundError) as error:
            raise Skip(error) from None

    jobs = [
        ("class_balance", lambda: figures.plot_class_balance(manifest["counts"])),
        ("split_timeline", lambda: figures.plot_split_timeline(images, index)),
        ("patch_gallery", gallery),
    ]
    return jobs, params["hazard_threshold"]


def draw_test_set_options(path: Path, hazard_threshold: float):
    if not path.exists():
        raise Skip(f"no {path} (run scripts/audit_dataset.py)")
    options = pd.read_csv(path)
    column = f"hazard_patches_at_{hazard_threshold:.2f}"  # the audit counts hazard at several thresholds
    if "hazard_patches" not in options.columns and column in options.columns:
        options = options.rename(columns={column: "hazard_patches"})
    return figures.plot_test_set_options(options)


def draw_recall_vs_compute(path: Path):
    if not path.exists():
        raise Skip(f"no {path} (columns: model, recall_at_10, latency_ms, size_bytes)")
    return figures.plot_recall_vs_compute(pd.read_csv(path))


def draw_hazard_pr(group: dict[str, dict]):
    evals = {name: run["eval"] for name, run in group.items()}
    tuned = next(iter(evals.values()))["tuned"]  # the target the runs were tuned for; the figure's default without one
    return figures.plot_hazard_pr(evals, **({"target_recall": tuned[0]["target_recall"]} if tuned else {}))


def draw_confusion(run: dict, key: str):
    scored = run[key]
    return figures.plot_confusion(scored["argmax"]["confusion"], scored["classes"],
                                  title=figures.MODEL_LABELS.get(run["name"], run["name"]))


def model_jobs(runs: list[dict], results_dir: Path) -> list:
    """One precision-recall figure per protocol, confusion matrices per model, fold and window figures per cross-validation."""
    if not runs:
        reason = f"no model results under {results_dir} (run scripts/train_classical.py)"
        return [(name, skipped(reason)) for name in ("hazard_pr", "confusion", "fold_variability", "window_recall")]
    by_protocol: dict[str, dict[str, dict]] = {}
    for run in runs:
        by_protocol.setdefault(str(run["protocol"]), {})[str(run["name"])] = run
    jobs = []
    for protocol, group in by_protocol.items():
        tag = file_name(protocol)
        jobs.append((f"hazard_pr_{tag}", partial(draw_hazard_pr, group)))
        for name, run in group.items():
            jobs.append((f"confusion_{file_name(name)}_{tag}", partial(draw_confusion, run, "eval")))
            if "eval_terrain" in run:
                jobs.append((f"confusion_terrain_{file_name(name)}_{tag}", partial(draw_confusion, run, "eval_terrain")))
        # Per-fold and per-window figures need what classical.run_cv records. A result of the same protocol
        # that lacks it (written by hand, say) is left out of these two figures and named, not allowed to
        # take them away from the other models.
        complete = [run for run in group.values() if {"folds", "windows", "transferred"} <= run.keys()]
        if complete:
            for run in group.values():
                if not any(run is kept for kept in complete):
                    print(f"note   {run['name']} ({protocol}) has no per-fold results and is left out of "
                          f"fold_variability_{tag} and window_recall_{tag}")
            jobs.append((f"fold_variability_{tag}", partial(figures.plot_fold_variability, complete)))
            jobs.append((f"window_recall_{tag}", partial(figures.plot_window_recall, complete)))
    if not any(name.startswith("fold_variability") for name, _ in jobs):
        reason = f"no cross-validation results under {results_dir} (run scripts/train_classical.py --protocol cv)"
        jobs += [("fold_variability", skipped(reason)), ("window_recall", skipped(reason))]
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset", help="saved patch dataset")
    parser.add_argument("--results", default="results", help="folder that holds the result files")
    parser.add_argument("--data", default=None, help="dataset folder, read only for the patch gallery "
                                                     "(default: $TERRASAFE_DATA, then ./ai4mars_data)")
    parser.add_argument("--out", default="report/figures", help="where the figures are written")
    args = parser.parse_args(argv)
    results, out = Path(args.results), Path(args.out)

    jobs, hazard_threshold = dataset_jobs(Path(args.artifacts), args.data)
    jobs.append(("test_set_options", partial(draw_test_set_options, results / "audit" / "test_set_options.csv",
                                             hazard_threshold)))
    runs, sensitivity = load_results(results)
    jobs += model_jobs(runs, results)
    if sensitivity:
        jobs.append(("threshold_sensitivity", partial(figures.plot_threshold_sensitivity, sensitivity)))
    else:
        jobs.append(("threshold_sensitivity",
                     skipped(f"no sensitivity results under {results} (run scripts/run_sensitivity.py)")))
    jobs.append(("recall_vs_compute", partial(draw_recall_vs_compute, results / "recall_vs_compute.csv")))

    written = failed = 0
    for name, make in jobs:
        try:
            fig = make()
        except Skip as reason:
            print(f"skip   {name}: {reason}")
            continue
        except Exception as error:  # one unreadable input must not cost the other figures
            figures.plt.close("all")
            print(f"FAILED {name}: {type(error).__name__}: {error}")
            failed += 1
            continue
        pdf, png = figures.save_figure(fig, out / name)
        print(f"wrote  {pdf} and {png.name}")
        written += 1
    print(f"{written} figures written to {out}" + (f", {failed} failed" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
