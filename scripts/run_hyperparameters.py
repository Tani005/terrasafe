#!/usr/bin/env python
"""Hyperparameter study: one setting of each model changed at a time, under the same cross-validation.

    python scripts/run_hyperparameters.py                    # every variant that is not on disk yet
    python scripts/run_hyperparameters.py --only logreg rf   # the classical models, about an hour on a laptop
    python scripts/run_hyperparameters.py --only cnn         # the CNN variants, 5 trainings each
    python scripts/run_hyperparameters.py --list             # print the grid and stop

Every variant changes one setting of the configuration the report uses and goes
through the blocked 5-fold cross-validation of scripts/train_classical.py or
scripts/train_cnn.py, so its numbers compare with the reference results in
results/classical/ and results/cnn/. Results go to results/hyperparameters/,
each with a paired comparison against the reference configuration, computed
from the stored held-out predictions. A variant whose files exist is skipped,
so an interrupted run can simply be started again.

The reference configurations were fixed before this study and stay the ones
the report's headline numbers and the test evaluation use. The expert test
sets are not read here.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# tag -> the one setting that differs from the reference configuration
GRID = {
    "logreg": {  # reference: C = 1
        "C0.001": {"C": 0.001},
        "C0.01": {"C": 0.01},
        "C0.1": {"C": 0.1},
        "C10": {"C": 10},
        "C100": {"C": 100},
    },
    "rf": {  # reference: 300 trees, at least 5 patches per leaf, no depth limit
        "trees100": {"n_estimators": 100},
        "leaf20": {"min_samples_leaf": 20},
        "leaf50": {"min_samples_leaf": 50},
        "leaf200": {"min_samples_leaf": 200},
        "depth12": {"max_depth": 12},
        "depth20": {"max_depth": 20},
    },
    "cnn": {  # reference: 32, 64, 128, 128 channels, peak learning rate 0.002
        "half": {"widths": [16, 32, 64, 64]},
        "lr5e-4": {"lr": 0.0005},
    },
}
PROTOCOL = "cv5"


def variant_command(model: str, tag: str, setting: dict, out: Path, jobs: int | None,
                    data: str | None = None) -> list[str]:
    """The training command of one variant."""
    if model == "cnn":
        command = [sys.executable, str(REPO / "scripts" / "train_cnn.py"), "--protocol", "cv"]
        for key, value in setting.items():
            values = value if isinstance(value, (list, tuple)) else [value]
            command += [f"--{key.replace('_', '-')}", *map(str, values)]
    else:
        command = [sys.executable, str(REPO / "scripts" / "train_classical.py"), "--protocol", "cv", "--models", model]
        for key, value in setting.items():
            command += ["--set", f"{key}={value}"]
        if jobs is not None:
            command += ["--jobs", str(jobs)]
    if data is not None:
        command += ["--data", data]
    return command + ["--tag", tag, "--out", str(out)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", choices=sorted(GRID), default=sorted(GRID), metavar="MODEL",
                        help="models to run (default: all)")
    parser.add_argument("--out", default="results/hyperparameters", help="folder for the result files")
    parser.add_argument("--data", default=None, help="dataset folder, read only to build a missing feature or pixel "
                                                     "cache (default: $TERRASAFE_DATA, then ./ai4mars_data)")
    parser.add_argument("--jobs", type=int, default=None, help="parallel workers for the forest (default: all cores)")
    parser.add_argument("--list", action="store_true", help="print the grid and stop")
    args = parser.parse_args(argv)

    out = Path(args.out)
    done = REPO / out            # the commands below run in the repository folder, wherever this was started
    for model in args.only:
        for tag, setting in GRID[model].items():
            name = f"{model}-{tag}"
            result = done / f"{name}__{PROTOCOL}.json"
            comparison = done / f"{model}_vs_{name}__compare.json"
            if args.list:
                print(f"{name:<16s} {setting}")
                continue
            if not result.exists():
                print(f"== {name}: {setting}", flush=True)
                subprocess.run(variant_command(model, tag, setting, out, args.jobs, args.data), cwd=REPO, check=True)
            if not comparison.exists():
                subprocess.run([sys.executable, str(REPO / "scripts" / "compare_models.py"), model, name,
                                "--out", str(out)], cwd=REPO, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
