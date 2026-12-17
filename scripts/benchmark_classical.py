#!/usr/bin/env python
"""Time the classical pipeline on one core: features per patch, prediction per frame.

    python scripts/benchmark_classical.py

A classical model cannot score a patch before its features exist, so its
latency is feature extraction plus prediction. Both are measured on a single
thread and one Navcam frame at a time (64 patches of 128 x 128), which is how a
rover would call the model. Each model is refitted on the training split with
the settings and the feature groups recorded in its result file, so the
timings belong to the configuration that was evaluated: a model that uses three
of the five feature groups is charged for those three.

    results/compute/classical.json    every measurement and the machine it ran on
    results/recall_vs_compute.csv     one row per model, for the recall-versus-compute figure

The CSV has the columns model, recall_at_10 (hazard recall with 10% of the
patches flagged, from the cross-validation), latency_ms (per frame, features
included) and size_bytes. The rows of the classical models are replaced by
those of this run, so they always describe one run; rows of other models (the
CNN adds its own row with the same four columns) are kept.

These are wall-clock times of scikit-image and scikit-learn code on whatever
machine runs the script. They rank the models by cost; they do not predict
flight hardware. Run on a machine that is doing nothing else: the fastest of
the passes is reported and every pass is recorded, so a disturbed run shows.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import classical  # noqa: E402
import labels  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402

DEFAULT_RUNS = ("results/classical/logreg__cv5.json", "results/ablations/logreg-no-gradient__cv5.json",
                "results/ablations/logreg-fast__cv5.json", "results/classical/rf__cv5.json",
                "results/ablations/rf-compact__cv5.json")
CSV_COLUMNS = ["model", "recall_at_10", "latency_ms", "size_bytes"]


def cpu_name() -> str | None:
    """The processor's marketing name, where the system tells us."""
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=True, timeout=10).stdout.strip() or None
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None


def machine() -> dict:
    """What the timings were taken on. Nothing here identifies the computer or its user."""
    import skimage
    import sklearn

    return {"cpu": cpu_name(), "architecture": platform.machine(), "system": platform.system(),
            "cores": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__,
            "scikit_learn": sklearn.__version__, "scikit_image": skimage.__version__}


def frames_of(rows: np.ndarray, frame: int) -> np.ndarray:
    """``rows`` cut into whole frames: ``[n_frames, frame, n_features]``; a remainder is dropped."""
    n_frames = len(rows) // frame
    if n_frames == 0:
        raise ValueError(f"need at least {frame} rows to time one frame, got {len(rows)}")
    return rows[: n_frames * frame].reshape(n_frames, frame, rows.shape[1])


def time_prediction(model, frames: np.ndarray, repeats: int = 3) -> list[float]:
    """Milliseconds to score one frame on one thread, for each of ``repeats`` passes over ``frames``."""
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1  # a forest predicts with one worker per core unless told otherwise
    passes = []
    with threadpool_limits(limits=1):
        model.predict_proba(frames[0])  # first call pays for imports and caches
        for _ in range(repeats):
            start = time.perf_counter()
            for frame in frames:
                model.predict_proba(frame)
            passes.append(1e3 * (time.perf_counter() - start) / len(frames))
    return passes


def model_factory(result: dict, jobs: int | None):
    """The model of a saved result, with the settings it was run with."""
    family = result["name"].split("-")[0]
    if family not in classical.MODELS:
        raise ValueError(f"{result['name']}: not a classical model ({', '.join(classical.MODELS)})")
    params = dict(result.get("params") or {})
    if family == "rf" and jobs is not None:
        params["n_jobs"] = jobs
    return partial(classical.MODELS[family], **params)


def feature_groups(result: dict, all_groups) -> list[str]:
    """The feature groups a result was computed with, in the order of the feature matrix; all of them by default."""
    chosen = (result.get("fit_selection") or {}).get("feature_groups")
    if not chosen:
        return list(all_groups)
    unknown = sorted(set(chosen) - set(all_groups))
    if unknown:
        raise ValueError(f"{result['name']}: unknown feature groups {unknown}")
    return [group for group in all_groups if group in chosen]


def recall_at(result: dict, share: float = 0.10) -> float | None:
    return next((b["recall"] for b in result["eval"]["budgets"] if abs(b["alert_rate"] - share) < 1e-9), None)


def is_classical(name: str) -> bool:
    """Whether a model name belongs to this script: a classical model or a tagged variant of one."""
    return str(name).split("-")[0] in classical.MODELS


def merge_rows(path: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` written to ``path`` in place of every classical model's row; rows of other models are kept.

    The classical rows in the file then all come from one run, the one
    results/compute/classical.json describes.
    """
    if path.exists():
        kept = pd.read_csv(path, float_precision="round_trip")  # rows of other models stay digit for digit
        rows = pd.concat([kept[~kept["model"].map(is_classical)], rows], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset", help="saved patch dataset")
    parser.add_argument("--data", default=None,
                        help="dataset folder, read for the pixels of the timed patches "
                             "(default: $TERRASAFE_DATA, then ./ai4mars_data)")
    parser.add_argument("--features-cache", default="artifacts/cache/features_handcrafted.npy",
                        help="where the feature matrix is cached")
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS), metavar="RESULT.json",
                        help="result files of the models to time (those that do not exist are skipped)")
    parser.add_argument("--frames", type=int, default=32, help="frames of validation patches to time")
    parser.add_argument("--patches-per-frame", type=int, default=None, metavar="N",
                        help="patches scored per call (default: a 1024 x 1024 Navcam frame cut at the patch size)")
    parser.add_argument("--repeats", type=int, default=3, help="passes over the timed frames; the fastest counts")
    parser.add_argument("--out", default="results/compute", help="folder for classical.json")
    parser.add_argument("--csv", default="results/recall_vs_compute.csv", help="table for the figure")
    parser.add_argument("--jobs", type=int, default=None, help="cores used to fit the forests (default: all)")
    args = parser.parse_args(argv)
    if args.frames < 1 or args.repeats < 1 or (args.patches_per_frame is not None and args.patches_per_frame < 1):
        parser.error("--frames, --repeats and --patches-per-frame must be at least 1")

    import features
    import patch_store

    runs = []
    for path in map(Path, args.runs):
        if not path.is_file():
            print(f"note: {path} does not exist and is left out")
            continue
        result = json.loads(path.read_text())
        selection = result.get("fit_selection") or {}
        subset = {key: selection[key] for key in ("cap_per_image", "max_fit_rows") if selection.get(key) is not None}
        if subset:  # refitting on the whole training split would time another model under this one's name
            print(f"note: {result['name']} was fitted on a subset of the rows ({subset}) and is left out")
            continue
        runs.append(result)
    if not runs:
        parser.error("none of the --runs files can be timed (run scripts/train_classical.py --protocol cv first)")

    index, _, manifest = patch_index.load_index(args.artifacts)
    patch_size = manifest["params"]["patch_size"]
    frame = args.patches_per_frame or (1024 // patch_size) ** 2  # patches in one 1024 x 1024 Navcam frame
    X = patch_store.compute_features(index, features.extract_features, data_root=args.data, patch_size=patch_size,
                                     n_jobs=args.jobs, cache_path=args.features_cache,
                                     feature_names=features.FEATURE_NAMES)
    is_train = (index["split"] == "train").to_numpy()
    # A seeded random draw of validation patches, so that the timed patches cover the whole mission.
    val_rows = np.flatnonzero((index["split"] == "val").to_numpy())
    timed = np.sort(np.random.default_rng(0).choice(val_rows, size=min(len(val_rows), args.frames * frame), replace=False))
    counts = index[list(labels.COUNT_COLUMNS)].to_numpy()

    print(f"timing features on {len(timed):,} validation patches, one thread", flush=True)
    patches = patch_store.load_patches(index.iloc[timed], args.data, patch_size=patch_size, n_jobs=1)
    with threadpool_limits(limits=1):
        feature_ms = features.time_feature_groups(patches, repeats=args.repeats)
    for group, ms in feature_ms.items():
        print(f"  {group:<10s} {ms:7.3f} ms per patch", flush=True)

    models, rows = [], []
    for result in runs:
        level, threshold = result["level"], result["hazard_threshold"]
        y = labels.terrain_labels(counts, threshold) if level == "terrain" else labels.tier_labels(counts, threshold)
        groups = feature_groups(result, features.FEATURE_GROUPS)
        uses_all = len(groups) == len(features.FEATURE_GROUPS)
        X_model = X if uses_all else X[:, features.group_columns(*groups)]
        # A subset is charged the sum of its groups, each timed on its own; the full set is timed in one go.
        features_ms = frame * (feature_ms["total"] if uses_all else sum(feature_ms[g] for g in groups))
        model = model_factory(result, args.jobs)()
        start = time.perf_counter()
        model.fit(X_model[is_train], y[is_train])
        fit_seconds = time.perf_counter() - start
        passes = time_prediction(model, frames_of(X_model[timed], frame), args.repeats)
        predict_ms = min(passes)
        footprint = classical.model_footprint(model)
        size = footprint.get("bytes_float32", footprint.get("bytes_estimate", footprint["pickle_bytes"]))
        latency = features_ms + predict_ms
        models.append({"name": result["name"], "level": level, "params": result.get("params") or {},
                       "feature_groups": groups, "n_features": int(X_model.shape[1]),
                       "n_fit": int(is_train.sum()), "fit_seconds": fit_seconds, "footprint": footprint,
                       "size_bytes": size, "feature_ms_per_frame": features_ms, "predict_ms_per_frame": predict_ms,
                       "predict_ms_per_frame_passes": passes, "latency_ms_per_frame": latency,
                       "recall_at_10": recall_at(result)})
        rows.append({"model": result["name"], "recall_at_10": recall_at(result), "latency_ms": latency,
                     "size_bytes": size})
        print(f"  {result['name']:<20s} {X_model.shape[1]:2d} features | features {features_ms:6.1f} + predict "
              f"{predict_ms:7.3f} = {latency:6.1f} ms per frame | {size:,} bytes | fit {fit_seconds:.0f} s", flush=True)

    out = Path(args.out) / "classical.json"
    metrics.save_json({"machine": machine(), "threads": 1, "patch_size": patch_size, "patches_per_frame": frame,
                       "n_timed_patches": int(len(patches)), "repeats": args.repeats,
                       "feature_ms_per_patch": feature_ms, "feature_ms_per_frame": frame * feature_ms["total"],
                       "models": models}, out)
    table = merge_rows(Path(args.csv), pd.DataFrame(rows, columns=CSV_COLUMNS))
    print(f"measurements -> {out}\n{len(table)} rows -> {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
