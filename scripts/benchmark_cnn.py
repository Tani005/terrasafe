#!/usr/bin/env python
"""Size and single-thread cost of the CNN, measured the way scripts/benchmark_classical.py measures the others.

    python scripts/benchmark_cnn.py

Reports parameters, multiply-accumulates per patch, size at 4 bytes per stored
number, and the time to score one Navcam frame (64 patches of 128 x 128) on one
CPU thread, pixels in, probabilities out. None of these depends on the trained
weights, so the network is timed as initialized; the recall next to them comes
from the cross-validation result. Writes results/compute/cnn.json and the cnn
row of results/recall_vs_compute.csv.

Wall-clock time of PyTorch on whatever machine runs this: it ranks the models
by cost and does not predict flight hardware. Run on an idle machine.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # benchmark_classical, for the machine description

import labels  # noqa: E402
import metrics  # noqa: E402
import patch_index  # noqa: E402
import patch_store  # noqa: E402

CSV_COLUMNS = ["model", "recall_at_10", "latency_ms", "size_bytes"]


def time_frames(model, frames: np.ndarray, repeats: int) -> list[float]:
    """Milliseconds to score one frame, for each of ``repeats`` passes over ``frames`` ([n_frames, k, H, W])."""
    model.predict_proba(frames[0])  # the first call pays for set-up
    passes = []
    for _ in range(repeats):
        start = time.perf_counter()
        for frame in frames:
            model.predict_proba(frame)
        passes.append(1e3 * (time.perf_counter() - start) / len(frames))
    return passes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset")
    parser.add_argument("--data", default=None)
    parser.add_argument("--run", default="results/cnn/cnn__cv5.json", help="result whose recall goes next to the cost")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--patches-per-frame", type=int, default=None, metavar="N")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="results/compute")
    parser.add_argument("--csv", default="results/recall_vs_compute.csv")
    args = parser.parse_args(argv)

    import torch

    import cnn
    from benchmark_classical import machine

    torch.set_num_threads(1)
    index, _, manifest = patch_index.load_index(args.artifacts)
    patch_size = manifest["params"]["patch_size"]
    frame = args.patches_per_frame or (1024 // patch_size) ** 2
    val_rows = np.flatnonzero((index["split"] == "val").to_numpy())
    timed = np.sort(np.random.default_rng(0).choice(val_rows, size=min(len(val_rows), args.frames * frame), replace=False))
    patches = patch_store.load_patches(index.iloc[timed], args.data, patch_size=patch_size, n_jobs=1)
    n_frames = len(patches) // frame
    if n_frames == 0:
        parser.error(f"need at least {frame} validation patches to time one frame, found {len(patches)}")
    frames = patches[: n_frames * frame].reshape(n_frames, frame, patch_size, patch_size)

    result = json.loads(Path(args.run).read_text()) if Path(args.run).is_file() else None
    params = dict((result or {}).get("params") or {})
    model = cnn.CnnModel(device="cpu", **{k: v for k, v in params.items() if k in ("widths",)})
    n_classes = len(labels.TERRAIN)
    torch.manual_seed(0)
    model.classes_ = np.arange(n_classes)
    model.mean_, model.std_ = 0.5, 0.25
    model.net_ = cnn.PatchNet(n_classes, model.widths).eval()
    stored = sum(t.numel() for t in model.net_.state_dict().values() if t.dtype.is_floating_point)
    passes = time_frames(model, frames, args.repeats)
    recall = None
    if result is not None:
        recall = next((b["recall"] for b in result["eval"]["budgets"] if abs(b["alert_rate"] - 0.10) < 1e-9), None)
    measured = {
        "machine": {**machine(), "torch": torch.__version__}, "threads": 1, "patch_size": patch_size,
        "patches_per_frame": frame, "n_timed_patches": int(n_frames * frame), "repeats": args.repeats,
        "name": "cnn", "n_parameters": cnn.count_parameters(model.net_), "n_stored_numbers": int(stored),
        "size_bytes": int(4 * stored), "macs_per_patch": cnn.count_macs(model.net_, patch_size),
        "latency_ms_per_frame": min(passes), "latency_ms_per_frame_passes": passes, "recall_at_10": recall,
    }
    out = metrics.save_json(measured, Path(args.out) / "cnn.json")
    row = pd.DataFrame([{"model": "cnn", "recall_at_10": recall, "latency_ms": min(passes),
                         "size_bytes": measured["size_bytes"]}], columns=CSV_COLUMNS)
    path = Path(args.csv)
    if path.exists():
        kept = pd.read_csv(path, float_precision="round_trip")  # the other models' numbers stay digit for digit
        row = pd.concat([kept[kept["model"] != "cnn"], row], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(path, index=False)
    print(f"cnn: {measured['n_parameters']:,} parameters | {measured['macs_per_patch'] / 1e6:.1f} M multiply-accumulates "
          f"per patch | {measured['size_bytes'] / 1e6:.2f} MB | {min(passes):.1f} ms per frame on one thread -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
