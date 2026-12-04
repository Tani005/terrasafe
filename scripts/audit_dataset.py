#!/usr/bin/env python
"""Measure the properties of the dataset and the split that the report relies on.

    python scripts/audit_dataset.py --data ai4mars_data

Writes small tables to results/audit/ and prints a summary:

* split_boundaries.csv   every boundary between two time windows: seconds between the
                         images on either side, whether the rover stood in the same place,
                         and whether the boundary separates training from validation
* shared_positions.json  how much of validation was taken at a rover stop that also
                         supplied training images
* hazard_per_window.csv  images, patches and hazard patches in each time window
* test_set_options.csv   hazard patches available in each expert test-label variant,
                         for Curiosity and for MER
* label_rule.json        pixel class shares, tie counts and how many patches change tier
                         at hazard thresholds 0.10 / 0.20 / 0.30

Only label masks are read. No model is involved and no image is opened.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from labels import COUNT_COLUMNS, HAZARD, SENSITIVITY_THRESHOLDS, TERRAIN, TERRAIN_TO_TIER, TIERS, tier_counts, tier_labels  # noqa: E402
from patch_index import at_seen_position, find_ncam_root, index_label_files, load_index, window_folds  # noqa: E402

SOL_SECONDS = 88775.244  # one Mars solar day
VARIANTS = ("masked-gold-min1-100agree", "masked-gold-min2-100agree", "masked-gold-min3-100agree")


def boundary_table(images: pd.DataFrame) -> pd.DataFrame:
    """One row per pair of adjacent time windows in the train/validation timeline."""
    timeline = images[images["split"].isin(["train", "val"])].sort_values(["sclk", "label_file"])
    rows = []
    for window in range(int(timeline["window"].max())):
        before = timeline[timeline["window"] == window].iloc[-1]
        after = timeline[timeline["window"] == window + 1].iloc[0]
        rows.append({
            "window": window,
            "next_window": window + 1,
            "gap_seconds": int(after["sclk"] - before["sclk"]),
            "same_position": bool((before["site"], before["drive"]) == (after["site"], after["drive"])),
            "separates_train_and_val": bool(before["split"] != after["split"]),
        })
    return pd.DataFrame(rows)


def nearest_gap(sclk, reference_sclk) -> np.ndarray:
    """Seconds from each time in ``sclk`` to the nearest time in ``reference_sclk``."""
    reference = np.sort(np.asarray(reference_sclk))
    sclk = np.asarray(sclk)
    at = np.searchsorted(reference, sclk)
    left = np.abs(sclk - reference[np.clip(at - 1, 0, len(reference) - 1)])
    right = np.abs(reference[np.clip(at, 0, len(reference) - 1)] - sclk)
    return np.minimum(left, right)


def shared_position_summary(index: pd.DataFrame, images: pd.DataFrame, held_out: str = "val", seen=("train",)) -> dict:
    """How much of ``held_out`` sits at a rover position that also occurs in the ``seen`` splits."""
    seen_images = images[images["split"].isin(seen)]
    held_images = images[images["split"] == held_out]
    held_patches = index[index["split"] == held_out]
    image_flag = at_seen_position(held_images, seen_images)
    patch_flag = at_seen_position(held_patches, seen_images)
    gap = nearest_gap(held_images["sclk"], seen_images["sclk"])
    return {
        "held_out": held_out,
        "seen": list(seen),
        "images": int(len(held_images)),
        "images_at_seen_position": int(image_flag.sum()),
        "patches": int(len(held_patches)),
        "patches_at_seen_position": int(patch_flag.sum()),
        "hazard_patches": int((held_patches["label"] == HAZARD).sum()),
        "hazard_patches_at_seen_position": int((patch_flag & (held_patches["label"] == HAZARD).to_numpy()).sum()),
        "images_within_10_minutes": int((gap <= 600).sum()),
        "images_within_1_hour": int((gap <= 3600).sum()),
        "images_within_1_sol": int((gap <= SOL_SECONDS).sum()),
    }


def hazard_per_window(index: pd.DataFrame, images: pd.DataFrame, n_folds: int = 5) -> pd.DataFrame:
    """Images, patches and hazard patches per time window, with split and cross-validation fold."""
    timeline = images[images["split"].isin(["train", "val"])]
    patches = index[index["split"].isin(["train", "val"])]
    n_windows = int(timeline["window"].max()) + 1
    table = pd.DataFrame({
        "window": range(n_windows),
        "split": timeline.groupby("window")["split"].first().reindex(range(n_windows)).to_numpy(),
        "images": timeline.groupby("window").size().reindex(range(n_windows), fill_value=0).to_numpy(),
        "patches": patches.groupby("window").size().reindex(range(n_windows), fill_value=0).to_numpy(),
        "hazard_patches": patches[patches["label"] == HAZARD].groupby("window").size()
        .reindex(range(n_windows), fill_value=0).to_numpy(),
    })
    if n_windows % n_folds == 0:
        folds = window_folds(n_windows, n_folds)
        table.insert(2, "fold", [folds[w] for w in range(n_windows)])
    return table


def test_set_options(dataset_root, variants=VARIANTS, thresholds=SENSITIVITY_THRESHOLDS,
                     patch_size: int = 128, min_labeled_frac: float = 0.5, n_jobs: int | None = None) -> pd.DataFrame:
    """Hazard patches each expert test-label variant offers, for Curiosity and for MER."""
    dataset_root = Path(dataset_root)
    rows = []
    for source, folder in (("Curiosity", dataset_root / "msl" / "ncam" / "labels" / "test"),
                           ("MER", dataset_root / "mer" / "labels" / "test")):
        for variant in variants:
            label_dir = folder / variant
            if not label_dir.is_dir():
                continue
            files = sorted(f for f in os.listdir(label_dir) if f.endswith(".png"))
            grid = index_label_files(label_dir, files, patch_size=patch_size, stride=patch_size,
                                     min_labeled_frac=0.0, n_jobs=n_jobs)
            counts = grid[list(COUNT_COLUMNS)].to_numpy()
            kept = counts[counts.sum(axis=1) / patch_size**2 >= min_labeled_frac]
            row = {
                "source": source,
                "variant": variant.split("-")[2],
                "images": len(files),
                "labeled_pixel_share": float(counts.sum() / (len(grid) * patch_size**2)),
                "big_rock_pixels": int(counts[:, 3].sum()),
                "images_with_big_rock": int((grid.groupby("label_file")["n_big_rock"].sum() > 0).sum()),
                "kept_patches": int(len(kept)),
            }
            for t in thresholds:
                row[f"hazard_patches_at_{t:.2f}"] = int((tier_labels(kept, t) == HAZARD).sum()) if len(kept) else 0
            rows.append(row)
    return pd.DataFrame(rows)


def label_rule_summary(index: pd.DataFrame, thresholds=SENSITIVITY_THRESHOLDS) -> dict:
    """Edge cases of the patch-labelling rule on the train and validation patches."""
    rows = index[index["split"].isin(["train", "val"])]
    counts = rows[list(COUNT_COLUMNS)].to_numpy().astype(np.int64)
    ordered = np.sort(counts, axis=1)
    plurality_tier = TERRAIN_TO_TIER[counts.argmax(axis=1)]
    tier_pixels = np.zeros((len(counts), len(TIERS)), dtype=np.int64)
    for terrain, tier in enumerate(TERRAIN_TO_TIER):
        tier_pixels[:, tier] += counts[:, terrain]
    fraction = counts[:, 3] / counts.sum(axis=1)
    reference = tier_labels(counts, 0.20)
    edges = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    return {
        "patches": int(len(counts)),
        "plurality_ties": int((ordered[:, -1] == ordered[:, -2]).sum()),
        "non_hazard_patches_where_tier_majority_differs": int(
            ((plurality_tier != tier_pixels.argmax(axis=1)) & (reference != HAZARD)).sum()),
        "patches_without_big_rock": int((fraction == 0).sum()),
        "big_rock_fraction_histogram": {
            **{f"{lo:.2f}-{hi:.2f}": int(((fraction > 0) & (fraction >= lo) & (fraction < hi)).sum())
               for lo, hi in zip(edges[:-1], edges[1:])},
            ">=0.50": int((fraction >= 0.50).sum()),
        },
        "tier_counts_by_threshold": {
            f"{t:.2f}": {split: tier_counts(tier_labels(
                index.loc[index["split"] == split, list(COUNT_COLUMNS)].to_numpy(), t))
                for split in index["split"].cat.categories if (index["split"] == split).any()}
            for t in thresholds
        },
    }


def _mask_histogram(path) -> np.ndarray:
    with Image.open(path) as mask:
        return np.bincount(np.asarray(mask).ravel(), minlength=256)


def pixel_shares(label_dir, n_jobs: int | None = None) -> dict:
    """Share of all pixels in each terrain class (and unlabeled) over a folder of label masks."""
    paths = sorted(str(p) for p in Path(label_dir).glob("*.png"))
    n_jobs = n_jobs or min(8, os.cpu_count() or 1)
    if n_jobs > 1 and len(paths) > 64:
        with ProcessPoolExecutor(n_jobs) as pool:
            histograms = list(pool.map(_mask_histogram, paths, chunksize=128))
    else:
        histograms = [_mask_histogram(p) for p in paths]
    per_image = np.array(histograms)[:, : len(TERRAIN)]
    total = int(np.sum(histograms))
    counts = per_image.sum(axis=0)
    shares = {name: float(counts[k] / total) for k, name in enumerate(TERRAIN)}
    shares["unlabeled"] = float(1 - counts.sum() / total)
    shares["of_labeled"] = {name: float(counts[k] / counts.sum()) for k, name in enumerate(TERRAIN)}
    shares["images"] = len(paths)
    shares["fully_unlabeled_images"] = int((per_image.sum(axis=1) == 0).sum())
    return shares


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset")
    parser.add_argument("--data", default=None, help="dataset folder (default: $TERRASAFE_DATA, then ./ai4mars_data)")
    parser.add_argument("--out", default="results/audit")
    args = parser.parse_args(argv)

    index, images, manifest = load_index(args.artifacts)
    params = manifest["params"]
    ncam = find_ncam_root(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    boundaries = boundary_table(images)
    boundaries.to_csv(out / "split_boundaries.csv", index=False)
    crossing = boundaries[boundaries["separates_train_and_val"]]
    print(f"window boundaries: {len(boundaries)}; between train and val: {len(crossing)}; "
          f"of those, same rover position on both sides: {int(crossing['same_position'].sum())}; "
          f"longest gap {int(crossing['gap_seconds'].max())} s")

    shared = {"val_vs_train": shared_position_summary(index, images, "val", ("train",)),
              "test_vs_train_and_val": shared_position_summary(index, images, "test", ("train", "val"))}
    (out / "shared_positions.json").write_text(json.dumps(shared, indent=2) + "\n")
    v = shared["val_vs_train"]
    print(f"validation images at a rover position seen in training: {v['images_at_seen_position']} of {v['images']} "
          f"({v['patches_at_seen_position']:,} patches, {v['hazard_patches_at_seen_position']} hazard)")
    t = shared["test_vs_train_and_val"]
    print(f"test images at a rover position seen in train/val: {t['images_at_seen_position']} of {t['images']}")

    windows = hazard_per_window(index, images)
    windows.to_csv(out / "hazard_per_window.csv", index=False)
    print(f"hazard patches per window: min {windows['hazard_patches'].min()}, max {windows['hazard_patches'].max()}, "
          f"windows with none: {int((windows['hazard_patches'] == 0).sum())}")

    options = test_set_options(ncam.parents[1], patch_size=params["patch_size"],
                               min_labeled_frac=params["min_labeled_frac"])
    options.to_csv(out / "test_set_options.csv", index=False)
    print(options.to_string(index=False))

    rule = label_rule_summary(index)
    rule["train_pixel_shares"] = pixel_shares(ncam / "labels" / "train")
    (out / "label_rule.json").write_text(json.dumps(rule, indent=2) + "\n")
    print(f"plurality ties: {rule['plurality_ties']} of {rule['patches']:,}; "
          f"tier-majority disagreements: {rule['non_hazard_patches_where_tier_majority_differs']}")
    print(f"wrote {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
