#!/usr/bin/env python
"""Measure the properties of the dataset and the split that the report relies on.

    python scripts/audit_dataset.py --data ai4mars_data

Writes small tables to results/audit/ and prints a summary:

* split_integrity.json     images shared between train and validation, and stereo pairs
* split_boundaries.csv     every boundary between two time windows: seconds between the
                           images on either side, whether they belong to one imaging
                           sequence, whether the rover stood in the same place, and whether
                           the boundary separates training from validation
* shared_positions.json    how much of validation and of the test set was taken at a rover
                           stop that also supplied training images
* cv_shared_positions.csv  the same for each fold of the blocked cross-validation
* hazard_per_window.csv    images, patches and hazard patches in each time window
* hazard_concentration.json  how few images and rover stops hold the hazard patches
* test_set_options.csv     hazard patches available in each expert test-label variant,
                           for Curiosity and for MER, and how many images hold them
* label_rule.json          pixel class shares, tie counts, what the hazard rule adds over a
                           plain majority vote, and tier counts at 10 / 20 / 30%
* duplicate_images.json    labeled images that are byte-identical in the archive (read from
                           the downloader's cached table of contents, if present)

Only label masks and file names are read. No model is involved and no image is opened.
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

from labels import (  # noqa: E402
    BIG_ROCK, COUNT_COLUMNS, DEFAULT_HAZARD_THRESHOLD, HAZARD, SENSITIVITY_THRESHOLDS, TERRAIN, TERRAIN_TO_TIER, TIERS,
    tier_counts, tier_labels,
)
from patch_index import (  # noqa: E402
    at_seen_position, find_ncam_root, index_label_files, load_index, parse_msl_name, window_folds,
)

SOL_SECONDS = 88775.244  # one Mars solar day
VARIANTS = ("masked-gold-min1-100agree", "masked-gold-min2-100agree", "masked-gold-min3-100agree")


def split_integrity(images: pd.DataFrame) -> dict:
    """Image-level checks of the split: shared images and left/right stereo pairs."""
    dev = images[images["split"].isin(["train", "val"])]
    by_split = {split: set(images.loc[images["split"] == split, "image_id"]) for split in ("train", "val", "test")}
    pairs = dev.groupby("sclk").filter(lambda g: len(g) > 1).groupby("sclk")
    return {
        "images_in_both_train_and_val": len(by_split["train"] & by_split["val"]),
        "test_images_also_in_train_or_val": len(by_split["test"] & (by_split["train"] | by_split["val"])),
        "stereo_pairs": int(pairs.ngroups),
        "stereo_pairs_split_between_train_and_val": int((pairs["split"].nunique() > 1).sum()),
        "stereo_pairs_split_between_windows": int((pairs["window"].nunique() > 1).sum()),
    }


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
            "same_sequence": parse_msl_name(before["label_file"])["seq"] == parse_msl_name(after["label_file"])["seq"],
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


def cv_shared_positions(index: pd.DataFrame, images: pd.DataFrame, n_folds: int = 5) -> pd.DataFrame:
    """Per cross-validation fold: evaluation data taken at a rover stop the model also trained on.

    Fold k is evaluated by a model fit on every fold except k and the calibration
    fold k+1. ``*_seen_by_fit`` counts evaluation images, patches and hazard
    patches at a stop that also occurs in the fit folds; ``*_seen_by_fit_or_calibration``
    adds the calibration fold.
    """
    dev_images = images[images["split"].isin(["train", "val"])]
    dev_patches = index[index["split"].isin(["train", "val"])]
    n_windows = int(dev_images["window"].max()) + 1
    fold_of = window_folds(n_windows, n_folds)
    image_fold = dev_images["window"].map(fold_of).to_numpy()
    patch_fold = dev_patches["window"].map(fold_of).to_numpy()
    is_hazard = (dev_patches["label"] == HAZARD).to_numpy()
    rows = []
    for k in range(n_folds):
        calibration = (k + 1) % n_folds
        eval_images, eval_patches = dev_images[image_fold == k], dev_patches[patch_fold == k]
        row = {"fold": k, "calibration_fold": calibration, "images": len(eval_images), "patches": len(eval_patches),
               "hazard_patches": int(is_hazard[patch_fold == k].sum())}
        for name, others in (("fit", ~np.isin(image_fold, [k, calibration])),
                             ("fit_or_calibration", image_fold != k)):
            seen = dev_images[others]
            patch_flag = at_seen_position(eval_patches, seen)
            row[f"images_seen_by_{name}"] = int(at_seen_position(eval_images, seen).sum())
            row[f"patches_seen_by_{name}"] = int(patch_flag.sum())
            row[f"hazard_patches_seen_by_{name}"] = int((patch_flag & is_hazard[patch_fold == k]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def hazard_concentration(index: pd.DataFrame, n_draws: int = 20000, seed: int = 0) -> dict:
    """How few images, rover stops and windows hold the hazard patches.

    Also places the validation split among random draws of the same number of
    windows: the share of draws that would have held as few hazard patches or fewer.
    """
    dev = index[index["split"].isin(["train", "val"])]
    out = {}
    for name, rows in (("train_and_val", dev), ("val", dev[dev["split"] == "val"])):
        hazard = rows[rows["label"] == HAZARD]
        per_stop = hazard.groupby(["site", "drive"]).size().sort_values(ascending=False)
        out[name] = {
            "hazard_patches": int(len(hazard)),
            "images_with_hazard": int(hazard["image_id"].nunique()),
            "stops_with_hazard": int(len(per_stop)),
            "stops": int(rows.groupby(["site", "drive"]).ngroups),
            "hazard_patches_in_top_10_stops": int(per_stop.head(10).sum()),
            "windows_with_hazard": int(hazard["window"].nunique()),
        }
    n_windows = int(dev["window"].max()) + 1
    per_window = dev[dev["label"] == HAZARD].groupby("window").size().reindex(range(n_windows), fill_value=0).to_numpy()
    n_val_windows = int(dev.loc[dev["split"] == "val", "window"].nunique())
    rng = np.random.default_rng(seed)
    draws = np.array([per_window[rng.choice(n_windows, n_val_windows, replace=False)].sum() for _ in range(n_draws)])
    val_hazard = out["val"]["hazard_patches"]
    out["random_validation_draws"] = {
        "draws": n_draws,
        "median_hazard_patches": float(np.median(draws)),
        "share_of_draws_with_at_most_the_actual_count": float((draws <= val_hazard).mean()),
    }
    return out


def duplicate_images(table_of_contents, images: pd.DataFrame) -> list[list[str]] | None:
    """Groups of labeled images whose files are byte-identical in the archive.

    Uses the size and CRC-32 that the downloader caches from the archive's table
    of contents, so no image is read. Returns None when that cache is absent.
    """
    table_of_contents = Path(table_of_contents)
    if not table_of_contents.is_file():
        return None
    labeled = set(images["image_id"])
    groups: dict[tuple, set[str]] = {}
    for member in json.loads(table_of_contents.read_text())["members"]:
        stem = member["name"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        if "/images/" in member["name"] and stem in labeled:
            groups.setdefault((member["crc"], member["size"]), set()).add(stem)
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def test_set_options(dataset_root, variants=VARIANTS, thresholds=SENSITIVITY_THRESHOLDS,
                     patch_size: int = 128, min_labeled_frac: float = 0.5,
                     reference: float = DEFAULT_HAZARD_THRESHOLD, n_jobs: int | None = None) -> pd.DataFrame:
    """Hazard patches each expert test-label variant offers, for Curiosity and for MER.

    ``images_with_hazard_patches`` (at the ``reference`` hazard rule) is the number
    that matters for independence: the hazard patches of one image stand or fall together.
    """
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
            keep = counts.sum(axis=1) / patch_size**2 >= min_labeled_frac
            kept = counts[keep]
            hazard_files = grid.loc[keep, "label_file"][tier_labels(kept, reference) == HAZARD] if len(kept) else []
            row = {
                "source": source,
                "variant": variant.split("-")[2],
                "images": len(files),
                "labeled_pixels": int(counts.sum()),
                "labeled_pixel_share": float(counts.sum() / (len(grid) * patch_size**2)),
                "big_rock_pixels": int(counts[:, BIG_ROCK].sum()),
                "images_with_big_rock": int((grid.groupby("label_file")["n_big_rock"].sum() > 0).sum()),
                "kept_patches": int(len(kept)),
                "images_with_hazard_patches": int(pd.Series(hazard_files).nunique()),
            }
            for t in thresholds:
                row[f"hazard_patches_at_{t:.2f}"] = int((tier_labels(kept, t) == HAZARD).sum()) if len(kept) else 0
            rows.append(row)
    return pd.DataFrame(rows)


def label_rule_summary(index: pd.DataFrame, thresholds=SENSITIVITY_THRESHOLDS,
                       reference: float = DEFAULT_HAZARD_THRESHOLD) -> dict:
    """What the patch-labelling rule does on the train and validation patches.

    Includes how many hazard patches the ``reference`` rule adds over a plain
    majority vote, and how many patches hold some big rock but stay below it.
    """
    rows = index[index["split"].isin(["train", "val"])]
    counts = rows[list(COUNT_COLUMNS)].to_numpy().astype(np.int64)
    ordered = np.sort(counts, axis=1)
    plurality_tier = TERRAIN_TO_TIER[counts.argmax(axis=1)]
    tier_pixels = np.zeros((len(counts), len(TIERS)), dtype=np.int64)
    for terrain, tier in enumerate(TERRAIN_TO_TIER):
        tier_pixels[:, tier] += counts[:, terrain]
    fraction = counts[:, BIG_ROCK] / counts.sum(axis=1)
    by_rule = tier_labels(counts, reference)
    by_vote = counts.argmax(axis=1) == BIG_ROCK
    edges = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
    return {
        "patches": int(len(counts)),
        "reference_hazard_rule": reference,
        "hazard_patches": int((by_rule == HAZARD).sum()),
        "hazard_patches_by_plain_majority_vote": int(by_vote.sum()),
        "hazard_patches_added_by_the_rule": int(((by_rule == HAZARD) & ~by_vote).sum()),
        "patches_with_big_rock_below_the_rule": int(((fraction > 0) & (fraction < reference)).sum()),
        "plurality_ties": int((ordered[:, -1] == ordered[:, -2]).sum()),
        "non_hazard_patches_where_tier_majority_differs": int(
            ((plurality_tier != tier_pixels.argmax(axis=1)) & (by_rule != HAZARD)).sum()),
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

    integrity = split_integrity(images)
    (out / "split_integrity.json").write_text(json.dumps(integrity, indent=2) + "\n")
    print(f"images in both train and val: {integrity['images_in_both_train_and_val']}; stereo pairs: "
          f"{integrity['stereo_pairs']}, split between train and val: {integrity['stereo_pairs_split_between_train_and_val']}")

    boundaries = boundary_table(images)
    boundaries.to_csv(out / "split_boundaries.csv", index=False)
    crossing = boundaries[boundaries["separates_train_and_val"]]
    print(f"window boundaries: {len(boundaries)}; between train and val: {len(crossing)} "
          f"(within one sequence: {int(crossing['same_sequence'].sum())}; same rover position: "
          f"{int(crossing['same_position'].sum())}; longest gap {int(crossing['gap_seconds'].max())} s)")

    shared = {"val_vs_train": shared_position_summary(index, images, "val", ("train",)),
              "test_vs_train": shared_position_summary(index, images, "test", ("train",)),
              "test_vs_train_and_val": shared_position_summary(index, images, "test", ("train", "val"))}
    (out / "shared_positions.json").write_text(json.dumps(shared, indent=2) + "\n")
    v = shared["val_vs_train"]
    print(f"validation images at a rover position seen in training: {v['images_at_seen_position']} of {v['images']} "
          f"({v['patches_at_seen_position']:,} patches, {v['hazard_patches_at_seen_position']} hazard)")
    t = shared["test_vs_train_and_val"]
    print(f"test images at a rover position seen in train/val: {t['images_at_seen_position']} of {t['images']} "
          f"(train only: {shared['test_vs_train']['images_at_seen_position']})")

    folds = cv_shared_positions(index, images)
    folds.to_csv(out / "cv_shared_positions.csv", index=False)
    print(f"cross-validation: hazard patches per fold {folds['hazard_patches'].tolist()}; evaluation images at a stop "
          f"seen by the fit folds: {int(folds['images_seen_by_fit'].sum())} "
          f"({int(folds['hazard_patches_seen_by_fit'].sum())} hazard patches)")

    windows = hazard_per_window(index, images)
    windows.to_csv(out / "hazard_per_window.csv", index=False)
    print(f"hazard patches per window: min {windows['hazard_patches'].min()}, max {windows['hazard_patches'].max()}, "
          f"windows with none: {int((windows['hazard_patches'] == 0).sum())}")

    concentration = hazard_concentration(index)
    (out / "hazard_concentration.json").write_text(json.dumps(concentration, indent=2) + "\n")
    c = concentration["train_and_val"]
    print(f"hazard patches sit in {c['images_with_hazard']:,} images at {c['stops_with_hazard']} of {c['stops']:,} rover stops; "
          f"a random validation draw holds as few as the actual one in "
          f"{100 * concentration['random_validation_draws']['share_of_draws_with_at_most_the_actual_count']:.0f}% of draws")

    options = test_set_options(ncam.parents[1], patch_size=params["patch_size"],
                               min_labeled_frac=params["min_labeled_frac"], reference=params["hazard_threshold"])
    options.to_csv(out / "test_set_options.csv", index=False)
    print(options.drop(columns=["labeled_pixels", "big_rock_pixels"]).to_string(index=False))

    rule = label_rule_summary(index, reference=params["hazard_threshold"])
    rule["train_pixel_shares"] = pixel_shares(ncam / "labels" / "train")
    (out / "label_rule.json").write_text(json.dumps(rule, indent=2) + "\n")
    print(f"hazard patches: {rule['hazard_patches']:,}, of which a plain majority vote gives "
          f"{rule['hazard_patches_by_plain_majority_vote']:,}; plurality ties: {rule['plurality_ties']}")

    duplicates = duplicate_images(ncam.parents[2] / ".ai4mars_toc.json", images)
    if duplicates is None:
        print("duplicate images: skipped (no cached table of contents from fetch_msl_ncam.py)")
    else:
        (out / "duplicate_images.json").write_text(json.dumps(duplicates, indent=2) + "\n")
        print(f"byte-identical labeled images in the archive: {duplicates}")
    print(f"wrote {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
