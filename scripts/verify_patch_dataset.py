#!/usr/bin/env python
"""Check the saved patch dataset against the numbers in the README.

    python scripts/verify_patch_dataset.py                      # saved dataset vs README counts
    python scripts/verify_patch_dataset.py --rebuild            # also rebuild from the label masks
    python scripts/verify_patch_dataset.py --against-reference  # also compare with patch_extraction, patch for patch

The last check runs the reference extraction over every label mask and takes a
few minutes. Exit status is 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from labels import TIERS, tier_names  # noqa: E402
from patch_extraction import extract_patches_from_list  # noqa: E402
from patch_index import build_index, find_ncam_root, load_index  # noqa: E402

# Patch counts recorded in the README for the default settings
# (128x128 non-overlapping, >=50% labeled, hazard at >=20% big rock, 40 windows, seed 42).
README_COUNTS = {
    "train": {"images": 12852, "safe": 162496, "caution": 299823, "hazard": 5778},
    "val": {"images": 3212, "safe": 55872, "caution": 66547, "hazard": 693},
    "test": {"images": 322, "safe": 3770, "caution": 3385, "hazard": 7},
    "test_mer": {"hazard": 37},
}
DEFAULT_PARAMS = {
    "patch_size": 128, "stride": 128, "min_labeled_frac": 0.5, "hazard_threshold": 0.2,
    "n_windows": 40, "val_fraction": 0.2, "seed": 42,
}


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{' - ' + detail if detail else ''}")
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts/patch_dataset")
    parser.add_argument("--data", default=None, help="dataset folder (needed for --rebuild and --against-reference)")
    parser.add_argument("--rebuild", action="store_true", help="rebuild from the label masks and compare fingerprints")
    parser.add_argument("--against-reference", action="store_true", help="compare with patch_extraction on every label mask")
    args = parser.parse_args(argv)

    index, images, manifest = load_index(args.artifacts)
    ok = True
    print(f"saved dataset: {len(index):,} patches, fingerprint {manifest['fingerprint']}")

    if manifest["params"] == DEFAULT_PARAMS and manifest["dataset"]["test_labels"].endswith("min3-100agree"):
        for split, expected in README_COUNTS.items():
            if split not in manifest["counts"]:
                continue
            got = {k: manifest["counts"][split][k] for k in expected}
            ok &= check(f"{split} matches README", got == expected, f"{got}")
    else:
        print("  non-default settings: skipping the README comparison")

    train = set(images.loc[images["split"] == "train", "image_id"])
    val = set(images.loc[images["split"] == "val", "image_id"])
    ok &= check("no image is in both train and val", not (train & val))
    ok &= check("patch ids are 0..N-1", index["patch_id"].tolist() == list(range(len(index))))

    if args.rebuild or args.against_reference:
        params = manifest["params"]
        variant = manifest["dataset"]["test_labels"].rsplit("/", 1)[-1]
        include_mer = manifest["dataset"].get("mer_test_labels") is not None
        rebuilt, _, rebuilt_manifest = build_index(args.data, test_variant=variant, include_mer=include_mer, **params)
        ok &= check("rebuild gives the same fingerprint", rebuilt_manifest["fingerprint"] == manifest["fingerprint"],
                    rebuilt_manifest["fingerprint"])
        ok &= check("rebuild gives the same tables, every column",
                    rebuilt_manifest["checksums"] == manifest.get("checksums"), str(rebuilt_manifest["checksums"]))

    if args.against_reference:
        params = manifest["params"]
        ncam = find_ncam_root(args.data)
        folders = {
            "train": ncam / "labels" / "train",
            "val": ncam / "labels" / "train",
            "test": ncam.parents[1] / manifest["dataset"]["test_labels"],
        }
        if manifest["dataset"].get("mer_test_labels"):
            folders["test_mer"] = ncam.parents[1] / manifest["dataset"]["mer_test_labels"]
        for split, folder in folders.items():
            files = images.loc[images["split"] == split, "label_file"].tolist()
            print(f"  running the reference extraction on {len(files):,} {split} masks ...", flush=True)
            reference = set(extract_patches_from_list(
                files, os.fspath(folder), params["patch_size"], params["stride"],
                params["min_labeled_frac"], params["hazard_threshold"],
            ))
            rows = index[index["split"] == split]
            mine = set(zip(rows["label_file"], rows["row"].astype(int), rows["col"].astype(int), tier_names(rows["label"])))
            ok &= check(f"{split} identical to patch_extraction", mine == reference,
                        f"{len(mine):,} patches, {len(mine ^ reference)} differ")

    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
