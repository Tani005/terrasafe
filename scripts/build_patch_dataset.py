#!/usr/bin/env python
"""Build the saved patch dataset: patch index, image table and manifest.

    python scripts/build_patch_dataset.py --data ai4mars_data

Reads the label masks once (about 20 seconds on a laptop) and writes a few MB to
artifacts/patch_dataset/. Everything downstream loads that folder instead of
re-running extraction.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from labels import DEFAULT_HAZARD_THRESHOLD, TIERS  # noqa: E402
from patch_index import DEFAULT_TEST_VARIANT, build_index, save_index  # noqa: E402


def format_counts(counts: dict) -> str:
    header = f"{'split':10s}{'images':>9s}{'patches':>10s}" + "".join(f"{t:>10s}" for t in TIERS)
    lines = [header]
    for split, c in counts.items():
        lines.append(f"{split:10s}{c['images']:>9,d}{c['patches']:>10,d}" + "".join(f"{c[t]:>10,d}" for t in TIERS))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=None, help="dataset folder (default: $TERRASAFE_DATA, then ./ai4mars_data)")
    parser.add_argument("--out", default="artifacts/patch_dataset", help="where to write the patch dataset")
    parser.add_argument("--test-variant", default=DEFAULT_TEST_VARIANT, help="expert label merge to use for the test sets")
    parser.add_argument("--no-mer", action="store_true", help="leave out the Spirit/Opportunity expert test set")
    parser.add_argument("--hazard-threshold", type=float, default=DEFAULT_HAZARD_THRESHOLD)
    parser.add_argument("--patch-size", type=int, default=128, help="side of a patch in pixels")
    parser.add_argument("--stride", type=int, default=None, help="step between patches (default: the patch size)")
    parser.add_argument("--jobs", type=int, default=None, help="worker processes (default: up to 8)")
    args = parser.parse_args(argv)

    start = time.time()
    index, images, manifest = build_index(
        args.data,
        test_variant=args.test_variant,
        include_mer=not args.no_mer,
        hazard_threshold=args.hazard_threshold,
        patch_size=args.patch_size,
        stride=args.stride,
        n_jobs=args.jobs,
    )
    out = save_index(index, images, manifest, args.out)
    print(format_counts(manifest["counts"]))
    print(f"\n{len(index):,} patches from {len(images):,} label images in {time.time() - start:.1f}s")
    print(f"fingerprint {manifest['fingerprint']}  ->  {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
