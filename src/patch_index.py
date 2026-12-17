"""Patch index: the saved, reusable form of the TerraSafe patch dataset.

Running patch extraction over 16,000 label masks takes minutes, and the result
is the same every time. This module runs it once and saves the outcome as a
small table with one row per kept patch:

    which image, where in the image, how many pixels of each terrain class,
    the risk-tier label, and which split (train / val / test) it belongs to.

Because the table keeps the per-class pixel counts, labels at any hazard
threshold are a recomputation on the table (see ``labels.tier_labels``), not a
second pass over the label images. Patches are 128x128 tiles on a fixed grid,
so pixels can be cut from the source image on demand from ``row`` and ``col``.

The kept patches, their labels and the train/val split are identical to what
``patch_extraction`` and ``sol_split`` produce; ``scripts/verify_patch_dataset.py``
checks that against the counts in the README.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import random
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from labels import COUNT_COLUMNS, DEFAULT_HAZARD_THRESHOLD, NULL, TERRAIN, TIERS, tier_labels
from sol_split import sol_aware_split

SCHEMA_VERSION = 1
# "test" is the Curiosity expert test set; "test_mer" is the Spirit/Opportunity
# expert test set, kept as a separate split so it can be pooled in or left out.
SPLITS = ("train", "val", "test", "test_mer")
DEFAULT_TEST_VARIANT = "masked-gold-min3-100agree"
INDEX_FILE = "patch_index.parquet"
IMAGES_FILE = "images.csv"
MANIFEST_FILE = "manifest.json"

# N <eye L/R> <computer A/B> _ <9-digit spacecraft clock> EDR _ <sample type>
# <3-digit site> <4-digit drive> <9-char sequence id> <venue> <version>
_MSL_NAME = re.compile(
    r"^N(?P<eye>[LR])(?P<computer>[AB])_(?P<sclk>\d{9})EDR_(?P<sample>[A-Z])"
    r"(?P<site>\d{3})(?P<drive>\d{4})(?P<seq>.{9})(?P<venue>[A-Z])(?P<version>\d)"
)


def parse_msl_name(name: str) -> dict:
    """Fields encoded in a Curiosity Navcam file name.

    ``sclk`` is the spacecraft clock in seconds; ``site`` and ``drive`` index the
    rover's position (same site and drive means the rover has not moved).
    """
    m = _MSL_NAME.match(os.path.basename(name))
    if m is None:
        raise ValueError(f"not a Curiosity Navcam EDR file name: {name!r}")
    d = m.groupdict()
    return {
        "eye": d["eye"],
        "computer": d["computer"],
        "sclk": int(d["sclk"]),
        "site": int(d["site"]),
        "drive": int(d["drive"]),
        "seq": d["seq"],
    }


# <rover 1/2> n <9-digit spacecraft clock> eff <site> <drive> p<sequence> <eye l/r> ...
_MER_NAME = re.compile(r"^(?P<rover>[12])n(?P<sclk>\d{9})eff.{4}p\d{4}(?P<eye>[lr])", re.IGNORECASE)


def parse_mer_name(name: str) -> dict:
    """Fields encoded in a Spirit/Opportunity Navcam file name (rover 1 is Opportunity)."""
    m = _MER_NAME.match(os.path.basename(name))
    if m is None:
        raise ValueError(f"not a MER Navcam EFF file name: {name!r}")
    return {"rover": int(m["rover"]), "sclk": int(m["sclk"]), "eye": m["eye"].upper()}


def image_id_from_label(label_file: str) -> str:
    """Stem of the source image for a label file.

    Curiosity labels are named after the image, with ``_merged`` appended in the
    test set. MER test labels append ``_<id>_T0_merged`` to the image stem.
    """
    stem = os.path.basename(label_file)
    stem = stem[:-4] if stem.lower().endswith(".png") else stem
    if _MER_NAME.match(stem):
        return stem.split("_")[0]
    return stem[: -len("_merged")] if stem.endswith("_merged") else stem


def find_ncam_root(data_root=None) -> Path:
    """Locate the ``msl/ncam`` folder under a dataset root.

    Accepts the folder that holds ``msl/``, its parent (for example
    ``ai4mars_data/``), or ``msl/ncam`` itself. Defaults to ``$TERRASAFE_DATA``
    and then ``./ai4mars_data``.
    """
    root = Path(data_root or os.environ.get("TERRASAFE_DATA") or "ai4mars_data").expanduser()
    candidates = [root, root / "msl" / "ncam", root / "ncam"]
    if root.is_dir():
        candidates += sorted(p / "msl" / "ncam" for p in root.iterdir() if p.is_dir())
    for c in candidates:
        # Curiosity Navcam masks are named N<eye><computer>_...; mer/ also has a labels/train folder.
        if next(c.glob("labels/train/N[LR][AB]_*.png"), None) is not None:
            return c
    raise FileNotFoundError(
        f"no msl/ncam/labels/train folder under {root}. Fetch the data with "
        "scripts/fetch_msl_ncam.py or pass the dataset folder explicitly."
    )


def patch_counts(label: np.ndarray, patch_size: int = 128, stride: int = 128):
    """Labeled-pixel counts for every patch position of one label mask.

    Returns ``rows, cols, counts`` in row-major order, where ``counts`` is
    ``[n_positions, 4]`` (soil, bedrock, sand, big rock). Unlabeled pixels are
    whatever is left: ``patch_size**2 - counts.sum(1)``. No patch is dropped here.
    """
    a = np.asarray(label)
    if a.ndim != 2:
        raise ValueError(f"label mask must be 2-D, got shape {a.shape}")
    if not ((a < len(TERRAIN)) | (a == NULL)).all():
        bad = np.unique(a[(a >= len(TERRAIN)) & (a != NULL)])
        raise ValueError(f"unexpected label values {bad.tolist()}; expected 0-3 or {NULL}")
    h, w = a.shape
    rows = np.arange(0, h - patch_size + 1, stride)
    cols = np.arange(0, w - patch_size + 1, stride)
    counts = np.zeros((len(rows), len(cols), len(TERRAIN)), dtype=np.int32)
    if len(rows) and len(cols):
        if stride == patch_size:
            # Non-overlapping tiles: view the mask as a grid of blocks.
            blocks = a[: len(rows) * patch_size, : len(cols) * patch_size].reshape(
                len(rows), patch_size, len(cols), patch_size
            )
            for k in range(len(TERRAIN)):
                counts[..., k] = (blocks == k).sum(axis=(1, 3))
        else:
            # Any stride: window sums from a summed-area table per class.
            r0, c0 = rows[:, None], cols[None, :]
            for k in range(len(TERRAIN)):
                sat = np.zeros((h + 1, w + 1), dtype=np.int64)
                sat[1:, 1:] = (a == k).cumsum(axis=0, dtype=np.int64).cumsum(axis=1)
                counts[..., k] = (
                    sat[r0 + patch_size, c0 + patch_size]
                    - sat[r0, c0 + patch_size]
                    - sat[r0 + patch_size, c0]
                    + sat[r0, c0]
                )
    grid_r, grid_c = np.meshgrid(rows, cols, indexing="ij")
    return grid_r.ravel(), grid_c.ravel(), counts.reshape(-1, len(TERRAIN))


def _index_one(args):
    path, patch_size, stride, min_labeled_frac = args
    with Image.open(path) as im:
        mask = np.array(im)
    rows, cols, counts = patch_counts(mask, patch_size, stride)
    # Same test as the reference: drop when labeled / area < min_labeled_frac.
    keep = counts.sum(axis=1) / (patch_size * patch_size) >= min_labeled_frac
    return rows[keep].astype(np.int32), cols[keep].astype(np.int32), counts[keep]


def index_label_files(
    label_dir,
    files,
    *,
    patch_size: int = 128,
    stride: int = 128,
    min_labeled_frac: float = 0.5,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Kept patches of the given label files, in the order of ``files``.

    Columns: ``label_file, row, col`` plus the four ``COUNT_COLUMNS``. A patch is
    kept when at least ``min_labeled_frac`` of its pixels are labeled.
    """
    files = list(files)
    jobs = [(os.path.join(label_dir, f), patch_size, stride, min_labeled_frac) for f in files]
    n_jobs = n_jobs or min(8, os.cpu_count() or 1)
    if n_jobs > 1 and len(jobs) > 64:
        with ProcessPoolExecutor(n_jobs) as pool:
            out = list(pool.map(_index_one, jobs, chunksize=64))
    else:
        out = [_index_one(j) for j in jobs]
    n_per_file = [len(rows) for rows, _, _ in out]
    counts = (
        np.concatenate([c for _, _, c in out])
        if out
        else np.zeros((0, len(TERRAIN)), dtype=np.int32)
    )
    frame = pd.DataFrame(
        {
            "label_file": np.repeat(np.asarray(files, dtype=object), n_per_file),
            "row": np.concatenate([r for r, _, _ in out]) if out else np.zeros(0, np.int32),
            "col": np.concatenate([c for _, c, _ in out]) if out else np.zeros(0, np.int32),
        }
    )
    for k, name in enumerate(COUNT_COLUMNS):
        frame[name] = counts[:, k]
    return frame


def assign_windows(label_files, n_windows: int = 40) -> dict[str, int]:
    """Time window (0..n_windows-1) of each training image, as in ``sol_split``.

    Images are ordered by spacecraft clock and cut into ``n_windows`` runs of
    near-equal size, the first ``remainder`` runs getting one extra image. Ties in
    the clock (left/right stereo pairs) are broken by file name so the result does
    not depend on directory listing order.
    """
    ordered = sorted(label_files, key=lambda f: (parse_msl_name(f)["sclk"], f))
    base, remainder = divmod(len(ordered), n_windows)
    windows, start = {}, 0
    for w in range(n_windows):
        size = base + (1 if w < remainder else 0)
        for f in ordered[start : start + size]:
            windows[f] = w
        start += size
    return windows


def validation_windows(n_windows: int = 40, val_fraction: float = 0.2, seed: int = 42) -> list[int]:
    """Window ids that ``sol_split.sol_aware_split`` sends to validation."""
    return shuffled_windows(n_windows, seed)[: int(n_windows * val_fraction)]


def shuffled_windows(n_windows: int = 40, seed: int = 42) -> list[int]:
    """The seeded window order ``sol_split`` draws validation windows from."""
    order = list(range(n_windows))
    random.Random(seed).shuffle(order)
    return order


def window_folds(n_windows: int = 40, n_folds: int = 5, seed: int = 42) -> dict[int, int]:
    """Fold id per window for blocked cross-validation.

    The seeded window order is cut into ``n_folds`` equal runs. With the default
    arguments fold 0 holds exactly the validation windows of ``sol_split``, so
    the single train/val split is fold 0 of this scheme.
    """
    if n_windows % n_folds:
        raise ValueError("n_folds must divide n_windows")
    order = shuffled_windows(n_windows, seed)
    per_fold = n_windows // n_folds
    return {w: i // per_fold for i, w in enumerate(order)}


def fold_ids(index: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Cross-validation fold of every index row; -1 for rows outside train and val.

    Whole time windows go to one fold (``window_folds``). With the default split
    settings fold 0 is exactly the validation split.
    """
    in_cv = index["split"].isin(["train", "val"]).to_numpy()
    window = index["window"].to_numpy(dtype=np.int64)
    present = np.unique(window[in_cv])
    if not len(present):
        raise ValueError("the index has no train or val rows to cross-validate on")
    if not np.array_equal(present, np.arange(len(present))):
        raise ValueError(f"expected time windows 0..{len(present) - 1} in the train/val rows, got {present.tolist()}")
    fold_of_window = window_folds(len(present), n_folds)
    lookup = np.array([fold_of_window[w] for w in range(len(present))], dtype=np.int64)
    fold = np.full(len(index), -1, dtype=np.int64)
    fold[in_cv] = lookup[window[in_cv]]
    return fold


def bootstrap_groups(rows: pd.DataFrame) -> np.ndarray:
    """Cluster id of each row for a bootstrap: its time window, or its image where it has none.

    The split and the folds were formed by drawing whole time windows, so the
    window is the unit that was sampled. Resampling anything smaller (rover
    stops, images, patches) gives intervals that are several times too narrow.
    Test rows have no window and fall back to the image (negative ids).
    """
    window = rows["window"].to_numpy(dtype=np.int64)
    codes = pd.factorize(rows["image_id"])[0]
    return np.where(window >= 0, window, -1 - codes)


def at_seen_position(rows: pd.DataFrame, seen_rows: pd.DataFrame) -> np.ndarray:
    """True for ``rows`` taken at a rover position that also occurs in ``seen_rows``.

    Position is the (site, drive) pair from the file name. Images from one rover
    stop overlap heavily, so a validation or test image whose stop also supplied
    training images is not an independent sample. Works on the patch index or the
    image table; rows without a position (MER) are never flagged.
    """
    seen = set(zip(seen_rows["site"].to_numpy(), seen_rows["drive"].to_numpy()))
    seen.discard((-1, -1))
    return np.fromiter(
        ((s, d) in seen for s, d in zip(rows["site"].to_numpy(), rows["drive"].to_numpy())),
        dtype=bool,
        count=len(rows),
    )


def build_index(
    data_root=None,
    *,
    test_variant: str = DEFAULT_TEST_VARIANT,
    include_mer: bool = True,
    patch_size: int = 128,
    stride: int | None = None,
    min_labeled_frac: float = 0.5,
    hazard_threshold: float = DEFAULT_HAZARD_THRESHOLD,
    n_windows: int = 40,
    val_fraction: float = 0.2,
    seed: int = 42,
    n_jobs: int | None = None,
):
    """Build the patch index for Curiosity Navcam.

    Returns ``(index, images, manifest)``:

    * ``index``: one row per kept patch, ordered by split, image, row, col.
    * ``images``: one row per label image, including images with no kept patch.
    * ``manifest``: parameters, per-split counts and a content fingerprint.

    The train/val assignment comes from ``sol_split.sol_aware_split``. With
    ``include_mer`` the Spirit/Opportunity expert test set (same merge variant)
    is added as split ``test_mer``. ``stride`` defaults to ``patch_size``
    (non-overlapping patches).
    """
    stride = patch_size if stride is None else stride
    ncam = find_ncam_root(data_root)
    train_dir = ncam / "labels" / "train"
    test_dir = ncam / "labels" / "test" / test_variant
    mer_dir = ncam.parents[1] / "mer" / "labels" / "test" / test_variant
    for folder in (test_dir, *([mer_dir] if include_mer else [])):
        if not folder.is_dir():
            raise FileNotFoundError(f"test label folder not found: {folder}")

    with contextlib.redirect_stdout(io.StringIO()):
        train_files, val_files = sol_aware_split(str(train_dir), n_windows, val_fraction, seed)
    test_files = sorted(f for f in os.listdir(test_dir) if f.endswith(".png"))

    windows = assign_windows(train_files + val_files, n_windows)
    val_windows = set(validation_windows(n_windows, val_fraction, seed))
    if {f for f, w in windows.items() if w in val_windows} != set(val_files):
        by_clock: dict[int, set[int]] = {}
        for f, w in windows.items():
            by_clock.setdefault(parse_msl_name(f)["sclk"], set()).add(w)
        if any(len(ws) > 1 for ws in by_clock.values()):
            raise RuntimeError(
                f"with n_windows={n_windows} a window boundary falls between two images that share a "
                "spacecraft clock value (a left/right stereo pair). sol_split orders such images by "
                "directory listing, so its split is not reproducible for this setting; choose another n_windows"
            )
        raise RuntimeError("window assignment disagrees with sol_split.sol_aware_split; the two modules have drifted apart")

    sources = [("train", train_files, train_dir), ("val", val_files, train_dir), ("test", test_files, test_dir)]
    if include_mer:
        sources.append(("test_mer", [f for f in os.listdir(mer_dir) if f.endswith(".png")], mer_dir))

    split_of = {**dict.fromkeys(train_files, "train"), **dict.fromkeys(val_files, "val")}
    by_clock: dict[int, set[str]] = {}
    for f, split in split_of.items():
        by_clock.setdefault(parse_msl_name(f)["sclk"], set()).add(split)
    n_split_pairs = sum(len(splits) > 1 for splits in by_clock.values())
    if n_split_pairs:
        warnings.warn(f"{n_split_pairs} left/right stereo pair(s) are split between train and validation "
                      f"with n_windows={n_windows}", stacklevel=2)

    parts, image_rows = [], []
    for split, files, label_dir in sources:
        files = sorted(files)
        part = index_label_files(
            label_dir,
            files,
            patch_size=patch_size,
            stride=stride,
            min_labeled_frac=min_labeled_frac,
            n_jobs=n_jobs,
        )
        part.insert(0, "split", split)
        parts.append(part)
        for f in files:
            if split == "test_mer":
                fields = {**parse_mer_name(f), "site": -1, "drive": -1}
            else:
                fields = parse_msl_name(f)
            image_rows.append(
                {
                    "label_file": f,
                    "image_id": image_id_from_label(f),
                    "split": split,
                    "mission": "mer" if split == "test_mer" else "msl",
                    "window": windows.get(f, -1),
                    "sclk": fields["sclk"],
                    "eye": fields["eye"],
                    "site": fields["site"],
                    "drive": fields["drive"],
                }
            )

    images = pd.DataFrame(image_rows)
    index = pd.concat(parts, ignore_index=True)
    index["label"] = tier_labels(index[list(COUNT_COLUMNS)].to_numpy(), hazard_threshold)
    index = index.merge(images, on=["split", "label_file"], how="left", validate="m:1")
    index["split"] = pd.Categorical(index["split"], categories=SPLITS, ordered=True)
    index = index.sort_values(["split", "image_id", "row", "col"], kind="stable").reset_index(drop=True)
    index.insert(0, "patch_id", np.arange(len(index), dtype=np.int32))
    index = index.astype({"window": np.int16, "sclk": np.int64, "site": np.int16, "drive": np.int16})
    index = index[
        ["patch_id", "split", "mission", "image_id", "label_file", "row", "col", *COUNT_COLUMNS,
         "label", "window", "sclk", "eye", "site", "drive"]
    ]

    per_image = (
        index.groupby(["split", "label_file"], observed=True).size().rename("n_patches").reset_index()
    )
    per_image["split"] = per_image["split"].astype(str)
    images = images.merge(per_image, on=["split", "label_file"], how="left", validate="1:1")
    images["n_patches"] = images["n_patches"].fillna(0).astype(np.int32)
    split_order = images["split"].map({name: i for i, name in enumerate(SPLITS)})
    images = (
        images.assign(_order=split_order)
        .sort_values(["_order", "image_id"], kind="stable")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset": {
            "name": "AI4Mars",
            "version": "0.6",
            "doi": "10.5281/zenodo.15995036",
            "subset": "msl/ncam",
            "train_labels": "msl/ncam/labels/train",
            "test_labels": f"msl/ncam/labels/test/{test_variant}",
            "mer_test_labels": f"mer/labels/test/{test_variant}" if include_mer else None,
        },
        "params": {
            "patch_size": patch_size,
            "stride": stride,
            "min_labeled_frac": min_labeled_frac,
            "hazard_threshold": hazard_threshold,
            "n_windows": n_windows,
            "val_fraction": val_fraction,
            "seed": seed,
        },
        "counts": split_counts(index, images),
        "fingerprint": fingerprint(index),
        "checksums": {"index": table_checksum(index), "images": table_checksum(images)},
    }
    return index, images, manifest


def split_counts(index: pd.DataFrame, images: pd.DataFrame | None = None) -> dict:
    """Images, patches and per-tier patch counts for each split."""
    out = {}
    for split in SPLITS:
        rows = index[index["split"] == split]
        if images is not None and not (images["split"] == split).any():
            continue
        binned = np.bincount(rows["label"].to_numpy(dtype=np.int64), minlength=len(TIERS))
        entry = {"patches": int(len(rows))}
        if images is not None:
            entry["images"] = int((images["split"] == split).sum())
        entry.update({name: int(binned[i]) for i, name in enumerate(TIERS)})
        out[split] = entry
    return out


def fingerprint(index: pd.DataFrame) -> str:
    """Short hash of the index content, for checking two builds are identical."""
    h = hashlib.sha256()
    for col in ("split", "label_file"):
        h.update("\n".join(index[col].astype(str)).encode())
    for col in ("row", "col", *COUNT_COLUMNS, "label"):
        h.update(np.ascontiguousarray(index[col].to_numpy(dtype=np.int64)).tobytes())
    return h.hexdigest()[:16]


def table_checksum(frame: pd.DataFrame) -> str:
    """Short hash of every column of a table, names included.

    ``fingerprint`` identifies the patches and their labels; this also covers the
    columns derived from file names (window, rover position, image id), which the
    cross-validation folds, the strict subsets and the pixel lookup depend on.
    """
    h = hashlib.sha256()
    for column in frame.columns:
        values = frame[column]
        h.update(column.encode())
        if values.dtype.kind in "iub":
            h.update(np.ascontiguousarray(values.to_numpy(dtype=np.int64)).tobytes())
        else:
            h.update("\n".join(values.astype(str)).encode())
    return h.hexdigest()[:16]


def save_index(index: pd.DataFrame, images: pd.DataFrame, manifest: dict, out_dir) -> Path:
    """Write the index, the image table and the manifest to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index.to_parquet(out / INDEX_FILE, index=False, compression="zstd")
    images.to_csv(out / IMAGES_FILE, index=False)
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def load_index(artifact_dir="artifacts/patch_dataset", split: str | None = None):
    """Load a saved patch index. Returns ``(index, images, manifest)``.

    With ``split`` given, ``index`` holds only that split's rows (``patch_id``
    still refers to the full table). The stored index is checked against the
    fingerprint in the manifest.
    """
    src = Path(artifact_dir)
    index = pd.read_parquet(src / INDEX_FILE)
    index["split"] = pd.Categorical(index["split"].astype(str), categories=SPLITS, ordered=True)
    images = pd.read_csv(src / IMAGES_FILE)
    manifest = json.loads((src / MANIFEST_FILE).read_text())
    if fingerprint(index) != manifest["fingerprint"]:
        raise ValueError(f"{src / INDEX_FILE} does not match the fingerprint in its manifest")
    for name, table in (("index", index), ("images", images)):
        if "checksums" in manifest and table_checksum(table) != manifest["checksums"][name]:
            raise ValueError(f"the saved {name} table in {src} does not match the checksum in its manifest")
    if split is not None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        index = index[index["split"] == split].reset_index(drop=True)
    return index, images, manifest


def expert_test_rows(index: pd.DataFrame, pool_mer_hazard: bool = True) -> pd.DataFrame:
    """A pooled view of the expert-labeled test sets, as the proposal planned it.

    All Curiosity test patches, plus the hazard patches of the MER expert test
    set when ``pool_mer_hazard`` is set. The ``mission`` column tells the two
    apart, and they should be reported apart: MER patches come from other
    rovers and cameras, so recall on them measures transfer across missions.
    The final evaluation (scripts/evaluate_test.py) does not pool: it scores the
    splits ``test`` and ``test_mer`` separately and in full.
    """
    keep = index["split"] == "test"
    if pool_mer_hazard:
        keep |= (index["split"] == "test_mer") & (index["label"] == TIERS.index("hazard"))
    return index[keep]


def relabel(index: pd.DataFrame, hazard_threshold: float) -> np.ndarray:
    """Tier labels of the indexed patches at a different hazard threshold."""
    return tier_labels(index[list(COUNT_COLUMNS)].to_numpy(), hazard_threshold)
