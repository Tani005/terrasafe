"""Shared test fixtures: a miniature AI4Mars tree that needs no download.

The real dataset is 16 GB and is not in the repository, so the tests run on a
synthetic copy with the same folder layout, file naming and label values:
60 training masks, 6 Curiosity test masks and 4 MER test masks, each 96x96,
with a matching grayscale JPG per mask. Image brightness depends on the terrain
class, so a classifier trained on it can beat chance.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TEST_VARIANT = "masked-gold-min3-100agree"
CLASS_BRIGHTNESS = {0: 90, 1: 150, 2: 210, 3: 30, 255: 120}  # soil, bedrock, sand, big rock, unlabeled


@dataclass
class TinyData:
    root: Path  # folder holding msl/ and mer/
    size: int = 96
    kwargs: dict = field(default_factory=lambda: {"patch_size": 32, "stride": 32, "n_windows": 10})

    @property
    def train_dir(self) -> Path:
        return self.root / "msl" / "ncam" / "labels" / "train"

    @property
    def test_dir(self) -> Path:
        return self.root / "msl" / "ncam" / "labels" / "test" / TEST_VARIANT

    @property
    def mer_dir(self) -> Path:
        return self.root / "mer" / "labels" / "test" / TEST_VARIANT


def random_mask(rng: np.random.Generator, size: int = 96, p_null: float = 0.3) -> np.ndarray:
    """A label mask of rectangles: values 0-3 and 255, like an AI4Mars mask."""
    mask = np.full((size, size), 255, dtype=np.uint8)
    for _ in range(rng.integers(3, 9)):
        r0, c0 = rng.integers(0, size - 8, size=2)
        h, w = rng.integers(8, size, size=2)
        value = 255 if rng.random() < p_null else rng.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.15, 0.15])
        mask[r0 : r0 + h, c0 : c0 + w] = value
    return mask


def image_for_mask(rng: np.random.Generator, mask: np.ndarray) -> np.ndarray:
    base = np.vectorize(CLASS_BRIGHTNESS.get)(mask).astype(np.float64)
    return np.clip(base + rng.normal(0, 12, mask.shape), 0, 255).astype(np.uint8)


def msl_name(i: int, eye: str = "L", sclk: int | None = None) -> str:
    sclk = 400_000_000 + 1_000 * i if sclk is None else sclk
    return f"N{eye}B_{sclk:09d}EDR_F{i // 20:03d}{(i // 4) * 2:04d}NCAM{i:05d}M1"


def write_pair(rng, label_dir: Path, image_dir: Path, label_stem: str, image_stem: str, mask=None, size=96):
    label_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    mask = random_mask(rng, size) if mask is None else mask
    Image.fromarray(mask, mode="L").save(label_dir / f"{label_stem}.png")
    Image.fromarray(image_for_mask(rng, mask), mode="L").save(image_dir / f"{image_stem}.JPG", quality=95)
    return mask


@pytest.fixture(scope="session")
def tiny_data(tmp_path_factory) -> TinyData:
    rng = np.random.default_rng(7)
    root = tmp_path_factory.mktemp("ai4mars") / "ai4mars-dataset-merged-0.6"
    data = TinyData(root)
    edr = root / "msl" / "ncam" / "images" / "edr"
    for i in range(59):
        mask = None
        if i == 5:
            mask = np.full((96, 96), 255, dtype=np.uint8)  # fully unlabeled: yields no patch
        if i == 6:
            mask = np.zeros((96, 96), dtype=np.uint8)
            mask[:32, :32] = 3  # one all-big-rock patch
            mask[32:64, :8] = 3  # exactly 25% big rock in the next patch down
        write_pair(rng, data.train_dir, edr, msl_name(i), msl_name(i), mask)
    # A right-eye image sharing its timestamp with left-eye image 30 (a stereo pair).
    write_pair(rng, data.train_dir, edr, msl_name(30, eye="R"), msl_name(30, eye="R"))
    for i in range(100, 106):
        write_pair(rng, data.test_dir, edr, msl_name(i) + "_merged", msl_name(i))
    for i in range(4):
        stem = f"1n1296978{i:02d}eff0338p1931l0m1"
        write_pair(rng, data.mer_dir, root / "mer" / "images" / "test", f"{stem}_16165_T0_merged", stem)
    # As in the real archive: mer/labels/train exists but holds only a note.
    (root / "mer" / "labels" / "train").mkdir(parents=True)
    (root / "mer" / "labels" / "train" / "NOTE.txt").write_text("merged training labels are not part of this subset\n")
    return data


@pytest.fixture(scope="session")
def tiny_index(tiny_data):
    """``(index, images, manifest)`` built from the miniature dataset."""
    from patch_index import build_index

    return build_index(tiny_data.root, n_jobs=1, **tiny_data.kwargs)


@pytest.fixture(scope="session")
def tiny_artifacts(tiny_index, tmp_path_factory) -> Path:
    """Folder holding the saved miniature patch dataset."""
    from patch_index import save_index

    return save_index(*tiny_index, tmp_path_factory.mktemp("artifacts") / "patch_dataset")
