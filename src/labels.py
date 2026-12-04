"""Label conventions shared by every TerraSafe module.

AI4Mars navigation masks store one byte per pixel:
0 soil, 1 bedrock, 2 sand, 3 big rock, 255 unlabeled (NULL).
TerraSafe groups the four terrain classes into three risk tiers.

The patch-labelling rule here is the same rule as
``patch_extraction.extract_patches_from_list`` (the reference implementation),
written on per-patch pixel counts instead of on pixels. That makes it cheap to
label hundreds of thousands of patches at once, and to relabel them at a
different hazard threshold without opening a single label image again.
"""
from __future__ import annotations

import numpy as np

NULL = 255
TERRAIN = ("soil", "bedrock", "sand", "big_rock")  # pixel values 0..3
SOIL, BEDROCK, SAND, BIG_ROCK = 0, 1, 2, 3

TIERS = ("safe", "caution", "hazard")  # tier ids 0..2
SAFE, CAUTION, HAZARD = 0, 1, 2
TIER_ID = {name: i for i, name in enumerate(TIERS)}

# soil -> safe, bedrock and sand -> caution, big rock -> hazard
TERRAIN_TO_TIER = np.array([SAFE, CAUTION, CAUTION, HAZARD], dtype=np.int8)

DEFAULT_HAZARD_THRESHOLD = 0.20
SENSITIVITY_THRESHOLDS = (0.10, 0.20, 0.30)

# Column names of the per-patch labeled-pixel counts in the patch index.
COUNT_COLUMNS = ("n_soil", "n_bedrock", "n_sand", "n_big_rock")


def _as_counts(counts) -> np.ndarray:
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.shape[1] != len(TERRAIN):
        raise ValueError(f"counts must have shape [n_patches, 4], got {counts.shape}")
    counts = counts.astype(np.int64, copy=False)
    if (counts < 0).any():
        raise ValueError("pixel counts cannot be negative")
    if (counts.sum(axis=1) == 0).any():
        raise ValueError("every patch needs at least one labeled pixel")
    return counts


def big_rock_fraction(counts) -> np.ndarray:
    """Share of each patch's *labeled* pixels that are big rock."""
    counts = _as_counts(counts)
    return counts[:, BIG_ROCK] / counts.sum(axis=1)


def terrain_labels(counts, hazard_threshold: float | None = None) -> np.ndarray:
    """Four-class terrain label per patch (0 soil, 1 bedrock, 2 sand, 3 big rock).

    The label is the most common terrain class among labeled pixels; ties go to
    the lowest class id, as in the reference implementation. If
    ``hazard_threshold`` is given, any patch whose big-rock fraction reaches it
    is labeled big rock regardless of the plurality (hazard priority).
    """
    counts = _as_counts(counts)
    y = counts.argmax(axis=1).astype(np.int8)
    if hazard_threshold is not None:
        y[counts[:, BIG_ROCK] / counts.sum(axis=1) >= hazard_threshold] = BIG_ROCK
    return y


def tier_labels(counts, hazard_threshold: float = DEFAULT_HAZARD_THRESHOLD) -> np.ndarray:
    """Three-tier risk label per patch (0 safe, 1 caution, 2 hazard).

    A patch is hazard when at least ``hazard_threshold`` of its labeled pixels
    are big rock. Otherwise it takes the tier of its most common terrain class.
    ``counts`` is ``[n_patches, 4]`` in ``COUNT_COLUMNS`` order.
    """
    return TERRAIN_TO_TIER[terrain_labels(counts, hazard_threshold)]


def tier_names(y) -> np.ndarray:
    """Tier ids -> 'safe' / 'caution' / 'hazard' strings."""
    return np.asarray(TIERS, dtype=object)[np.asarray(y, dtype=np.int64)]


def tier_counts(y) -> dict[str, int]:
    """How many patches carry each tier label, keyed by tier name."""
    binned = np.bincount(np.asarray(y, dtype=np.int64), minlength=len(TIERS))
    return {name: int(binned[i]) for i, name in enumerate(TIERS)}
