import numpy as np
import pytest
from PIL import Image

import labels
from labels import BIG_ROCK, CAUTION, HAZARD, SAFE, TERRAIN_TO_TIER, terrain_labels, tier_labels
from patch_extraction import extract_patches_from_list


def counts_of(mask):
    return np.array([[(mask == k).sum() for k in range(4)]])


def test_class_to_tier_mapping():
    assert TERRAIN_TO_TIER.tolist() == [SAFE, CAUTION, CAUTION, HAZARD]
    assert labels.TIERS == ("safe", "caution", "hazard")


@pytest.mark.parametrize(
    "counts, expected",
    [
        ([100, 0, 0, 0], SAFE),
        ([0, 100, 0, 0], CAUTION),
        ([0, 0, 100, 0], CAUTION),
        ([0, 0, 0, 100], HAZARD),
        ([80, 0, 0, 20], HAZARD),  # exactly at the 20% threshold counts as hazard
        ([81, 0, 0, 19], SAFE),  # just under it does not
        ([50, 50, 0, 0], SAFE),  # tie goes to the lowest class id
        ([0, 50, 50, 0], CAUTION),
        ([40, 30, 30, 0], SAFE),  # plurality is taken over terrain classes, not tiers
    ],
)
def test_tier_labels_cases(counts, expected):
    assert tier_labels([counts]).tolist() == [expected]


def test_threshold_moves_the_hazard_boundary():
    counts = [[85, 0, 0, 15]]
    assert tier_labels(counts, 0.10).tolist() == [HAZARD]
    assert tier_labels(counts, 0.20).tolist() == [SAFE]
    assert tier_labels(counts, 0.30).tolist() == [SAFE]


def test_plurality_big_rock_is_hazard_even_below_threshold():
    counts = [[24, 24, 24, 28]]
    assert tier_labels(counts, 0.30).tolist() == [HAZARD]
    assert terrain_labels(counts).tolist() == [BIG_ROCK]


def test_tier_is_the_tier_of_the_terrain_label():
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 500, size=(5000, 4))
    counts[counts.sum(axis=1) == 0, 0] = 1
    for thr in labels.SENSITIVITY_THRESHOLDS:
        assert (TERRAIN_TO_TIER[terrain_labels(counts, thr)] == tier_labels(counts, thr)).all()


@pytest.mark.parametrize("bad", [[1, 2, 3], [[1, 2, 3]], [[0, 0, 0, 0]], [[-1, 5, 0, 0]]])
def test_bad_counts_are_rejected(bad):
    with pytest.raises(ValueError):
        tier_labels(bad)


def test_names_and_counts():
    y = np.array([0, 1, 1, 2])
    assert labels.tier_names(y).tolist() == ["safe", "caution", "caution", "hazard"]
    assert labels.tier_counts(y) == {"safe": 1, "caution": 2, "hazard": 1}
    assert labels.tier_counts([]) == {"safe": 0, "caution": 0, "hazard": 0}


@pytest.mark.parametrize("threshold", [0.10, 0.20, 0.30])
def test_matches_reference_implementation(tmp_path, threshold):
    """Counts-based labels equal patch_extraction's labels, patch for patch."""
    rng = np.random.default_rng(int(threshold * 100))
    for i in range(300):
        patch = rng.choice([0, 1, 2, 3, 255], size=(16, 16), p=rng.dirichlet(np.ones(5) * 0.4)).astype(np.uint8)
        if (patch != 255).sum() == 0:
            patch[0, 0] = 0
        Image.fromarray(patch, mode="L").save(tmp_path / f"{i:03d}.png")
    files = sorted(p.name for p in tmp_path.iterdir())
    reference = extract_patches_from_list(
        files, str(tmp_path), patch_size=16, stride=16, min_labeled_frac=0.0, hazard_threshold=threshold
    )
    assert len(reference) == len(files)
    for fname, _, _, name in reference:
        mask = np.array(Image.open(tmp_path / fname))
        assert labels.tier_names(tier_labels(counts_of(mask), threshold))[0] == name
