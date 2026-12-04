import pickle
import warnings

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage as ndi
from scipy import stats
from skimage.feature import canny, graycomatrix, graycoprops, local_binary_pattern

from features import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    N_FEATURES,
    extract_features,
    group_columns,
    time_feature_groups,
)

SIZES = (16, 21, 32, 128)
GLCM_STATISTICS = ("contrast", "homogeneity", "energy", "correlation")


def varied_patches(size, seed=0):
    """Eight patches that differ in kind: noise, smooth texture, flat blocks, hard edges, near-constant."""
    rng = np.random.default_rng(seed)
    r, c = np.mgrid[:size, :size]
    speck = np.full((size, size), 200)
    speck[size // 2, size // 3] = 201  # a single pixel one gray level brighter
    return np.stack(
        [
            rng.integers(0, 256, (size, size)),  # white noise
            (3 * r + 5 * c) % 256,  # a ramp that wraps around
            ndi.gaussian_filter(rng.normal(120, 60, (size, size)), 2).clip(0, 255),  # smooth texture
            np.kron(rng.integers(0, 256, (size // 8 + 1, size // 8 + 1)), np.ones((8, 8), int))[:size, :size],
            np.where(c < size // 2, 20, 230),  # one vertical edge
            rng.integers(100, 104, (size, size)),  # four gray levels inside one histogram bin
            speck,
            np.where((r // 2) % 2 == 0, 60, 180),  # stripes
        ]
    ).astype(np.uint8)


def lbp_reference(patch):
    codes = local_binary_pattern(patch, 8, 1, method="uniform")
    return np.bincount(codes.astype(int).ravel(), minlength=10) / patch.size


def glcm_reference(patch):
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    p = graycomatrix(patch // 8, [1, 3], angles, levels=32, symmetric=True, normed=True)
    p = p.mean(axis=3, keepdims=True)  # one matrix per distance
    return [graycoprops(p, stat)[d, 0] for d in range(2) for stat in GLCM_STATISTICS]


def cut_patches(tiny_data, index):
    """The indexed patches of the miniature dataset, cut from its JPGs with PIL."""
    size = tiny_data.kwargs["patch_size"]
    folders = {"msl": tiny_data.root / "msl" / "ncam" / "images" / "edr", "mer": tiny_data.root / "mer" / "images" / "test"}
    patches = []
    for mission, image_id, r, c in zip(index["mission"], index["image_id"], index["row"], index["col"]):
        with Image.open(folders[mission] / f"{image_id}.JPG") as im:
            patches.append(np.asarray(im)[r : r + size, c : c + size])
    return np.stack(patches)


@pytest.fixture(scope="module", params=SIZES)
def case(request):
    """``(patches, features)`` for one patch size."""
    patches = varied_patches(request.param)
    return patches, extract_features(patches)


def test_feature_names_follow_the_groups():
    assert list(FEATURE_GROUPS) == ["histogram", "moments", "gradient", "lbp", "glcm"]
    assert [len(names) for names in FEATURE_GROUPS.values()] == [16, 4, 4, 10, 8]
    assert FEATURE_NAMES == [name for names in FEATURE_GROUPS.values() for name in names]
    assert N_FEATURES == len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 42


def test_output_shape_and_dtype():
    patches = varied_patches(32)
    X = extract_features(patches)
    assert X.shape == (len(patches), N_FEATURES) and X.dtype == np.float32
    single = extract_features(patches[2])
    assert single.shape == (1, N_FEATURES) and np.array_equal(single[0], X[2])
    assert np.array_equal(extract_features(list(patches)), X)
    empty = extract_features(np.zeros((0, 32, 32), dtype=np.uint8))
    assert empty.shape == (0, N_FEATURES) and empty.dtype == np.float32


def test_histogram_has_16_equal_bins(case):
    patches, X = case
    got = X[:, group_columns("histogram")]
    want = [np.histogram(p, bins=16, range=(0, 256))[0] / p.size for p in patches]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-7)
    np.testing.assert_allclose(got.sum(axis=1), 1, atol=1e-6)


def test_histogram_bin_edges():
    patch = np.zeros((16, 16), dtype=np.uint8)
    patch[0, :4] = [15, 16, 239, 255]  # top of bin 0, bottom of bin 1, top of bin 14, top of bin 15
    counts = extract_features(patch)[0, group_columns("histogram")] * patch.size
    assert counts.tolist() == [253, 1] + [0] * 12 + [1, 1]


def test_moments_match_numpy_and_scipy(case):
    patches, X = case
    flat = patches.reshape(len(patches), -1).astype(np.float64)
    want = np.column_stack(
        [flat.mean(axis=1), flat.std(axis=1), stats.skew(flat, axis=1), stats.kurtosis(flat, axis=1)]
    )
    np.testing.assert_allclose(X[:, group_columns("moments")], want, rtol=1e-6, atol=1e-6)


def test_gradient_matches_scipy_sobel_and_skimage_canny(case):
    patches, X = case
    want = []
    for patch in patches:
        x = patch.astype(np.float64)
        magnitude = np.hypot(ndi.sobel(x, axis=0), ndi.sobel(x, axis=1)) / 8  # ndimage replicates the border too
        edges = canny(patch, sigma=1.0, low_threshold=25.5, high_threshold=51.0)
        assert np.array_equal(edges, canny(patch))  # the documented parameters are skimage's defaults
        want.append([magnitude.mean(), magnitude.std(), np.percentile(magnitude, 90), edges.mean()])
    np.testing.assert_allclose(X[:, group_columns("gradient")], want, rtol=1e-5, atol=1e-6)


def test_sobel_magnitude_is_in_gray_levels_per_pixel():
    ramp = np.tile(3 * np.arange(64, dtype=np.uint8), (64, 1))  # rises 3 gray levels per pixel along each row
    for patch in (ramp, ramp.T):
        f = dict(zip(FEATURE_NAMES, extract_features(patch)[0]))
        assert f["sobel_p90"] == pytest.approx(3.0)
        assert f["sobel_mean"] == pytest.approx(3.0 * 63 / 64)  # the two border columns see half the slope
        assert f["canny_density"] == 0.0  # an even slope has no edge


def test_edges_raise_the_canny_density():
    flat = np.full((64, 64), 90, dtype=np.uint8)
    boxes = flat.copy()
    boxes[8:24, 8:24] = boxes[36:56, 30:50] = 200
    density = extract_features(np.stack([flat, boxes]))[:, FEATURE_NAMES.index("canny_density")]
    assert density[0] == 0.0
    assert 0.02 < density[1] < 0.10  # two box outlines, 60 and 76 pixels long, on 4096 pixels


def test_lbp_histogram_matches_skimage(case):
    patches, X = case
    got = X[:, group_columns("lbp")]
    np.testing.assert_allclose(got, [lbp_reference(p) for p in patches], rtol=0, atol=1e-6)
    np.testing.assert_allclose(got.sum(axis=1), 1, atol=1e-6)


def test_glcm_statistics_match_skimage(case):
    patches, X = case
    want = [glcm_reference(p) for p in patches]
    np.testing.assert_allclose(X[:, group_columns("glcm")], want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("size", [16, 128])
@pytest.mark.parametrize("value", [0, 77, 255])
def test_constant_patch(value, size):
    """All black, all white and flat gray give finite features with the documented conventions."""
    patch = np.full((size, size), value, dtype=np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = extract_features(patch)[0]
    assert np.isfinite(x).all()
    f = dict(zip(FEATURE_NAMES, x.tolist()))
    assert f[f"hist_{value // 16:02d}"] == 1.0 and x[group_columns("histogram")].sum() == 1.0
    assert (f["mean"], f["std"], f["skewness"], f["kurtosis"]) == (value, 0.0, 0.0, 0.0)
    assert x[group_columns("gradient")].tolist() == [0.0] * 4
    np.testing.assert_allclose(x[group_columns("lbp")], lbp_reference(patch), rtol=0, atol=1e-6)
    if value == 0:
        assert f["lbp_8"] == 1.0  # nothing is darker than black, inside the patch or beyond its border
    assert x[group_columns("glcm")].tolist() == [0.0, 1.0, 1.0, 1.0] * 2
    np.testing.assert_allclose(x[group_columns("glcm")], glcm_reference(patch), rtol=0, atol=1e-6)


def test_extreme_patches_give_finite_features():
    rng = np.random.default_rng(1)
    r, c = np.mgrid[:64, :64]
    spark = np.zeros((64, 64), dtype=int)
    spark[40, 13] = 255
    patches = np.stack(
        [
            rng.integers(0, 256, (64, 64)),
            rng.integers(0, 2, (64, 64)) * 255,  # salt and pepper
            (r + c) % 2 * 255,  # checkerboard
            np.where(r < 32, 0, 255),  # half black, half white
            spark,  # one white pixel on black
            255 - spark,
        ]
    ).astype(np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X = extract_features(patches)
    assert X.shape == (len(patches), N_FEATURES) and np.isfinite(X).all()


def test_pure_and_deterministic():
    patches = varied_patches(32, seed=3)
    before = patches.copy()
    patches.setflags(write=False)  # as when the pixels come from a read-only memory map
    first = extract_features(patches)
    assert np.array_equal(first, extract_features(patches))
    assert np.array_equal(patches, before)
    assert np.array_equal(first, extract_features(np.asfortranarray(before)))  # memory layout does not matter


def test_a_patch_gets_the_same_features_alone_or_in_any_batch():
    patches = np.concatenate([varied_patches(128, seed) for seed in range(5)])  # more than one internal chunk
    together = extract_features(patches)
    assert np.array_equal(together, np.concatenate([extract_features(p) for p in patches]))
    order = np.random.default_rng(0).permutation(len(patches))
    assert np.array_equal(extract_features(patches[order]), together[order])


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.uint16, bool])
def test_only_8_bit_pixels_are_accepted(dtype):
    with pytest.raises(TypeError, match="uint8"):
        extract_features(np.zeros((2, 32, 32), dtype=dtype))


@pytest.mark.parametrize("shape", [(32,), (32, 16), (4, 32, 16), (2, 2, 32, 32), (15, 15), (4, 15, 15)])
def test_wrong_shapes_are_rejected(shape):
    with pytest.raises(ValueError):
        extract_features(np.zeros(shape, dtype=np.uint8))


def test_group_columns():
    start = 0
    for group, names in FEATURE_GROUPS.items():
        columns = group_columns(group)
        assert columns.tolist() == list(range(start, start + len(names)))
        assert [FEATURE_NAMES[i] for i in columns] == names
        start += len(names)
    intensity = group_columns("moments", "histogram")  # column order, whatever the argument order
    assert intensity.tolist() == list(range(20))
    assert group_columns("lbp", "lbp").tolist() == group_columns("lbp").tolist()
    assert group_columns(*FEATURE_GROUPS).tolist() == list(range(N_FEATURES))
    for bad in [(), ("texture",), ("lbp", "LBP"), (["lbp"],)]:
        with pytest.raises(ValueError):
            group_columns(*bad)


def test_time_feature_groups():
    patches = varied_patches(32)
    timings = time_feature_groups(patches, repeats=2)
    assert list(timings) == [*FEATURE_GROUPS, "total"]
    assert all(isinstance(ms, float) and ms > 0 for ms in timings.values())
    with pytest.raises(ValueError):
        time_feature_groups(patches[:0])
    with pytest.raises(ValueError):
        time_feature_groups(patches, repeats=0)


def test_extract_features_can_be_sent_to_a_process_pool():
    assert pickle.loads(pickle.dumps(extract_features)) is extract_features


def test_patches_cut_from_jpegs(tiny_data, tiny_index):
    """Decoded JPEG pixels are smooth, with flat areas; the features still agree with the library calls."""
    index = tiny_index[0].groupby("split", observed=True).head(10)
    patches = cut_patches(tiny_data, index)
    assert patches.shape == (len(index), 32, 32) and set(index["mission"]) == {"msl", "mer"}
    X = extract_features(patches)
    assert np.isfinite(X).all()
    np.testing.assert_allclose(X[:, FEATURE_NAMES.index("mean")], patches.mean(axis=(1, 2)), rtol=1e-6)
    np.testing.assert_allclose(X[:, group_columns("lbp")], [lbp_reference(p) for p in patches], rtol=0, atol=1e-6)
    np.testing.assert_allclose(X[:, group_columns("glcm")], [glcm_reference(p) for p in patches], rtol=1e-6, atol=1e-6)


def test_works_as_the_feature_function_of_the_patch_store(tiny_data, tiny_index):
    patch_store = pytest.importorskip("patch_store")
    index = tiny_index[0].groupby("split", observed=True).head(10)
    X = patch_store.compute_features(
        index, extract_features, tiny_data.root, patch_size=32, n_jobs=1, feature_names=FEATURE_NAMES
    )
    assert X.dtype == np.float32 and X.shape == (len(index), N_FEATURES)
    assert np.array_equal(X, extract_features(cut_patches(tiny_data, index)))
