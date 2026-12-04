"""Handcrafted features for the classical TerraSafe models.

Logistic regression and the random forest do not look at pixels. They look at
a short list of numbers per patch that describes how bright it is and what its
texture is like, and this module computes that list. The feature set is the one
fixed in the project proposal. Values come out unscaled: standardization
belongs to the model pipeline, where it is fitted on training patches only.

A patch is a square 8-bit grayscale array. The 42 features, in column order:

histogram (16)
    Share of the patch's pixels in each of 16 equal-width intensity bins over
    0..255 (bin b holds intensities 16b to 16b + 15). The shares sum to 1.
moments (4)
    Mean, standard deviation, skewness and excess kurtosis of the pixel
    intensities. Population formulas without bias correction, the same as
    ``numpy.std``, ``scipy.stats.skew`` and ``scipy.stats.kurtosis`` with
    default arguments. Skewness and kurtosis are 0 for a constant patch.
gradient (4)
    Sobel gradient magnitude ``sqrt(gx**2 + gy**2) / 8`` from the two 3x3 Sobel
    kernels, with the patch border replicated. Dividing by 8 puts it in gray
    levels per pixel. The features are its mean, standard deviation and 90th
    percentile over the patch. The fourth is the Canny edge density: the share
    of pixels that ``skimage.feature.canny`` marks as edges with Gaussian
    sigma 1.0 and hysteresis thresholds 25.5 (low) and 51 (high), which are 10%
    and 20% of the 8-bit range (skimage's defaults).
lbp (10)
    Histogram of uniform local binary pattern codes with 8 neighbours at
    radius 1, from ``skimage.feature.local_binary_pattern(patch, 8, 1,
    method="uniform")``. Codes 0 to 8 count the neighbours at least as bright as
    the centre pixel when the ring of neighbours has at most two 0/1
    transitions; code 9 collects every other pattern. Shares of all pixels in
    the patch, summing to 1. Neighbours outside the patch count as 0, as in
    skimage.
glcm (8)
    Gray-level co-occurrence statistics. Intensities are quantized to 32 levels
    (``intensity // 8``). For each pixel distance, 1 and 3, the symmetric,
    normalized co-occurrence matrices at 0, 45, 90 and 135 degrees
    (``skimage.feature.graycomatrix``, which rounds diagonal offsets to whole
    pixels) are averaged into one matrix. Contrast, homogeneity, energy and
    correlation of that matrix follow ``skimage.feature.graycoprops``.
    Correlation is 1 for a patch with a single gray level.

Local binary patterns and Canny edges are taken from scikit-image as they are.
The cheap parts (histogram, moments, Sobel, the co-occurrence statistics) are
computed for many patches at once with numpy.
"""
from __future__ import annotations

import math
import time

import numpy as np
from skimage.feature import canny, graycomatrix, local_binary_pattern

MIN_SIDE = 16  # smallest patch side accepted
HISTOGRAM_BINS = 16
SOBEL_PERCENTILE = 90
CANNY_SIGMA = 1.0
CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD = 25.5, 51.0  # on the 0..255 scale
LBP_POINTS, LBP_RADIUS = 8, 1
GLCM_LEVELS = 32
GLCM_DISTANCES = (1, 3)
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_STATISTICS = ("contrast", "homogeneity", "energy", "correlation")

FEATURE_GROUPS: dict[str, list[str]] = {
    "histogram": [f"hist_{b:02d}" for b in range(HISTOGRAM_BINS)],
    "moments": ["mean", "std", "skewness", "kurtosis"],
    "gradient": ["sobel_mean", "sobel_std", f"sobel_p{SOBEL_PERCENTILE}", "canny_density"],
    "lbp": [f"lbp_{code}" for code in range(LBP_POINTS + 2)],
    "glcm": [f"glcm_{stat}_d{d}" for d in GLCM_DISTANCES for stat in GLCM_STATISTICS],
}
FEATURE_NAMES: list[str] = [name for names in FEATURE_GROUPS.values() for name in names]
N_FEATURES: int = len(FEATURE_NAMES)

# The numpy steps hold a few arrays the size of their input, so patches are fed
# to them in chunks of about this many pixels (8 patches of 128x128), which
# keeps memory flat and the working arrays in the CPU cache.
_CHUNK_PIXELS = 8 * 128 * 128
_GROUP_OF_COLUMN = np.repeat(list(FEATURE_GROUPS), [len(names) for names in FEATURE_GROUPS.values()])


def _as_patches(patches) -> np.ndarray:
    """Check the input and return it as uint8 ``[k, p, p]``."""
    patches = np.asarray(patches)
    shape = patches.shape
    if patches.dtype != np.uint8:
        raise TypeError(f"patches must be uint8 (8-bit grayscale), got {patches.dtype}")
    if patches.ndim == 2:
        patches = patches[None]
    if patches.ndim != 3 or patches.shape[1] != patches.shape[2]:
        raise ValueError(f"patches must be square, shaped [k, p, p] or [p, p]; got {shape}")
    if patches.shape[1] < MIN_SIDE:
        raise ValueError(f"patch side must be at least {MIN_SIDE} pixels, got {patches.shape[1]}")
    return patches


def _level_counts(patches: np.ndarray) -> np.ndarray:
    """Number of pixels at each of the 256 intensities, per patch: int64 ``[k, 256]``."""
    k = len(patches)
    shifted = patches.reshape(k, -1) + 256 * np.arange(k)[:, None]
    return np.bincount(shifted.ravel(), minlength=256 * k).reshape(k, 256)


def _histogram(patches: np.ndarray) -> np.ndarray:
    counts = _level_counts(patches)
    binned = counts.reshape(len(patches), HISTOGRAM_BINS, 256 // HISTOGRAM_BINS).sum(axis=2)
    return binned / patches[0].size


def _moments(patches: np.ndarray) -> np.ndarray:
    # Pixels take 256 values at most, so the moments are sums over intensity levels.
    counts = _level_counts(patches)
    n = patches[0].size
    levels = np.arange(256)
    mean = (counts @ levels) / n
    centred = levels - mean[:, None]
    squared = centred * centred
    weighted = counts * squared
    m2 = weighted.sum(axis=1) / n
    m3 = (weighted * centred).sum(axis=1) / n
    m4 = (weighted * squared).sum(axis=1) / n
    varies = m2 > 0  # false only for a constant patch, where m2 is exactly 0
    m2_safe = np.where(varies, m2, 1.0)
    skewness = np.where(varies, m3 / m2_safe**1.5, 0.0)
    kurtosis = np.where(varies, m4 / m2_safe**2 - 3.0, 0.0)
    return np.column_stack([mean, np.sqrt(m2), skewness, kurtosis])


def _sobel_magnitude(patches: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude in gray levels per pixel: float32 ``[k, p * p]``."""
    x = np.pad(patches, ((0, 0), (1, 1), (1, 1)), mode="edge").astype(np.float32)
    # A Sobel kernel is a [1, 2, 1] smoothing along one axis times a [-1, 0, 1]
    # difference along the other. Every value here is a whole number below 2**24,
    # so float32 arithmetic is exact up to the square root.
    smooth_rows = x[:, :-2, :] + 2 * x[:, 1:-1, :] + x[:, 2:, :]
    smooth_cols = x[:, :, :-2] + 2 * x[:, :, 1:-1] + x[:, :, 2:]
    gx = smooth_rows[:, :, 2:] - smooth_rows[:, :, :-2]
    gy = smooth_cols[:, 2:, :] - smooth_cols[:, :-2, :]
    return (np.sqrt(gx * gx + gy * gy) / 8).reshape(len(patches), -1)


def _percentile(values: np.ndarray, q: float) -> np.ndarray:
    """Row-wise percentile with linear interpolation, as ``np.percentile(values, q, axis=1)``."""
    position = (values.shape[1] - 1) * q / 100
    low = int(position)
    high = min(low + 1, values.shape[1] - 1)
    part = np.partition(values, (low, high), axis=1)
    below, above = part[:, low].astype(np.float64), part[:, high].astype(np.float64)
    return below + (above - below) * (position - low)


def _gradient(patches: np.ndarray) -> np.ndarray:
    magnitude = _sobel_magnitude(patches)
    edge_density = [
        canny(patch, sigma=CANNY_SIGMA, low_threshold=CANNY_LOW_THRESHOLD, high_threshold=CANNY_HIGH_THRESHOLD).mean()
        for patch in patches
    ]
    return np.column_stack(
        [
            magnitude.mean(axis=1, dtype=np.float64),
            magnitude.std(axis=1, dtype=np.float64),
            _percentile(magnitude, SOBEL_PERCENTILE),
            edge_density,
        ]
    )


def _lbp(patches: np.ndarray) -> np.ndarray:
    n_codes = LBP_POINTS + 2
    counts = np.empty((len(patches), n_codes))
    for i, patch in enumerate(patches):
        codes = local_binary_pattern(patch, LBP_POINTS, LBP_RADIUS, method="uniform")
        counts[i] = np.bincount(codes.astype(np.intp).ravel(), minlength=n_codes)
    return counts / patches[0].size


def _glcm(patches: np.ndarray) -> np.ndarray:
    quantized = patches // (256 // GLCM_LEVELS)
    counts = np.stack([graycomatrix(q, GLCM_DISTANCES, GLCM_ANGLES, levels=GLCM_LEVELS) for q in quantized])
    # [k, level, level, distance, angle] -> [k, distance, angle, level, level]
    counts = np.ascontiguousarray(counts.transpose(0, 3, 4, 1, 2), dtype=np.float64)
    counts = counts + counts.swapaxes(-2, -1)  # symmetric: each pixel pair counted in both orders
    p = (counts / counts.sum(axis=(-2, -1), keepdims=True)).mean(axis=2)  # [k, distance, level, level]

    levels = np.arange(GLCM_LEVELS, dtype=np.float64)
    gap2 = (levels[:, None] - levels[None, :]) ** 2
    contrast = (p * gap2).sum(axis=(-2, -1))
    homogeneity = (p / (1.0 + gap2)).sum(axis=(-2, -1))
    energy = np.sqrt((p * p).sum(axis=(-2, -1)))
    marginal = p.sum(axis=-1)  # the matrix is symmetric, so rows and columns share one marginal
    centred = levels - (marginal * levels).sum(axis=-1, keepdims=True)
    variance = (marginal * centred**2).sum(axis=-1)
    covariance = (p * centred[..., :, None] * centred[..., None, :]).sum(axis=(-2, -1))
    flat = variance < 1e-30  # a single gray level; graycoprops defines its correlation as 1
    correlation = np.where(flat, 1.0, covariance / np.where(flat, 1.0, variance))
    # [k, distance, statistic] -> the four statistics of distance 1, then of distance 3
    return np.stack([contrast, homogeneity, energy, correlation], axis=2).reshape(len(patches), -1)


_GROUP_FUNCTIONS = {"histogram": _histogram, "moments": _moments, "gradient": _gradient, "lbp": _lbp, "glcm": _glcm}


def _compute(patches: np.ndarray, groups) -> np.ndarray:
    """Features of the named groups for checked patches: float32 ``[k, n_columns]``."""
    out = np.empty((len(patches), sum(len(FEATURE_GROUPS[g]) for g in groups)), dtype=np.float32)
    step = max(1, _CHUNK_PIXELS // (patches.shape[1] * patches.shape[2]))
    for start in range(0, len(patches), step):
        chunk = patches[start : start + step]
        out[start : start + step] = np.concatenate([_GROUP_FUNCTIONS[g](chunk) for g in groups], axis=1)
    return out


def extract_features(patches) -> np.ndarray:
    """Handcrafted feature vector of each patch.

    ``patches`` is uint8 ``[k, p, p]``, or ``[p, p]`` for a single patch, with
    ``p >= 16``. Returns float32 ``[k, N_FEATURES]`` with columns in
    ``FEATURE_NAMES`` order. The result depends only on the pixels of each
    patch, not on which other patches are passed along with it.
    """
    return _compute(_as_patches(patches), list(FEATURE_GROUPS))


def group_columns(*groups: str) -> np.ndarray:
    """Column indices of the named feature groups, in column order.

    For ablations: ``X[:, group_columns("histogram", "moments")]`` keeps the
    intensity features and drops the texture ones.
    """
    unknown = [g for g in groups if not isinstance(g, str) or g not in FEATURE_GROUPS]
    if unknown or not groups:
        raise ValueError(f"name one or more feature groups out of {list(FEATURE_GROUPS)}; got {list(groups)}")
    return np.flatnonzero(np.isin(_GROUP_OF_COLUMN, groups))


def time_feature_groups(patches, repeats: int = 3) -> dict[str, float]:
    """Milliseconds per patch spent on each feature group, plus ``"total"``.

    Everything runs in the calling thread, and the best of ``repeats`` runs is
    kept. ``"total"`` times the whole feature vector in one go. A classical
    model's latency includes this cost: it cannot predict before the features
    of the patch exist. This is wall-clock time, so measure on a machine that
    is doing nothing else.
    """
    patches = _as_patches(patches)
    if len(patches) == 0 or repeats < 1:
        raise ValueError("timing needs at least one patch and one repeat")

    def best_ms(groups) -> float:
        best = math.inf
        for _ in range(repeats):
            start = time.perf_counter()
            _compute(patches, groups)
            best = min(best, time.perf_counter() - start)
        return 1e3 * best / len(patches)

    timings = {group: best_ms([group]) for group in FEATURE_GROUPS}
    timings["total"] = best_ms(list(FEATURE_GROUPS))
    return timings
