"""Patch store: pixels and cached features for rows of the patch index.

The patch index records where every kept patch sits (image, row, col) but holds
no pixels. This module turns index rows back into pixels: it opens each source
image once, cuts out the patches those rows ask for, and returns them aligned
with the rows. Patch extraction is never re-run, and no image is decoded more
often than needed.

Pixels come in three forms, depending on how much is asked for (a 128x128 patch
is 16 kB, so the validation split is 2 GB of pixels and the training split 7.7 GB):

* ``iter_image_patches`` yields one image's patches at a time.
* ``load_patches`` returns one array in memory, for sets that fit there.
* ``materialize_pixels`` writes a ``.npy`` file and maps it read-only.

The last two decode images on several threads.

``compute_features`` runs a feature function over the patches image by image,
on several processes when the job is large, and can cache the result on disk
next to a key that says which patches and which function it belongs to.
``cap_per_image`` selects the thinned training set of the proposal: every
hazard patch and at most about 20 other patches per image.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
import shutil
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import labels
from patch_index import find_ncam_root

# Where each mission's images sit under the dataset folder; files are <image_id>.JPG.
IMAGE_FOLDERS = {"msl": ("msl", "ncam", "images", "edr"), "mer": ("mer", "images", "test")}
# Feature jobs with fewer images than this run in the calling process whatever
# n_jobs says: starting worker processes costs about a second, more than a small job saves.
MIN_IMAGES_FOR_POOL = 128
_FETCH_HINT = "Fetch the images with scripts/fetch_msl_ncam.py or pass the dataset folder explicitly."


def dataset_root(data_root=None) -> Path:
    """The folder that holds ``msl/`` and ``mer/``, as an absolute path.

    ``data_root`` is anything ``patch_index.find_ncam_root`` accepts.
    """
    return find_ncam_root(data_root).absolute().parents[1]


def _image_file(root: Path, image_id: str, mission: str) -> Path:
    if mission not in IMAGE_FOLDERS:
        raise ValueError(f"mission must be one of {sorted(IMAGE_FOLDERS)}, got {mission!r}")
    return root.joinpath(*IMAGE_FOLDERS[mission], f"{image_id}.JPG")


def image_path(image_id: str, mission: str = "msl", data_root=None) -> Path:
    """Path of a patch's source image. Curiosity (msl) and MER images live in different folders."""
    return _image_file(dataset_root(data_root), image_id, mission)


def read_image(path) -> np.ndarray:
    """Read an image file as a uint8 ``[H, W]`` array, converting to 8-bit grayscale if it is anything else."""
    try:
        with Image.open(path) as im:
            return np.array(im if im.mode == "L" else im.convert("L"), dtype=np.uint8)
    except FileNotFoundError:
        raise FileNotFoundError(f"image file not found: {path}. {_FETCH_HINT}") from None
    except OSError as err:
        raise OSError(f"cannot read image {path}: {err}") from err


def _require_columns(index: pd.DataFrame, columns) -> None:
    missing = [c for c in columns if c not in index.columns]
    if missing:
        raise ValueError(f"the patch index is missing columns {missing}")


def _image_codes(index: pd.DataFrame) -> np.ndarray:
    """Image number of each row, numbered in order of first appearance. An image is a (mission, image_id) pair."""
    image, _ = pd.factorize(index["image_id"], use_na_sentinel=False)
    mission, missions = pd.factorize(index["mission"], use_na_sentinel=False)
    return pd.factorize(image.astype(np.int64) * len(missions) + mission)[0]


def _image_jobs(
    index: pd.DataFrame, data_root, patch_size: int, feature_fn=None
) -> tuple[list[np.ndarray], list[tuple]]:
    """Group the rows of ``index`` by source image, images in order of first appearance.

    Returns the row positions of each image and one ``_process_image`` job per
    image. Fails here, before any image is decoded, if an image file is missing.
    """
    _require_columns(index, ("mission", "image_id", "row", "col"))
    if patch_size < 1:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if len(index) == 0:
        return [], []
    root = dataset_root(data_root)
    code = _image_codes(index)
    order = np.argsort(code, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(code[order])) + 1)
    image_ids, missions = index["image_id"].to_numpy(), index["mission"].to_numpy()
    paths = [_image_file(root, image_ids[g[0]], missions[g[0]]) for g in groups]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(paths)} image files not found, the first is {missing[0]}. {_FETCH_HINT}"
        )
    rows, cols = index["row"].to_numpy(dtype=np.int64), index["col"].to_numpy(dtype=np.int64)
    jobs = [(os.fspath(p), rows[g], cols[g], int(patch_size), feature_fn) for p, g in zip(paths, groups)]
    return groups, jobs


def _process_image(job) -> np.ndarray:
    """Cut one image's patches and, if a feature function came with the job, reduce them to features."""
    path, rows, cols, patch_size, feature_fn = job
    image = read_image(path)
    height, width = image.shape
    outside = (rows < 0) | (cols < 0) | (rows + patch_size > height) | (cols + patch_size > width)
    if outside.any():
        raise ValueError(
            f"patch at row {rows[outside][0]}, col {cols[outside][0]} (size {patch_size}) "
            f"falls outside image {path}, which is {height}x{width}"
        )
    patches = np.empty((len(rows), patch_size, patch_size), dtype=np.uint8)
    for i, (r, c) in enumerate(zip(rows, cols)):
        patches[i] = image[r : r + patch_size, c : c + patch_size]
    if feature_fn is None:
        return patches
    features = np.asarray(feature_fn(patches), dtype=np.float32)
    if features.ndim != 2 or len(features) != len(patches):
        raise ValueError(
            f"feature_fn returned shape {features.shape} for the {len(patches)} patches of {path}; "
            f"expected [{len(patches)}, n_features]"
        )
    return features


def _n_workers(n_jobs: int | None) -> int:
    n_jobs = min(8, os.cpu_count() or 1) if n_jobs is None else int(n_jobs)
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be at least 1 (or None for the default), got {n_jobs}")
    return n_jobs


def iter_image_patches(
    index: pd.DataFrame, data_root=None, *, patch_size: int = 128
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(positions, patches)`` one image at a time, images in order of first appearance in ``index``.

    ``positions`` are row positions into ``index`` (as for ``iloc``, not
    ``patch_id``); ``patches`` is uint8 ``[k, patch_size, patch_size]`` for those
    rows. Each image is decoded once. Bad input is rejected by the call itself,
    before the first image is read.
    """
    groups, jobs = _image_jobs(index, data_root, patch_size)
    return ((positions, _process_image(job)) for positions, job in zip(groups, jobs))


def _fill(out: np.ndarray, groups, jobs, n_jobs: int) -> None:
    """Put every image's patches into their rows of ``out``.

    Several workers here are threads, not processes: Pillow releases the
    interpreter lock while it decodes a JPEG, and a thread can hand its patches
    over without copying them between processes. The workers only decode; this
    thread does the writing. No worker therefore holds ``out``, which matters
    when ``out`` is a memory map that has to be let go after an error.
    """
    if n_jobs == 1:
        for positions, job in zip(groups, jobs):
            out[positions] = _process_image(job)
        return
    with ThreadPoolExecutor(n_jobs) as pool:
        # reading the results raises the first error and cancels the rest
        for positions, patches in zip(groups, pool.map(_process_image, jobs)):
            out[positions] = patches


def load_patches(
    index: pd.DataFrame,
    data_root=None,
    *,
    patch_size: int = 128,
    n_jobs: int | None = None,
    max_bytes: int = 2 * 1024**3,
) -> np.ndarray:
    """Pixels of every row of ``index`` in memory: uint8 ``[len(index), patch_size, patch_size]`` in row order.

    Raises ValueError rather than allocate more than ``max_bytes``; larger sets
    go through ``iter_image_patches`` or ``materialize_pixels``.
    """
    needed = len(index) * patch_size * patch_size
    if needed > max_bytes:
        raise ValueError(
            f"{len(index):,} patches of {patch_size}x{patch_size} need {needed:,} bytes, over max_bytes="
            f"{max_bytes:,}. Load fewer rows, raise max_bytes, or use iter_image_patches / materialize_pixels."
        )
    n_jobs = _n_workers(n_jobs)
    groups, jobs = _image_jobs(index, data_root, patch_size)
    out = np.empty((len(index), patch_size, patch_size), dtype=np.uint8)
    _fill(out, groups, jobs, n_jobs)
    return out


@contextlib.contextmanager
def _replacing(path: Path):
    """A temporary path beside ``path``: renamed onto it if the block succeeds, removed if it fails."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def materialize_pixels(
    index: pd.DataFrame, out_path, data_root=None, *, patch_size: int = 128, n_jobs: int | None = None
) -> np.ndarray:
    """The pixels of every row of ``index`` as a ``.npy`` file, returned as a read-only memory map.

    The array is uint8 ``[len(index), patch_size, patch_size]`` in row order. A
    sidecar ``<out_path>.json`` records which rows the file holds (see
    ``rows_key``). When it matches, the existing file is returned and no image
    is read, so the call can stay in a script or notebook that runs many times.
    When it does not match, the file is written again: under a temporary name,
    renamed when complete, so a run that fails halfway leaves the old file as
    it was. Only if the disk has no room for both is the old file removed first.
    """
    out_path = Path(out_path)
    sidecar = Path(f"{out_path}.json")
    shape = (len(index), patch_size, patch_size)
    key = rows_key(index, patch_size)
    try:
        if json.loads(sidecar.read_text())["key"] == key:
            pixels = np.load(out_path, mmap_mode="r")
            if pixels.shape == shape and pixels.dtype == np.uint8:
                return pixels
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        pass
    n_jobs = _n_workers(n_jobs)
    groups, jobs = _image_jobs(index, data_root, patch_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    needed, free = len(index) * patch_size * patch_size, shutil.disk_usage(out_path.parent).free
    if needed > free and out_path.exists():
        # No room for the old file and the new one. The old one holds other rows, so it goes first.
        sidecar.unlink(missing_ok=True)
        out_path.unlink()
        free = shutil.disk_usage(out_path.parent).free
    if needed > free:  # a memory map that outgrows the disk kills the process instead of raising
        raise OSError(f"{out_path} needs {needed:,} bytes but only {free:,} are free on that disk")
    with _replacing(out_path) as tmp:
        pixels = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
        try:
            _fill(pixels, groups, jobs, n_jobs)
            pixels.flush()
        except BaseException as error:
            # The frames of the traceback still hold the map, and Windows can neither delete nor replace a
            # file that is mapped. Clearing them lets the map go before the temporary file is removed.
            traceback.clear_frames(error.__traceback__)
            raise
        finally:
            del pixels
        sidecar.unlink(missing_ok=True)  # the old sidecar must not vouch for the file about to take its place
    with _replacing(sidecar) as tmp:
        tmp.write_text(json.dumps({"key": key, "n": len(index), "patch_size": int(patch_size)}, indent=2) + "\n")
    return np.load(out_path, mmap_mode="r")


def _source_digest(feature_fn: Callable) -> str:
    """Hash of the file that defines ``feature_fn``; empty when it has no source file."""
    try:
        source = inspect.getsourcefile(feature_fn)
    except TypeError:
        source = None
    return hashlib.sha256(Path(source).read_bytes()).hexdigest() if source and os.path.isfile(source) else ""


def _rows_digest(index: pd.DataFrame, patch_size: int):
    """sha256 over what decides the pixels of the rows: which image, where in it, and the patch size."""
    _require_columns(index, ("patch_id", "mission", "image_id", "row", "col"))
    digest = hashlib.sha256()
    for column in ("patch_id", "row", "col"):
        digest.update(np.ascontiguousarray(index[column].to_numpy(dtype=np.int64)).tobytes())
    for column in ("mission", "image_id"):  # as codes in row order plus the distinct names, which is quick to hash
        codes, names = pd.factorize(index[column].astype(str), use_na_sentinel=False)
        digest.update(np.ascontiguousarray(codes.astype(np.int64)).tobytes())
        digest.update(("\x1f".join(names) + "\x1e").encode())
    digest.update(f"|{int(patch_size)}".encode())
    return digest


def rows_key(index: pd.DataFrame, patch_size: int = 128) -> str:
    """Key of the pixels of ``index``: changes with the patches, their order, their images or the patch size."""
    return _rows_digest(index, patch_size).hexdigest()


def cache_key(index: pd.DataFrame, feature_fn: Callable, patch_size: int = 128, tag: str = "") -> str:
    """Key of a cached feature matrix: sha256 over the patches, the patch size, the function and ``tag``.

    The patches enter as in ``rows_key``: ``patch_id``, ``row``, ``col``,
    ``mission`` and ``image_id`` in row order. The function enters as
    ``module.qualname`` together with a hash of the source file that defines
    it, so editing that file makes every cache built with the old code stale.

    The key cannot see anything else the function depends on: variables it
    captured, a helper module, model weights, a library version. ``tag`` is for
    those: put into it whatever must change the key.
    """
    name = getattr(feature_fn, "__qualname__", None)
    if name is None:
        raise TypeError(f"a cached feature function needs a qualified name (a plain def), got {feature_fn!r}")
    digest = _rows_digest(index, patch_size)
    digest.update(f"|{feature_fn.__module__}.{name}|{_source_digest(feature_fn)}|{tag}".encode())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_cached(cache_path: Path, key: str, n: int, names: list[str] | None) -> np.ndarray | None:
    """The cached matrix, or None if it is absent, unreadable or was computed for something else."""
    try:
        meta = json.loads(Path(f"{cache_path}.json").read_text())
        if meta["key"] != key:
            return None
        if names is not None and meta.get("feature_names") is not None and meta["feature_names"] != names:
            return None
        if meta["sha256"] != _file_sha256(cache_path):  # the sidecar vouches for another matrix than the one here
            return None
        features = np.load(cache_path)
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None
    if features.shape != (n, meta.get("n_features")):
        return None
    return features.astype(np.float32, copy=False)


def _save_cached(cache_path: Path, key: str, features: np.ndarray, names: list[str] | None) -> None:
    """Save the matrix, then the sidecar that vouches for it; each file is renamed into place when complete.

    The sidecar carries a checksum of the matrix file. Two runs with different
    feature code that finish at the same moment could otherwise leave one
    run's matrix under the other's key.
    """
    sidecar = Path(f"{cache_path}.json")
    sidecar.unlink(missing_ok=True)  # a run that dies between the two writes must not pair a new matrix with an old key
    with _replacing(cache_path) as tmp:
        with open(tmp, "wb") as f:
            np.save(f, features)
        checksum = _file_sha256(tmp)
    meta = {"key": key, "sha256": checksum, "n": int(features.shape[0]), "n_features": int(features.shape[1]),
            "feature_names": names}
    with _replacing(sidecar) as tmp:
        tmp.write_text(json.dumps(meta, indent=2) + "\n")


def _feature_results(groups, jobs, n_jobs: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """``(positions, features)`` per image, in the order of ``jobs``; from worker processes when the job is large."""
    if n_jobs == 1 or len(jobs) < MIN_IMAGES_FOR_POOL:
        for positions, job in zip(groups, jobs):
            yield positions, _process_image(job)
        return
    pool = ProcessPoolExecutor(n_jobs)
    try:
        chunk = max(1, min(16, len(jobs) // (4 * n_jobs)))
        yield from zip(groups, pool.map(_process_image, jobs, chunksize=chunk))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)  # after an error, drop the images not started yet


def compute_features(
    index: pd.DataFrame,
    feature_fn: Callable[[np.ndarray], np.ndarray],
    data_root=None,
    *,
    patch_size: int = 128,
    n_jobs: int | None = None,
    cache_path=None,
    feature_names=None,
    cache_tag: str | None = None,
) -> np.ndarray:
    """Feature matrix of the patches in ``index``: float32 ``[len(index), n_features]`` in row order.

    ``feature_fn`` maps uint8 patches ``[k, patch_size, patch_size]`` to ``[k, n_features]``
    and is called once per image. With ``n_jobs`` other than 1 a large job runs
    on a process pool, so the function must be picklable: a top-level function of
    an importable module.

    With ``cache_path`` (a ``.npy`` path) the result is stored there with a
    sidecar ``<cache_path>.json`` holding ``key`` (see ``cache_key``), ``n``,
    ``n_features`` and ``feature_names``. When the stored key matches, the matrix
    is loaded and returned without reading any image; when it does not, or the
    stored feature names differ from ``feature_names``, it is recomputed.

    The key follows the rows and the source file of ``feature_fn``, nothing
    else. A function defined in a notebook cell has no source file, and a
    function that captured variables (a closure: a model, a parameter) can
    change without its file changing. For those the cache could go stale
    unnoticed, so they are cached only with a ``cache_tag`` that names what
    they depend on, for example ``"cnn-v3-epoch20"``; change the tag when that
    changes.
    """
    names = None if feature_names is None else [str(name) for name in feature_names]
    key = None
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_tag is None and (not _source_digest(feature_fn) or getattr(feature_fn, "__closure__", None)):
            kind = "captures variables" if _source_digest(feature_fn) else "has no source file"
            raise ValueError(
                f"{getattr(feature_fn, '__qualname__', feature_fn)!r} {kind}, so a cached result could go stale "
                "unnoticed. Pass cache_tag naming what the function depends on, or leave cache_path out.")
        key = cache_key(index, feature_fn, patch_size, cache_tag or "")
        cached = _load_cached(cache_path, key, len(index), names)
        if cached is not None:
            return cached

    n_jobs = _n_workers(n_jobs)
    groups, jobs = _image_jobs(index, data_root, patch_size, feature_fn)
    if cache_path is not None:  # a cache folder that cannot be made should stop the run now, not after the work
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    out = None
    with contextlib.closing(_feature_results(groups, jobs, n_jobs)) as results:
        for positions, features in results:
            if out is None:
                if names is not None and len(names) != features.shape[1]:
                    raise ValueError(
                        f"feature_fn returned {features.shape[1]} features but feature_names has {len(names)}"
                    )
                out = np.empty((len(index), features.shape[1]), dtype=np.float32)
            if features.shape[1] != out.shape[1]:
                raise ValueError(
                    f"feature_fn returned {features.shape[1]} features for one image and {out.shape[1]} for another"
                )
            out[positions] = features
    if out is None:  # no rows, so the function was never called
        out = np.zeros((0, len(names or ())), dtype=np.float32)
    if cache_path is not None:
        _save_cached(cache_path, key, out, names)
    return out


def cap_per_image(
    index: pd.DataFrame, max_per_image: int = 20, *, keep_label: int = labels.HAZARD, seed: int = 0
) -> np.ndarray:
    """Sorted row positions of a thinned set: every ``keep_label`` patch, at most ``max_per_image`` others per image.

    This is the training-set rule of the proposal: "keep every hazard patch and
    cap the rest at about 20 per image". The other patches of an image are drawn
    uniformly at random. The draw is tied to ``seed`` and ``patch_id``, so the
    same patches are chosen whatever the order of the rows, and thinning one
    split picks the same patches as thinning the whole index.
    """
    _require_columns(index, ("patch_id", "mission", "image_id", "label"))
    if max_per_image < 0:
        raise ValueError(f"max_per_image cannot be negative, got {max_per_image}")
    kept = index["label"].to_numpy() == keep_label
    others = np.flatnonzero(~kept)
    if len(others) == 0:
        return np.flatnonzero(kept)
    patch_id = index["patch_id"].to_numpy(dtype=np.int64)[others]
    if patch_id.min() < 0:
        raise ValueError("patch_id cannot be negative")
    # One uniform draw per patch id; within an image the patches with the smallest draws stay.
    draw = np.random.default_rng(seed).random(int(patch_id.max()) + 1)[patch_id]
    ranked = pd.DataFrame(
        {"image": _image_codes(index)[others], "draw": draw, "patch_id": patch_id, "position": others}
    ).sort_values(["image", "draw", "patch_id"])
    chosen = ranked.groupby("image", sort=False).head(max_per_image)["position"].to_numpy()
    return np.sort(np.concatenate([np.flatnonzero(kept), chosen]))
