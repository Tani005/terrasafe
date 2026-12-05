import functools
import hashlib
import json
import os
import threading
import types
import weakref
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import patch_store as ps
from labels import HAZARD, SAFE

P = 32  # patch size of the miniature dataset
CALLS = []  # patches per call of counted_mean_std


def mean_std(patches):
    flat = patches.reshape(len(patches), -1).astype(np.float64)
    return np.column_stack([flat.mean(axis=1), flat.std(axis=1)])


def mean_std_pid(patches):
    """Mean, standard deviation and the id of the process that computed them."""
    return np.column_stack([mean_std(patches), np.full(len(patches), os.getpid())])


def counted_mean_std(patches):
    CALLS.append(len(patches))
    return mean_std(patches)


def direct_crop(root, row, size=P):
    """The patch of one index row, cut straight from its JPG without patch_store."""
    folder = root / "mer" / "images" / "test" if row.mission == "mer" else root / "msl" / "ncam" / "images" / "edr"
    with Image.open(folder / f"{row.image_id}.JPG") as im:
        return np.array(im)[row.row : row.row + size, row.col : row.col + size]


@pytest.fixture(scope="module")
def tiny(tiny_data, tiny_index):
    """``(index, dataset folder, pixels of every index row)`` for the miniature dataset."""
    index = tiny_index[0]
    return index, tiny_data.root, ps.load_patches(index, tiny_data.root, patch_size=P, n_jobs=1)


def test_pixels_equal_a_direct_crop_of_the_jpg(tiny):
    index, root, pixels = tiny
    assert pixels.shape == (len(index), P, P) and pixels.dtype == np.uint8
    for i, row in enumerate(index.itertuples(index=False)):
        assert np.array_equal(pixels[i], direct_crop(root, row))
    assert set(index["mission"]) == {"msl", "mer"} and len(np.unique(pixels)) > 100


def test_mer_rows_resolve_to_the_mer_folder(tiny):
    index, root, _ = tiny
    mer = index[index["mission"] == "mer"]
    image_id = mer["image_id"].iloc[0]
    assert ps.image_path(image_id, "mer", root) == root / "mer" / "images" / "test" / f"{image_id}.JPG"
    assert ps.image_path("X", data_root=root) == root / "msl" / "ncam" / "images" / "edr" / "X.JPG"
    assert ps.image_path(image_id, "mer", root).is_file() and not ps.image_path(image_id, "msl", root).is_file()
    patches = ps.load_patches(mer, root, patch_size=P, n_jobs=1)
    for i, row in enumerate(mer.itertuples(index=False)):
        assert np.array_equal(patches[i], direct_crop(root, row))
    with pytest.raises(ValueError, match="mission"):
        ps.image_path("X", "m2020", root)


def test_dataset_root_from_any_starting_point(tiny_data, monkeypatch):
    root = tiny_data.root
    for start in (root, root.parent, root / "msl" / "ncam"):
        assert ps.dataset_root(start) == root
    monkeypatch.setenv("TERRASAFE_DATA", str(root))
    assert ps.dataset_root() == root
    monkeypatch.chdir(root / "msl")  # a relative path with no parent folders in it
    assert ps.dataset_root("ncam").is_absolute() and ps.dataset_root("ncam").resolve() == root.resolve()


def test_shuffled_index_and_split_subset_stay_aligned_with_their_rows(tiny):
    index, root, pixels = tiny
    shuffled = index.sample(frac=1.0, random_state=3)  # row labels no longer equal row positions
    val = index[index["split"] == "val"]
    assert val.index[0] != 0 and len(val) > 20
    for part in (shuffled, val, index.iloc[::-1], index.iloc[[5, 5, 0]]):
        got = ps.load_patches(part, root, patch_size=P, n_jobs=1)
        assert np.array_equal(got, pixels[part["patch_id"].to_numpy()])  # patch_id is the row of the full index


def test_iter_image_patches_goes_image_by_image_in_order_of_first_appearance(tiny):
    index, root, pixels = tiny
    shuffled = index.sample(frac=1.0, random_state=4)
    image_ids, patch_ids = shuffled["image_id"].to_numpy(), shuffled["patch_id"].to_numpy()
    items = list(ps.iter_image_patches(shuffled, root, patch_size=P))
    assert [image_ids[positions[0]] for positions, _ in items] == pd.unique(image_ids).tolist()
    for positions, patches in items:
        assert len(set(image_ids[positions])) == 1 and (np.diff(positions) > 0).all()
        assert patches.dtype == np.uint8 and np.array_equal(patches, pixels[patch_ids[positions]])
    assert sorted(np.concatenate([positions for positions, _ in items]).tolist()) == list(range(len(shuffled)))


def test_features_follow_index_rows_and_small_jobs_stay_in_process(tiny):
    index, root, pixels = tiny
    features = ps.compute_features(index, mean_std_pid, root, patch_size=P, n_jobs=2)
    assert features.shape == (len(index), 3) and features.dtype == np.float32
    assert np.allclose(features[:, :2], mean_std(pixels), rtol=1e-6)
    assert set(features[:, 2].astype(int).tolist()) == {os.getpid()}  # 64 images are not worth starting workers for
    shuffled = index.sample(frac=1.0, random_state=7)
    again = ps.compute_features(shuffled, mean_std, root, patch_size=P, n_jobs=1)
    assert np.array_equal(again, features[shuffled["patch_id"].to_numpy(), :2])


def test_features_from_a_process_pool_equal_the_serial_result(tiny, monkeypatch):
    index, root, _ = tiny
    serial = ps.compute_features(index, mean_std_pid, root, patch_size=P, n_jobs=1)
    monkeypatch.setattr(ps, "MIN_IMAGES_FOR_POOL", 1)
    pooled = ps.compute_features(index, mean_std_pid, root, patch_size=P, n_jobs=2)
    assert os.getpid() not in set(pooled[:, 2].astype(int).tolist())  # really computed by worker processes
    assert np.array_equal(pooled[:, :2], serial[:, :2])
    with pytest.raises(ValueError, match="outside"):  # an error in a worker process reaches the caller
        ps.compute_features(index.assign(row=80), mean_std_pid, root, patch_size=P, n_jobs=2)


def test_pixels_decoded_on_threads_equal_the_serial_result(tiny, tmp_path, monkeypatch):
    index, root, pixels = tiny
    read_image, decoding_threads = ps.read_image, set()

    def recording_read(path):
        decoding_threads.add(threading.get_ident())
        return read_image(path)

    monkeypatch.setattr(ps, "read_image", recording_read)
    assert np.array_equal(ps.load_patches(index, root, patch_size=P, n_jobs=4), pixels)
    assert decoding_threads and threading.get_ident() not in decoding_threads  # all decoded off the calling thread
    assert np.array_equal(ps.materialize_pixels(index, tmp_path / "pixels.npy", root, patch_size=P, n_jobs=4), pixels)
    decoding_threads.clear()
    ps.load_patches(index, root, patch_size=P, n_jobs=1)
    assert decoding_threads == {threading.get_ident()}
    with pytest.raises(ValueError, match="outside"):  # an error on a worker thread reaches the caller
        ps.load_patches(index.assign(row=80), root, patch_size=P, n_jobs=4)


def test_cache_hit_reads_no_image_and_a_changed_index_recomputes(tiny, tmp_path):
    index, root, _ = tiny
    cache, sidecar = tmp_path / "cache" / "features.npy", tmp_path / "cache" / "features.npy.json"
    kwargs = dict(patch_size=P, n_jobs=1, cache_path=cache, feature_names=["mean", "std"])
    nowhere = tmp_path / "no_dataset_here"

    CALLS.clear()
    first = ps.compute_features(index, counted_mean_std, root, **kwargs)
    assert sum(CALLS) == len(index)
    assert json.loads(sidecar.read_text()) == {
        "key": ps.cache_key(index, counted_mean_std, P),
        "sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
        "n": len(index),
        "n_features": 2,
        "feature_names": ["mean", "std"],
    }
    assert sorted(os.listdir(cache.parent)) == ["features.npy", "features.npy.json"]  # no temporary file left
    assert np.array_equal(np.load(cache), first)

    CALLS.clear()
    again = ps.compute_features(index, counted_mean_std, nowhere, **kwargs)
    assert CALLS == [] and again.dtype == np.float32 and np.array_equal(again, first)

    shuffled = index.sample(frac=1.0, random_state=8)  # the same patches in another order: same size, other key
    reordered = ps.compute_features(shuffled, counted_mean_std, root, **kwargs)
    assert sum(CALLS) == len(index) and np.array_equal(reordered, first[shuffled["patch_id"].to_numpy()])
    with pytest.raises(FileNotFoundError):  # the cache now belongs to `shuffled`: `index` needs the images again
        ps.compute_features(index, counted_mean_std, nowhere, **kwargs)

    CALLS.clear()
    part = index[index["split"] != "val"]
    recomputed = ps.compute_features(part, counted_mean_std, root, **kwargs)
    assert sum(CALLS) == len(part) and np.array_equal(recomputed, first[part["patch_id"].to_numpy()])
    assert json.loads(sidecar.read_text())["n"] == len(part)


def test_cache_is_tied_to_the_function_and_the_patch_size(tiny, tmp_path):
    index, root, pixels = tiny
    kwargs = dict(n_jobs=1, cache_path=tmp_path / "features.npy")

    def stored_key():
        return json.loads((tmp_path / "features.npy.json").read_text())["key"]

    ps.compute_features(index, mean_std, root, patch_size=P, **kwargs)
    assert stored_key() == ps.cache_key(index, mean_std, P)
    CALLS.clear()
    ps.compute_features(index, counted_mean_std, root, patch_size=P, **kwargs)  # same shape, another function
    assert sum(CALLS) == len(index) and stored_key() == ps.cache_key(index, counted_mean_std, P)
    CALLS.clear()
    small = ps.compute_features(index, counted_mean_std, root, patch_size=16, **kwargs)  # top-left 16x16 of each patch
    assert sum(CALLS) == len(index) and stored_key() == ps.cache_key(index, counted_mean_std, 16)
    assert np.allclose(small, mean_std(pixels[:, :16, :16]), rtol=1e-6)


def test_cache_key_covers_rows_order_patch_size_and_function(tiny):
    index = tiny[0]
    key = ps.cache_key(index, mean_std, P)
    assert len(key) == 64 and key == ps.cache_key(index.astype({"patch_id": np.int64, "row": np.int32}), mean_std, P)
    others = [
        ps.cache_key(index.iloc[::-1], mean_std, P),
        ps.cache_key(index.iloc[1:], mean_std, P),
        ps.cache_key(index.assign(col=index["col"] + 1), mean_std, P),
        ps.cache_key(index, mean_std, 16),
        ps.cache_key(index, counted_mean_std, P),
    ]
    assert len({key, *others}) == 6
    with pytest.raises(TypeError, match="qualified name"):
        ps.cache_key(index, functools.partial(mean_std), P)


def test_cache_with_other_feature_names_or_a_damaged_file_is_recomputed(tiny, tmp_path):
    index, root, _ = tiny
    cache, sidecar = tmp_path / "features.npy", tmp_path / "features.npy.json"
    kwargs = dict(patch_size=P, n_jobs=1, cache_path=cache)
    first = ps.compute_features(index, counted_mean_std, root, feature_names=["mean", "std"], **kwargs)
    CALLS.clear()
    ps.compute_features(index, counted_mean_std, root, **kwargs)  # no names asked for: the cache is good as it is
    assert CALLS == []
    ps.compute_features(index, counted_mean_std, root, feature_names=["average", "spread"], **kwargs)
    assert sum(CALLS) == len(index) and json.loads(sidecar.read_text())["feature_names"] == ["average", "spread"]
    damages = (
        lambda: cache.write_bytes(b"not an array"),
        lambda: np.save(cache, first[:5]),  # a readable array, but not the one the sidecar describes
        lambda: sidecar.write_text("{"),
    )
    for damage in damages:
        damage()
        CALLS.clear()
        assert np.array_equal(ps.compute_features(index, counted_mean_std, root, **kwargs), first)
        assert sum(CALLS) == len(index)


def test_interrupted_cache_write_cannot_pair_a_new_matrix_with_an_old_key(tiny, tmp_path, monkeypatch):
    index, root, _ = tiny
    kwargs = dict(patch_size=P, n_jobs=1, cache_path=tmp_path / "features.npy")
    first = ps.compute_features(index, counted_mean_std, root, **kwargs)
    shuffled = index.sample(frac=1.0, random_state=9)
    with monkeypatch.context() as patch:  # the run dies after writing the matrix, before writing the sidecar
        patch.setattr(ps.json, "dumps", lambda *args, **kwargs: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            ps.compute_features(shuffled, counted_mean_std, root, **kwargs)
    CALLS.clear()
    assert np.array_equal(ps.compute_features(index, counted_mean_std, root, **kwargs), first)
    assert sum(CALLS) == len(index)


def test_materialize_pixels_round_trip(tiny, tmp_path):
    index, root, pixels = tiny
    part = index[index["split"] == "val"].sample(frac=1.0, random_state=5)
    out = tmp_path / "pixels" / "val.npy"
    mapped = ps.materialize_pixels(part, out, root, patch_size=P, n_jobs=1)
    assert isinstance(mapped, np.memmap) and not mapped.flags.writeable
    assert mapped.shape == (len(part), P, P) and mapped.dtype == np.uint8
    assert np.array_equal(mapped, pixels[part["patch_id"].to_numpy()])
    assert np.array_equal(np.load(out), mapped)
    assert sorted(os.listdir(out.parent)) == ["val.npy", "val.npy.json"]  # the temporary file was renamed, not left
    assert json.loads((out.parent / "val.npy.json").read_text()) == {"key": ps.rows_key(part, P), "n": len(part),
                                                                     "patch_size": P}


def test_materialize_pixels_reuses_a_file_that_holds_these_rows(tiny, tmp_path):
    index, root, pixels = tiny
    part, out, nowhere = index[index["split"] == "val"], tmp_path / "val.npy", tmp_path / "no_dataset_here"
    first = ps.materialize_pixels(part, out, root, patch_size=P, n_jobs=1)
    written = out.stat().st_mtime_ns
    again = ps.materialize_pixels(part, out, nowhere, patch_size=P, n_jobs=1)  # no image is read, so none is needed
    assert np.array_equal(again, first) and out.stat().st_mtime_ns == written and not again.flags.writeable

    # other rows, another order or another patch size: the file does not hold them, so the images are needed again
    for other in (index[index["split"] == "train"].head(len(part)), part.iloc[::-1]):
        with pytest.raises(FileNotFoundError):
            ps.materialize_pixels(other, out, nowhere, patch_size=P, n_jobs=1)
    reordered = ps.materialize_pixels(part.iloc[::-1], out, root, patch_size=P, n_jobs=1)
    assert np.array_equal(reordered, pixels[part["patch_id"].to_numpy()[::-1]])

    # a file without its sidecar, or with one that does not parse, is not trusted
    (tmp_path / "val.npy.json").write_text("{")
    with pytest.raises(FileNotFoundError):
        ps.materialize_pixels(part.iloc[::-1], out, nowhere, patch_size=P, n_jobs=1)


def test_materialize_pixels_makes_room_by_removing_a_file_of_other_rows(tiny, tmp_path, monkeypatch):
    index, root, pixels = tiny
    out = tmp_path / "pixels.npy"
    ps.materialize_pixels(index.head(10), out, root, patch_size=P, n_jobs=1)
    needed = 20 * P * P

    def disk_usage(path):  # room for the new file only once the old one is gone
        return SimpleNamespace(total=10**9, used=0, free=needed + 100 if not out.exists() else needed - 100)

    monkeypatch.setattr(ps.shutil, "disk_usage", disk_usage)
    mapped = ps.materialize_pixels(index.head(20), out, root, patch_size=P, n_jobs=1)
    assert np.array_equal(mapped, pixels[:20])


def test_materialize_pixels_that_fails_keeps_the_old_file_and_leaves_no_temporary_one(tiny, tmp_path):
    index, root, pixels = tiny
    out = tmp_path / "pixels.npy"
    ps.materialize_pixels(index.head(10), out, root, patch_size=P, n_jobs=1)
    with pytest.raises(ValueError, match="outside"):
        ps.materialize_pixels(index.head(20).assign(row=80), out, root, patch_size=P, n_jobs=1)
    assert sorted(os.listdir(tmp_path)) == ["pixels.npy", "pixels.npy.json"] and np.array_equal(np.load(out), pixels[:10])
    # the old file is still vouched for by its sidecar, so it is still reused
    assert np.array_equal(ps.materialize_pixels(index.head(10), out, tmp_path / "nowhere", patch_size=P, n_jobs=1),
                          pixels[:10])


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_failed_materialize_lets_go_of_the_map_before_it_removes_the_temporary_file(tiny, tmp_path, monkeypatch, n_jobs):
    """Windows can neither delete nor replace a file that is still mapped, so the map must be gone by then."""
    index, root, _ = tiny
    maps, open_at_unlink = [], []
    real_open, real_unlink = np.lib.format.open_memmap, type(tmp_path).unlink

    def open_memmap(*args, **kwargs):
        mapped = real_open(*args, **kwargs)
        maps.append(weakref.ref(mapped))
        return mapped

    def unlink(self, *args, **kwargs):
        if self.name.endswith(".tmp"):
            open_at_unlink.append(any(ref() is not None for ref in maps))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(ps.np.lib.format, "open_memmap", open_memmap)
    monkeypatch.setattr(type(tmp_path), "unlink", unlink)
    with pytest.raises(ValueError, match="outside"):
        ps.materialize_pixels(index.head(60).assign(row=80), tmp_path / "pixels.npy", root, patch_size=P, n_jobs=n_jobs)
    assert open_at_unlink == [False] and os.listdir(tmp_path) == []


def test_materialize_pixels_checks_the_free_disk_space_first(tiny, tmp_path, monkeypatch):
    index, root, _ = tiny
    monkeypatch.setattr(ps.shutil, "disk_usage", lambda path: SimpleNamespace(total=1000, used=990, free=10))
    with pytest.raises(OSError, match="free"):
        ps.materialize_pixels(index, tmp_path / "pixels.npy", root, patch_size=P, n_jobs=1)
    assert os.listdir(tmp_path) == []


def test_cap_per_image_keeps_every_hazard_patch_and_caps_the_rest(tiny):
    index = tiny[0]
    chosen = ps.cap_per_image(index, 2)
    assert (np.diff(chosen) > 0).all()  # sorted row positions, each once
    picked = index.iloc[chosen]
    assert (picked["label"] == HAZARD).sum() == (index["label"] == HAZARD).sum() > 0
    others = index[index["label"] != HAZARD].groupby("image_id").size()
    kept = picked[picked["label"] != HAZARD].groupby("image_id").size().reindex(others.index, fill_value=0)
    assert (kept == others.clip(upper=2)).all() and (others > 2).sum() > 10
    assert ps.cap_per_image(index, 0).tolist() == np.flatnonzero(index["label"] == HAZARD).tolist()
    assert ps.cap_per_image(index, 9).tolist() == list(range(len(index)))  # no image has more than 9 patches
    safe_kept = index.iloc[ps.cap_per_image(index, 1, keep_label=SAFE)]
    assert (safe_kept["label"] == SAFE).sum() == (index["label"] == SAFE).sum()
    assert safe_kept[safe_kept["label"] != SAFE].groupby("image_id").size().max() == 1


def test_cap_per_image_is_seeded_and_ignores_row_order(tiny):
    index = tiny[0]
    chosen = ps.cap_per_image(index, 2, seed=1)
    assert np.array_equal(chosen, ps.cap_per_image(index, 2, seed=1))
    assert not np.array_equal(chosen, ps.cap_per_image(index, 2, seed=2))
    patch_ids = set(index["patch_id"].iloc[chosen])
    shuffled = index.sample(frac=1.0, random_state=6)
    assert set(shuffled["patch_id"].iloc[ps.cap_per_image(shuffled, 2, seed=1)]) == patch_ids
    train = index[index["split"] == "train"]  # thinning one split agrees with thinning everything
    assert set(train["patch_id"].iloc[ps.cap_per_image(train, 2, seed=1)]) == patch_ids & set(train["patch_id"])


def test_cap_per_image_draws_uniformly():
    # One image of 10 non-hazard patches, 3 kept: over 300 seeds every patch should be kept about 90 times.
    index = pd.DataFrame({"patch_id": np.arange(10), "mission": "msl", "image_id": "a", "label": SAFE})
    hits = sum(np.bincount(ps.cap_per_image(index, 3, seed=seed), minlength=10) for seed in range(300))
    assert hits.sum() == 900 and 60 < hits.min() and hits.max() < 120


def test_cap_per_image_treats_the_same_file_name_in_two_missions_as_two_images():
    missions = ["msl"] * 6 + ["mer"] * 6
    index = pd.DataFrame({"patch_id": np.arange(12), "mission": missions, "image_id": "a", "label": SAFE})
    chosen = ps.cap_per_image(index, 2)
    assert len(chosen) == 4 and (chosen < 6).sum() == 2


def test_missing_image_file_is_reported_with_its_path(tiny):
    index, root, _ = tiny
    ghost = index.head(3).assign(image_id="NLB_000000000EDR_F0000000NCAM00000M1")
    path = root / "msl" / "ncam" / "images" / "edr" / "NLB_000000000EDR_F0000000NCAM00000M1.JPG"
    calls = (
        lambda: ps.read_image(path),
        lambda: ps.load_patches(ghost, root, patch_size=P),
        lambda: ps.iter_image_patches(ghost, root, patch_size=P),
        lambda: ps.compute_features(ghost, mean_std, root, patch_size=P),
    )
    for call in calls:
        with pytest.raises(FileNotFoundError) as error:
            call()
        assert str(path) in str(error.value) and "scripts/fetch_msl_ncam.py" in str(error.value)
    CALLS.clear()
    with pytest.raises(FileNotFoundError, match="1 of 2 image files"):
        ps.compute_features(pd.concat([index.head(1), ghost]), counted_mean_std, root, patch_size=P, n_jobs=1)
    assert CALLS == []  # noticed before the first image was processed


def test_patch_outside_its_image_is_an_error(tiny):
    index, root, _ = tiny
    for bad in (index.head(2).assign(row=80), index.head(2).assign(col=-1)):
        with pytest.raises(ValueError, match="outside"):
            ps.load_patches(bad, root, patch_size=P, n_jobs=1)
    with pytest.raises(ValueError, match="outside"):  # the miniature images are 96x96
        ps.load_patches(index.head(2), root, patch_size=128, n_jobs=1)


def test_load_patches_refuses_to_exceed_max_bytes(tiny):
    index, root, _ = tiny
    with pytest.raises(ValueError, match="max_bytes"):
        ps.load_patches(index, root, patch_size=P, max_bytes=len(index) * P * P - 1)
    assert len(ps.load_patches(index.head(3), root, patch_size=P, max_bytes=3 * P * P)) == 3


def test_read_image_gives_8_bit_grayscale_and_names_an_unreadable_file(tmp_path):
    gray = np.random.default_rng(0).integers(0, 256, (20, 30), dtype=np.uint8)
    Image.fromarray(gray).save(tmp_path / "gray.png")
    Image.fromarray(np.stack([gray] * 3, axis=-1)).save(tmp_path / "rgb.png")
    for name in ("gray.png", "rgb.png"):
        image = ps.read_image(tmp_path / name)
        assert image.dtype == np.uint8 and image.flags.writeable and np.array_equal(image, gray)
    Image.fromarray(np.tile(gray, (8, 8))).save(tmp_path / "whole.JPG", quality=95)
    whole = (tmp_path / "whole.JPG").read_bytes()
    (tmp_path / "cut.JPG").write_bytes(whole[: len(whole) // 2])
    (tmp_path / "junk.JPG").write_bytes(b"not an image")
    for name in ("cut.JPG", "junk.JPG"):
        with pytest.raises(OSError, match=name):
            ps.read_image(tmp_path / name)


def test_bad_arguments_are_rejected(tiny):
    index, root, _ = tiny
    with pytest.raises(ValueError, match="n_jobs"):
        ps.load_patches(index, root, patch_size=P, n_jobs=0)
    with pytest.raises(ValueError, match="missing columns"):
        ps.load_patches(index.drop(columns="row"), root, patch_size=P)
    with pytest.raises(ValueError, match="max_per_image"):
        ps.cap_per_image(index, -1)
    with pytest.raises(ValueError, match="feature_fn returned shape"):
        ps.compute_features(index, lambda patches: patches.mean(axis=(1, 2)), root, patch_size=P, n_jobs=1)
    with pytest.raises(ValueError, match="for one image"):  # as many features as the image has patches
        ps.compute_features(index, lambda patches: np.zeros((len(patches), len(patches))), root, patch_size=P, n_jobs=1)
    with pytest.raises(ValueError, match="feature_names"):
        ps.compute_features(index, mean_std, root, patch_size=P, n_jobs=1, feature_names=["only_one"])
    with pytest.raises(ValueError, match="patch_size"):
        ps.load_patches(index, root, patch_size=0)


def test_empty_index(tiny, tmp_path):
    index, root, _ = tiny
    empty = index.iloc[:0]
    assert ps.load_patches(empty, root, patch_size=P).shape == (0, P, P)
    assert list(ps.iter_image_patches(empty, root, patch_size=P)) == []
    assert ps.compute_features(empty, mean_std, root, patch_size=P, feature_names=["mean", "std"]).shape == (0, 2)
    assert ps.materialize_pixels(empty, tmp_path / "empty.npy", root, patch_size=P).shape == (0, P, P)
    assert len(ps.cap_per_image(empty)) == 0


def test_cache_key_changes_when_the_feature_code_is_edited(tiny, tmp_path, monkeypatch):
    """A cache built with older feature code must not be reused after the code changes."""
    index = tiny[0]
    module_file = tmp_path / "my_features.py"
    module_file.write_text("def f(patches):\n    return patches.reshape(len(patches), -1).mean(axis=1, keepdims=True)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib

    my_features = importlib.import_module("my_features")
    before = ps.cache_key(index, my_features.f, P)
    assert before == ps.cache_key(index, my_features.f, P)
    module_file.write_text(module_file.read_text().replace("mean", "max"))  # same name, different code
    assert ps.cache_key(index, my_features.f, P) != before


def test_cache_key_follows_the_images_and_the_tag(tiny):
    index = tiny[0]
    key = ps.cache_key(index, mean_std, P)
    assert key == ps.cache_key(index.copy(), mean_std, P) and len(key) == 64
    relabeled = index.assign(label=0)  # features do not depend on labels
    assert ps.cache_key(relabeled, mean_std, P) == key
    other_images = index.assign(image_id=index["image_id"].to_numpy()[::-1])  # same positions, other pictures
    assert ps.cache_key(other_images, mean_std, P) != key
    assert ps.cache_key(index.assign(mission="mer"), mean_std, P) != key
    assert ps.cache_key(index, mean_std, P, tag="weights-v2") != key
    assert ps.rows_key(index, P) != ps.rows_key(other_images, P) and ps.rows_key(index, P) != ps.rows_key(index, 64)


def test_a_function_the_key_cannot_follow_is_cached_only_with_a_tag(tiny, tmp_path):
    index, root, _ = tiny
    part = index.head(40)
    scale = 2.0

    def scaled(patches):  # a closure: its result changes with `scale`, its source file does not
        return mean_std(patches) * scale

    kwargs = dict(patch_size=P, n_jobs=1, cache_path=tmp_path / "features.npy")
    with pytest.raises(ValueError, match="captures variables.*cache_tag"):
        ps.compute_features(part, scaled, root, **kwargs)
    assert os.listdir(tmp_path) == []
    typed = types.FunctionType(mean_std.__code__, {**mean_std.__globals__, "__name__": "__main__"}, "typed_in_a_notebook")
    typed.__module__ = "__main__"
    typed.__code__ = typed.__code__.replace(co_filename="<ipython-input-1>")
    with pytest.raises(ValueError, match="has no source file"):
        ps.compute_features(part, typed, root, **kwargs)

    doubled = ps.compute_features(part, scaled, root, cache_tag="scale=2", **kwargs)
    assert np.allclose(doubled, 2 * ps.compute_features(part, mean_std, root, patch_size=P, n_jobs=1))
    assert np.array_equal(ps.compute_features(part, scaled, tmp_path / "nowhere", cache_tag="scale=2", **kwargs), doubled)
    scale = 3.0
    with pytest.raises(FileNotFoundError):  # another tag is another key: the images are needed again
        ps.compute_features(part, scaled, tmp_path / "nowhere", cache_tag="scale=3", **kwargs)
    assert np.allclose(ps.compute_features(part, scaled, root, cache_tag="scale=3", **kwargs), 1.5 * doubled)
    # without a cache nothing can go stale, so nothing is refused
    assert ps.compute_features(part, scaled, root, patch_size=P, n_jobs=1).shape == (40, 2)


def test_a_matrix_the_sidecar_does_not_vouch_for_is_recomputed(tiny, tmp_path):
    """Two runs with different feature code that finish together could leave one's matrix under the other's key."""
    index, root, _ = tiny
    part, cache = index.head(30), tmp_path / "features.npy"
    kwargs = dict(patch_size=P, n_jobs=1, cache_path=cache)
    right = ps.compute_features(part, mean_std, root, **kwargs)
    np.save(cache, right + 1.0)  # the matrix changes under an unchanged sidecar
    assert np.array_equal(ps.compute_features(part, mean_std, root, **kwargs), right)
    assert np.array_equal(np.load(cache), right)
    meta = json.loads((tmp_path / "features.npy.json").read_text())
    del meta["sha256"]  # a sidecar written before the checksum existed is not trusted either
    (tmp_path / "features.npy.json").write_text(json.dumps(meta))
    CALLS.clear()
    with pytest.raises(FileNotFoundError):
        ps.compute_features(part, mean_std, tmp_path / "nowhere", **kwargs)
