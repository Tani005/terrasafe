import json
import os
import random

import numpy as np
import pandas as pd
import pytest

import patch_index as pi
from labels import COUNT_COLUMNS, TIERS, tier_names
from patch_extraction import extract_patches, extract_patches_from_list
from sol_split import sol_aware_split


def as_set(frame, labels):
    return set(zip(frame["label_file"], frame["row"].astype(int), frame["col"].astype(int), tier_names(labels)))


def brute_force_counts(mask, patch_size, stride):
    out = []
    for r in range(0, mask.shape[0] - patch_size + 1, stride):
        for c in range(0, mask.shape[1] - patch_size + 1, stride):
            patch = mask[r : r + patch_size, c : c + patch_size]
            out.append((r, c, [(patch == k).sum() for k in range(4)]))
    return out


@pytest.mark.parametrize("shape, patch_size, stride", [((96, 96), 32, 32), ((100, 90), 32, 32), ((64, 80), 32, 16), ((70, 70), 24, 7)])
def test_patch_counts_matches_brute_force(shape, patch_size, stride):
    rng = np.random.default_rng(1)
    mask = rng.choice([0, 1, 2, 3, 255], size=shape).astype(np.uint8)
    rows, cols, counts = pi.patch_counts(mask, patch_size, stride)
    expected = brute_force_counts(mask, patch_size, stride)
    assert len(rows) == len(expected) > 0
    for r, c, n, (er, ec, en) in zip(rows, cols, counts, expected):
        assert (r, c, n.tolist()) == (er, ec, en)


def test_patch_counts_image_smaller_than_patch():
    rows, cols, counts = pi.patch_counts(np.zeros((10, 10), np.uint8), 32, 32)
    assert len(rows) == len(cols) == len(counts) == 0


def test_patch_counts_rejects_unknown_values_and_bad_shapes():
    mask = np.zeros((32, 32), np.uint8)
    mask[3, 3] = 7
    with pytest.raises(ValueError, match="unexpected label values"):
        pi.patch_counts(mask, 32, 32)
    with pytest.raises(ValueError):
        pi.patch_counts(np.zeros((32, 32, 3), np.uint8), 32, 32)


@pytest.mark.parametrize("stride, min_frac, threshold", [(32, 0.5, 0.2), (32, 0.9, 0.1), (16, 0.5, 0.3), (8, 0.25, 0.2)])
def test_index_matches_reference_extraction(tiny_data, stride, min_frac, threshold):
    """Same kept patches and same labels as patch_extraction, for several settings."""
    reference = extract_patches(str(tiny_data.train_dir), 32, stride, min_frac, threshold)
    files = sorted(f for f in os.listdir(tiny_data.train_dir) if f.endswith(".png"))
    frame = pi.index_label_files(tiny_data.train_dir, files, patch_size=32, stride=stride, min_labeled_frac=min_frac, n_jobs=1)
    labels = pi.relabel(frame, threshold)
    assert as_set(frame, labels) == set(reference)
    assert len(frame) == len(reference) > 50


def test_min_labeled_frac_zero_keeps_every_position(tiny_data):
    """With no drop rule every grid position is listed, including fully unlabeled ones."""
    files = sorted(f for f in os.listdir(tiny_data.train_dir) if f.endswith(".png"))
    frame = pi.index_label_files(tiny_data.train_dir, files, patch_size=32, stride=32, min_labeled_frac=0.0, n_jobs=1)
    assert len(frame) == len(files) * 9
    assert (frame[list(COUNT_COLUMNS)].sum(axis=1) == 0).any()
    with pytest.raises(ValueError, match="at least one labeled pixel"):
        pi.relabel(frame, 0.2)


def test_parallel_and_serial_indexing_agree(tiny_data):
    files = sorted(f for f in os.listdir(tiny_data.train_dir) if f.endswith(".png")) * 2  # > 64 jobs
    serial = pi.index_label_files(tiny_data.train_dir, files, patch_size=32, stride=32, n_jobs=1)
    parallel = pi.index_label_files(tiny_data.train_dir, files, patch_size=32, stride=32, n_jobs=2)
    pd.testing.assert_frame_equal(serial, parallel)


def test_parse_names():
    f = pi.parse_msl_name("NLB_451239481EDR_F0260000NCAM00207M1.png")
    assert f == {"eye": "L", "computer": "B", "sclk": 451239481, "site": 26, "drive": 0, "seq": "NCAM00207"}
    assert pi.parse_msl_name("NRA_397586934EDR_F0010008AUT_04096M1_merged.png")["eye"] == "R"
    assert pi.parse_mer_name("1n129697839eff0338p1931l0m1_16165_T0_merged.png") == {"rover": 1, "sclk": 129697839, "eye": "L"}
    for bad in ("hello.png", "1150ML0052000010501746E01_XXXX.png"):
        with pytest.raises(ValueError):
            pi.parse_msl_name(bad)
    assert pi.image_id_from_label("NLB_451239481EDR_F0260000NCAM00207M1.png") == "NLB_451239481EDR_F0260000NCAM00207M1"
    assert pi.image_id_from_label("NLB_451239481EDR_F0260000NCAM00207M1_merged.png") == "NLB_451239481EDR_F0260000NCAM00207M1"
    assert pi.image_id_from_label("1n129697839eff0338p1931l0m1_16165_T0_merged.png") == "1n129697839eff0338p1931l0m1"


def test_find_ncam_root_accepts_several_starting_points(tiny_data, monkeypatch):
    expected = tiny_data.root / "msl" / "ncam"
    for start in (tiny_data.root, tiny_data.root.parent, expected):
        assert pi.find_ncam_root(start) == expected
    monkeypatch.setenv("TERRASAFE_DATA", str(tiny_data.root))
    assert pi.find_ncam_root() == expected
    with pytest.raises(FileNotFoundError):
        pi.find_ncam_root(tiny_data.root / "mer")  # has labels/train, but no Curiosity masks in it


def test_windows_follow_sol_split_and_ignore_listing_order(tiny_data):
    files = [f for f in os.listdir(tiny_data.train_dir) if f.endswith(".png")]
    windows = pi.assign_windows(files, 10)
    assert sorted(np.bincount(list(windows.values())).tolist()) == [6] * 10
    shuffled = files[:]
    random.Random(3).shuffle(shuffled)
    assert pi.assign_windows(shuffled, 10) == windows
    # 7 windows over 60 images: the first 4 windows get the extra image
    assert np.bincount(list(pi.assign_windows(files, 7).values())).tolist() == [9, 9, 9, 9, 8, 8, 8]
    train, val = sol_aware_split(str(tiny_data.train_dir), n_windows=10)
    val_windows = set(pi.validation_windows(10))
    assert {f for f, w in windows.items() if w in val_windows} == set(val)
    assert {f for f, w in windows.items() if w not in val_windows} == set(train)


def test_stereo_pair_stays_in_one_window(tiny_index):
    _, images, _ = tiny_index
    pair = images[(images["split"] != "test") & (images["sclk"] == 400_030_000)]
    assert sorted(pair["eye"]) == ["L", "R"]
    assert pair["window"].nunique() == 1 and pair["split"].nunique() == 1


def test_folds_extend_the_validation_split():
    folds = pi.window_folds(40, 5)
    assert sorted(w for w, f in folds.items() if f == 0) == sorted(pi.validation_windows(40))
    assert sorted(pi.validation_windows(40)) == [3, 9, 10, 11, 24, 25, 30, 36]  # seed 42, as in sol_split
    assert np.bincount(list(folds.values())).tolist() == [8] * 5
    with pytest.raises(ValueError):
        pi.window_folds(40, 6)


def test_build_index_reproduces_the_reference_pipeline(tiny_data, tiny_index):
    index, images, manifest = tiny_index
    train, val = sol_aware_split(str(tiny_data.train_dir), n_windows=10)
    for split, files, folder in (("train", train, tiny_data.train_dir), ("val", val, tiny_data.train_dir)):
        reference = extract_patches_from_list(files, str(folder), patch_size=32, stride=32)
        rows = index[index["split"] == split]
        assert as_set(rows, rows["label"]) == set(reference)
        assert set(images.loc[images["split"] == split, "label_file"]) == set(files)
    rows = index[index["split"] == "test"]
    assert as_set(rows, rows["label"]) == set(extract_patches(str(tiny_data.test_dir), 32, 32))
    rows = index[index["split"] == "test_mer"]
    assert as_set(rows, rows["label"]) == set(extract_patches(str(tiny_data.mer_dir), 32, 32))
    assert set(rows["mission"]) == {"mer"} and set(rows["site"]) == {-1} and set(rows["window"]) == {-1}


def test_index_layout(tiny_index):
    index, images, manifest = tiny_index
    assert index["patch_id"].tolist() == list(range(len(index)))
    order = index.assign(s=index["split"].cat.codes)[["s", "image_id", "row", "col"]]
    assert order.equals(order.sort_values(["s", "image_id", "row", "col"]).reset_index(drop=True))
    assert not index.duplicated(["split", "label_file", "row", "col"]).any()
    assert (index[list(COUNT_COLUMNS)].sum(axis=1) >= 0.5 * 32 * 32).all()
    assert set(index.loc[index["split"].isin(["train", "val"]), "window"]) <= set(range(10))
    assert set(index.loc[index["split"] == "test", "window"]) == {-1}
    # every label image is listed, including the fully unlabeled one that yields no patch
    assert len(images) == 60 + 6 + 4
    empty = images[images["n_patches"] == 0]
    assert "NLB_400005000EDR_F0000002NCAM00005M1.png" in set(empty["label_file"])
    assert images["n_patches"].sum() == len(index)
    assert not (set(images.loc[images.split == "train", "label_file"]) & set(images.loc[images.split == "val", "label_file"]))


def test_manifest_counts(tiny_index):
    index, images, manifest = tiny_index
    assert manifest["params"]["patch_size"] == 32 and manifest["params"]["hazard_threshold"] == 0.2
    for split, entry in manifest["counts"].items():
        rows = index[index["split"] == split]
        assert entry["patches"] == len(rows) == sum(entry[t] for t in TIERS)
        assert entry["images"] == (images["split"] == split).sum()
    assert manifest["counts"]["train"]["hazard"] > 0


def test_relabel_only_moves_hazard_boundary(tiny_index):
    index, _, _ = tiny_index
    n10, n20, n30 = ((pi.relabel(index, t) == 2).sum() for t in (0.10, 0.20, 0.30))
    assert n10 >= n20 >= n30 > 0
    assert (pi.relabel(index, 0.20) == index["label"].to_numpy()).all()


def test_save_load_roundtrip(tiny_index, tiny_artifacts):
    index, images, manifest = tiny_index
    loaded, loaded_images, loaded_manifest = pi.load_index(tiny_artifacts)
    pd.testing.assert_frame_equal(loaded, index, check_dtype=False, check_categorical=False)
    assert loaded_manifest == manifest
    assert loaded_images["label_file"].tolist() == images["label_file"].tolist()
    assert json.loads((tiny_artifacts / "manifest.json").read_text())["fingerprint"] == pi.fingerprint(index)
    val, _, _ = pi.load_index(tiny_artifacts, split="val")
    assert len(val) == manifest["counts"]["val"]["patches"] and set(val["split"]) == {"val"}
    with pytest.raises(ValueError):
        pi.load_index(tiny_artifacts, split="holdout")


@pytest.mark.parametrize("column", ["n_soil", "label", "row", "window", "site", "drive", "sclk", "patch_id",
                                    "image_id", "mission", "eye", "split"])
def test_load_detects_a_modified_index(tiny_index, tmp_path, column):
    index, images, manifest = tiny_index
    tampered = index.copy()
    tampered["split"] = tampered["split"].astype(str)
    value = tampered.loc[0, column]
    tampered.loc[0, column] = {"image_id": "other", "mission": "mer", "eye": "R", "split": "val"}.get(column, value) \
        if isinstance(value, str) else value + 1
    assert tampered.loc[0, column] != value
    pi.save_index(tampered, images, manifest, tmp_path)
    with pytest.raises(ValueError, match="fingerprint|checksum"):
        pi.load_index(tmp_path)


def test_load_detects_a_modified_image_table_and_reads_old_manifests(tiny_index, tmp_path):
    index, images, manifest = tiny_index
    moved = images.copy()
    moved.loc[0, "window"] += 1
    pi.save_index(index, moved, manifest, tmp_path / "tampered")
    with pytest.raises(ValueError, match="images table"):
        pi.load_index(tmp_path / "tampered")
    older = {k: v for k, v in manifest.items() if k != "checksums"}  # written before checksums existed
    pi.save_index(index, images, older, tmp_path / "older")
    assert len(pi.load_index(tmp_path / "older")[0]) == len(index)


def test_stride_defaults_to_the_patch_size(tiny_data):
    index, _, manifest = pi.build_index(tiny_data.root, patch_size=16, n_windows=10, n_jobs=1)
    assert manifest["params"]["stride"] == 16
    assert set(index["row"]) <= set(range(0, 96, 16)) and index["row"].max() == 80
    assert index["window"].dtype == np.int16 and index["row"].dtype == np.int32


def test_stereo_pair_on_a_window_boundary(tiny_data, monkeypatch, recwarn):
    """With 45 or more windows the fixture's stereo pair straddles a boundary.

    sol_split then orders the pair by directory listing. Listed left-eye first it
    agrees with assign_windows, and a pair that lands in two splits is reported;
    listed right-eye first the two disagree and build_index says why.
    """
    import sol_split

    names = sorted(f for f in os.listdir(tiny_data.train_dir) if f.endswith(".png"))
    real_listdir, train_dir = os.listdir, str(tiny_data.train_dir)

    def build_with(listing, n_windows):
        monkeypatch.setattr(sol_split.os, "listdir",
                            lambda path: listing if str(path) == train_dir else real_listdir(path))
        return pi.build_index(tiny_data.root, n_windows=n_windows, patch_size=32, n_jobs=1, include_mer=False)

    split_pairs, errors = 0, []
    for n_windows in range(45, 61):
        _, images, _ = build_with(names, n_windows)  # left eye listed first: never an error
        pair = images[(images["split"] != "test") & (images["sclk"] == 400_030_000)]
        assert pair["window"].nunique() == 2
        split_pairs += pair["split"].nunique() == 2
        try:
            build_with(names[::-1], n_windows)
        except RuntimeError as error:
            errors.append(str(error))
    assert split_pairs > 0 and len(errors) == split_pairs  # the listing only matters when the pair is split
    assert all("stereo pair" in message for message in errors)
    assert sum("stereo pair" in str(w.message) for w in recwarn.list) >= split_pairs


def test_at_seen_position(tiny_index):
    index, images, _ = tiny_index
    train, val = images[images.split == "train"], images[images.split == "val"]
    flagged = pi.at_seen_position(val, train)
    positions = set(zip(train.site, train.drive))
    assert flagged.tolist() == [(s, d) in positions for s, d in zip(val.site, val.drive)]
    assert flagged.any() and not flagged.all()  # 4 images per stop, 6 per window: some stops straddle
    mer = images[images.split == "test_mer"]
    assert not pi.at_seen_position(mer, mer).any()


def test_expert_test_rows_pool_only_mer_hazard(tiny_index):
    index, _, manifest = tiny_index
    counts = manifest["counts"]
    pooled = pi.expert_test_rows(index)
    assert len(pooled) == counts["test"]["patches"] + counts["test_mer"]["hazard"]
    mer = pooled[pooled["mission"] == "mer"]
    assert len(mer) == counts["test_mer"]["hazard"] > 0 and set(mer["label"]) == {2}
    assert set(pooled.loc[pooled["mission"] == "msl", "split"]) == {"test"}
    assert len(pi.expert_test_rows(index, pool_mer_hazard=False)) == counts["test"]["patches"]


def test_bootstrap_groups_are_windows_and_fall_back_to_images(tiny_index):
    index = tiny_index[0]
    groups = pi.bootstrap_groups(index)
    in_cv = index["split"].isin(["train", "val"]).to_numpy()
    assert (groups[in_cv] == index["window"].to_numpy()[in_cv]).all() and (groups[~in_cv] < 0).all()
    test_rows = index[~in_cv]
    by_image = pd.Series(groups[~in_cv]).groupby(test_rows["image_id"].to_numpy()).nunique()
    assert (by_image == 1).all() and len(np.unique(groups[~in_cv])) == test_rows["image_id"].nunique()


def test_fold_ids_follow_the_windows(tiny_index):
    index = tiny_index[0]
    fold = pi.fold_ids(index, 5)
    in_cv = index["split"].isin(["train", "val"]).to_numpy()
    assert ((fold >= 0) == in_cv).all() and set(fold[in_cv]) == set(range(5))
    assert ((fold == 0) == (index["split"] == "val").to_numpy()).all()  # fold 0 is the validation split
    by_window = pd.Series(fold[in_cv]).groupby(index["window"].to_numpy()[in_cv]).nunique()
    assert (by_window == 1).all()  # a window is never split across folds
    with pytest.raises(ValueError, match="no train or val rows"):
        pi.fold_ids(index[~in_cv])
    with pytest.raises(ValueError, match="time windows"):
        pi.fold_ids(index[index["window"] != 4])
    with pytest.raises(ValueError, match="divide"):
        pi.fold_ids(index, 3)  # 10 windows
