import importlib.util
import json
from pathlib import Path

import patch_index as pi
from labels import HAZARD

spec = importlib.util.spec_from_file_location(
    "audit_dataset", Path(__file__).resolve().parents[1] / "scripts" / "audit_dataset.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_boundary_table(tiny_index):
    _, images, _ = tiny_index
    table = audit.boundary_table(images)
    assert table["window"].tolist() == list(range(9))  # 10 windows -> 9 boundaries
    val = set(pi.validation_windows(10))
    expected = [(w in val) != (w + 1 in val) for w in range(9)]
    assert table["separates_train_and_val"].tolist() == expected and any(expected)
    # images are 1000 s apart in the fixture, except the stereo pair that shares a timestamp
    assert set(table["gap_seconds"]) <= {1000, 2000}
    # 4 images per rover stop and 6 per window: every other boundary cuts through a stop
    assert table["same_position"].any() and not table["same_position"].all()
    assert not table["same_sequence"].any()  # every fixture image has its own sequence id


def test_split_integrity(tiny_index):
    _, images, _ = tiny_index
    assert audit.split_integrity(images) == {
        "images_in_both_train_and_val": 0,
        "test_images_also_in_train_or_val": 0,
        "stereo_pairs": 1,
        "stereo_pairs_split_between_train_and_val": 0,
        "stereo_pairs_split_between_windows": 0,
    }
    moved = images.copy()
    right_eye = (moved["eye"] == "R") & (moved["split"] != "test")
    moved.loc[right_eye, "split"] = "val" if moved.loc[right_eye, "split"].iloc[0] == "train" else "train"
    assert audit.split_integrity(moved)["stereo_pairs_split_between_train_and_val"] == 1


def test_cv_shared_positions(tiny_index):
    index, images, manifest = tiny_index
    table = audit.cv_shared_positions(index, images, n_folds=5)
    counts = manifest["counts"]
    assert table["fold"].tolist() == [0, 1, 2, 3, 4] and table["calibration_fold"].tolist() == [1, 2, 3, 4, 0]
    assert table["images"].sum() == 60
    assert table["hazard_patches"].sum() == counts["train"]["hazard"] + counts["val"]["hazard"]
    assert table.loc[0, "hazard_patches"] == counts["val"]["hazard"]  # fold 0 is the validation split
    assert (table["images_seen_by_fit"] <= table["images_seen_by_fit_or_calibration"]).all()
    assert (table["images_seen_by_fit_or_calibration"] <= table["images"]).all()
    assert table["images_seen_by_fit_or_calibration"].sum() > 0
    # fold 0 against all other folds is the validation-versus-training comparison
    val_vs_train = audit.shared_position_summary(index, images, "val", ("train",))
    assert table.loc[0, "images_seen_by_fit_or_calibration"] == val_vs_train["images_at_seen_position"]
    assert table.loc[0, "hazard_patches_seen_by_fit_or_calibration"] == val_vs_train["hazard_patches_at_seen_position"]


def test_hazard_concentration(tiny_index):
    index, _, manifest = tiny_index
    summary = audit.hazard_concentration(index, n_draws=200)
    both, val = summary["train_and_val"], summary["val"]
    assert both["hazard_patches"] == manifest["counts"]["train"]["hazard"] + manifest["counts"]["val"]["hazard"]
    assert val["hazard_patches"] == manifest["counts"]["val"]["hazard"]
    assert 0 < both["stops_with_hazard"] <= both["images_with_hazard"] <= both["hazard_patches"]
    assert both["stops_with_hazard"] <= both["stops"] and both["windows_with_hazard"] <= 10
    assert 0 <= summary["random_validation_draws"]["share_of_draws_with_at_most_the_actual_count"] <= 1
    assert audit.hazard_concentration(index, n_draws=200) == summary  # seeded
    json.dumps(summary)


def test_duplicate_images(tiny_index, tmp_path):
    _, images, _ = tiny_index
    a, b, c = images["image_id"].iloc[:3]
    members = [
        {"name": f"root/msl/ncam/images/edr/{a}.JPG", "crc": 1, "size": 10},
        {"name": f"root/msl/ncam/images/edr/{b}.JPG", "crc": 1, "size": 10},  # same bytes as a
        {"name": f"root/msl/ncam/images/edr/{c}.JPG", "crc": 1, "size": 11},  # same CRC, other size
        {"name": f"root/mer/images/eff/{c}.JPG", "crc": 1, "size": 11},  # the same image stored twice is not a pair
        {"name": "root/msl/ncam/images/edr/UNLABELED.JPG", "crc": 1, "size": 10},
        {"name": f"root/msl/ncam/labels/train/{a}.png", "crc": 1, "size": 10},
    ]
    cache = tmp_path / "toc.json"
    cache.write_text(json.dumps({"size": 0, "members": members}))
    assert audit.duplicate_images(cache, images) == [sorted([a, b])]
    assert audit.duplicate_images(tmp_path / "missing.json", images) is None


def test_nearest_gap():
    assert audit.nearest_gap([5, 100, 1000], [0, 90, 400]).tolist() == [5, 10, 600]


def test_shared_position_summary_agrees_with_at_seen_position(tiny_index):
    index, images, _ = tiny_index
    summary = audit.shared_position_summary(index, images, "val", ("train",))
    val_images, train_images = images[images.split == "val"], images[images.split == "train"]
    val_patches = index[index.split == "val"]
    assert summary["images"] == len(val_images) and summary["patches"] == len(val_patches)
    assert summary["images_at_seen_position"] == pi.at_seen_position(val_images, train_images).sum() > 0
    flagged = pi.at_seen_position(val_patches, train_images)
    assert summary["patches_at_seen_position"] == flagged.sum()
    assert summary["hazard_patches_at_seen_position"] == (flagged & (val_patches.label == HAZARD).to_numpy()).sum()
    assert summary["images_within_10_minutes"] <= summary["images_within_1_hour"] <= summary["images_within_1_sol"]
    json.dumps(summary)


def test_hazard_per_window_adds_up(tiny_index):
    index, images, manifest = tiny_index
    table = audit.hazard_per_window(index, images)
    counts = manifest["counts"]
    assert len(table) == 10 and table["images"].sum() == 60
    assert table["patches"].sum() == counts["train"]["patches"] + counts["val"]["patches"]
    assert table["hazard_patches"].sum() == counts["train"]["hazard"] + counts["val"]["hazard"]
    assert set(table.loc[table["fold"] == 0, "window"]) == set(pi.validation_windows(10))
    assert set(table.loc[table["split"] == "val", "window"]) == set(pi.validation_windows(10))


def test_test_set_options_matches_the_index(tiny_data, tiny_index):
    _, _, manifest = tiny_index
    options = audit.test_set_options(tiny_data.root, patch_size=32, n_jobs=1)
    assert options["source"].tolist() == ["Curiosity", "MER"] and options["variant"].tolist() == ["min3", "min3"]
    by_source = options.set_index("source")
    assert by_source.loc["Curiosity", "kept_patches"] == manifest["counts"]["test"]["patches"]
    assert by_source.loc["Curiosity", "hazard_patches_at_0.20"] == manifest["counts"]["test"]["hazard"]
    assert by_source.loc["MER", "hazard_patches_at_0.20"] == manifest["counts"]["test_mer"]["hazard"]
    assert (options["images_with_hazard_patches"] <= options["images_with_big_rock"]).all()
    assert (options["images_with_hazard_patches"] <= options["hazard_patches_at_0.20"]).all()
    assert (options["big_rock_pixels"] <= options["labeled_pixels"]).all()
    assert (options["hazard_patches_at_0.10"] >= options["hazard_patches_at_0.30"]).all()
    assert ((options["labeled_pixel_share"] > 0) & (options["labeled_pixel_share"] < 1)).all()


def test_label_rule_summary(tiny_index):
    index, _, manifest = tiny_index
    rule = audit.label_rule_summary(index)
    assert rule["patches"] == manifest["counts"]["train"]["patches"] + manifest["counts"]["val"]["patches"]
    assert rule["patches_without_big_rock"] + sum(rule["big_rock_fraction_histogram"].values()) == rule["patches"]
    assert rule["hazard_patches"] == manifest["counts"]["train"]["hazard"] + manifest["counts"]["val"]["hazard"]
    assert rule["hazard_patches_by_plain_majority_vote"] + rule["hazard_patches_added_by_the_rule"] == rule["hazard_patches"]
    histogram = rule["big_rock_fraction_histogram"]
    assert rule["patches_with_big_rock_below_the_rule"] == sum(histogram[k] for k in ("0.00-0.05", "0.05-0.10", "0.10-0.20"))
    stricter = audit.label_rule_summary(index, reference=0.30)
    assert stricter["hazard_patches"] <= rule["hazard_patches"]
    assert stricter["hazard_patches_by_plain_majority_vote"] == rule["hazard_patches_by_plain_majority_vote"]
    at_020 = rule["tier_counts_by_threshold"]["0.20"]
    assert {s: at_020[s]["hazard"] for s in at_020} == {s: c["hazard"] for s, c in manifest["counts"].items()}
    hazards = [sum(v["hazard"] for v in rule["tier_counts_by_threshold"][t].values()) for t in ("0.10", "0.20", "0.30")]
    assert hazards == sorted(hazards, reverse=True)
    json.dumps(rule)


def test_pixel_shares(tiny_data):
    shares = audit.pixel_shares(tiny_data.train_dir, n_jobs=1)
    assert shares["images"] == 60 and shares["fully_unlabeled_images"] == 1
    assert abs(sum(shares[k] for k in ("soil", "bedrock", "sand", "big_rock", "unlabeled")) - 1) < 1e-12
    assert abs(sum(shares["of_labeled"].values()) - 1) < 1e-12


def test_main_writes_every_table(tiny_data, tiny_artifacts, tmp_path):
    assert audit.main(["--artifacts", str(tiny_artifacts), "--data", str(tiny_data.root), "--out", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "split_integrity.json", "split_boundaries.csv", "shared_positions.json", "cv_shared_positions.csv",
        "hazard_per_window.csv", "hazard_concentration.json", "test_set_options.csv", "label_rule.json"}
    rule = json.loads((tmp_path / "label_rule.json").read_text())
    assert rule["train_pixel_shares"]["images"] == 60
