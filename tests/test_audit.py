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
    assert (options["hazard_patches_at_0.10"] >= options["hazard_patches_at_0.30"]).all()
    assert ((options["labeled_pixel_share"] > 0) & (options["labeled_pixel_share"] < 1)).all()


def test_label_rule_summary(tiny_index):
    index, _, manifest = tiny_index
    rule = audit.label_rule_summary(index)
    assert rule["patches"] == manifest["counts"]["train"]["patches"] + manifest["counts"]["val"]["patches"]
    assert rule["patches_without_big_rock"] + sum(rule["big_rock_fraction_histogram"].values()) == rule["patches"]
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
        "split_boundaries.csv", "shared_positions.json", "hazard_per_window.csv", "test_set_options.csv", "label_rule.json"}
    rule = json.loads((tmp_path / "label_rule.json").read_text())
    assert rule["train_pixel_shares"]["images"] == 60
