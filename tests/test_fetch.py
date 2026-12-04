"""The downloader is tested offline: a local zip stands in for the Zenodo archive."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "fetch_msl_ncam", Path(__file__).resolve().parents[1] / "scripts" / "fetch_msl_ncam.py"
)
fetch_msl_ncam = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_msl_ncam)

ROOT = fetch_msl_ncam.ARCHIVE_ROOT
FILES = {
    "info.md": b"dataset notes",
    "msl/ncam/labels/train/NLB_1EDR_A.png": b"train-label-A" * 500,
    "msl/ncam/labels/train/NLB_2EDR_B.png": b"train-label-B" * 500,
    "msl/ncam/labels/test/masked-gold-min3-100agree/NLB_3EDR_C_merged.png": b"test-label-C" * 300,
    "msl/ncam/images/edr/NLB_1EDR_A.JPG": bytes(range(256)) * 40,
    "msl/ncam/images/edr/NLB_2EDR_B.JPG": bytes(range(255, -1, -1)) * 40,
    "msl/ncam/images/edr/NLB_3EDR_C.JPG": b"\x07" * 9000,
    "msl/ncam/images/edr/NLB_9EDR_UNLABELED.JPG": b"\x09" * 9000,  # has no label: must not be fetched
    "msl/ncam/images/mxy/NLB_1MXY_A.png": b"rover-mask",
    "msl/mcam/images/other.JPG": b"mastcam is out of scope",
    "mer/labels/test/masked-gold-min3-100agree/1n1eff_merged.png": b"mer-label" * 100,
    "mer/images/test/1n1eff.JPG": b"mer-image" * 100,
    "mer/images/eff/1n2eff.JPG": b"mer training image, out of scope",
}


STORED = {"msl/ncam/labels/train/NLB_1EDR_A.png", "msl/ncam/images/edr/NLB_3EDR_C.JPG", "info.md"}


@pytest.fixture()
def archive(tmp_path):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in FILES.items():
            z.writestr(ROOT + name, data, compress_type=zipfile.ZIP_STORED if name in STORED else zipfile.ZIP_DEFLATED)
    return path


def local_reader(path):
    calls = []

    def read_range(start, end):
        calls.append((start, end))
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(end - start)

    return read_range, calls


def fetch_all(archive, dest, what):
    read_range, calls = local_reader(archive)
    size = archive.stat().st_size
    members = fetch_msl_ncam.read_table_of_contents(read_range, size)
    calls.clear()
    wanted = fetch_msl_ncam.select(members, what)
    errors = fetch_msl_ncam.fetch(read_range, size, members, wanted, dest, workers=2, log=lambda *_: None)
    return errors, wanted, calls


def fetched(dest):
    return {p.relative_to(dest / ROOT).as_posix(): p.read_bytes() for p in dest.rglob("*") if p.is_file()}


def test_default_selection_fetches_labels_and_labeled_images(archive, tmp_path):
    errors, wanted, _ = fetch_all(archive, tmp_path / "data", {"labels", "images"})
    assert errors == 0
    expected = {k: v for k, v in FILES.items() if "UNLABELED" not in k and "mxy" not in k and "mcam" not in k and "eff/" not in k}
    assert fetched(tmp_path / "data") == expected
    assert len(wanted) == len(expected)


def test_labels_only_and_masks(archive, tmp_path):
    fetch_all(archive, tmp_path / "labels", {"labels"})
    assert set(fetched(tmp_path / "labels")) == {k for k in FILES if "/labels/" in k or k == "info.md"}
    fetch_all(archive, tmp_path / "masks", {"masks"})
    assert set(fetched(tmp_path / "masks")) == {"msl/ncam/images/mxy/NLB_1MXY_A.png"}


def test_second_run_downloads_nothing_and_a_missing_file_is_refetched(archive, tmp_path):
    dest = tmp_path / "data"
    fetch_all(archive, dest, {"labels", "images"})
    errors, _, calls = fetch_all(archive, dest, {"labels", "images"})
    assert errors == 0 and calls == []
    victim = dest / ROOT / "msl/ncam/images/edr/NLB_2EDR_B.JPG"
    victim.unlink()
    errors, _, calls = fetch_all(archive, dest, {"labels", "images"})
    assert errors == 0 and len(calls) == 1 and victim.read_bytes() == FILES["msl/ncam/images/edr/NLB_2EDR_B.JPG"]


@pytest.mark.parametrize("victim", ["msl/ncam/labels/train/NLB_1EDR_A.png",  # stored
                                    "msl/ncam/labels/train/NLB_2EDR_B.png"])  # deflated
def test_corrupted_bytes_are_detected_and_the_file_is_not_written(archive, tmp_path, victim):
    read_range, _ = local_reader(archive)
    toc = fetch_msl_ncam.read_table_of_contents(read_range, archive.stat().st_size)
    member = next(m for m in toc if m["name"] == ROOT + victim)
    raw = bytearray(archive.read_bytes())
    raw[member["offset"] + 30 + len(member["name"]) + member["compressed"] // 2] ^= 0xFF
    archive.write_bytes(raw)
    errors, _, _ = fetch_all(archive, tmp_path / "data", {"labels"})
    assert errors >= 1
    assert not (tmp_path / "data" / ROOT / victim).exists()
    assert not list((tmp_path / "data").rglob("*.part"))


def test_segments_split_at_the_size_limit(monkeypatch):
    members = [{"name": f"f{i}", "offset": i * 100, "compressed": 90, "size": 90, "method": 0, "crc": 0} for i in range(10)]
    monkeypatch.setattr(fetch_msl_ncam, "MAX_SEGMENT", 350)
    monkeypatch.setattr(fetch_msl_ncam, "MERGE_GAP", 100)
    segments = fetch_msl_ncam.plan_segments(members, members, 1000)
    assert [(s, e, len(g)) for s, e, g in segments] == [(0, 300, 3), (300, 600, 3), (600, 900, 3), (900, 1000, 1)]
    sparse = [members[0], members[1], members[7]]  # a gap larger than MERGE_GAP starts a new request
    assert [(s, e) for s, e, _ in fetch_msl_ncam.plan_segments(sparse, members, 1000)] == [(0, 200), (700, 800)]


@pytest.mark.parametrize("name", ["/etc/passwd", "a/../../b", "a//b", "a\\b", "./a"])
def test_unsafe_archive_names_are_refused(tmp_path, name):
    with pytest.raises(OSError):
        fetch_msl_ncam.safe_destination(tmp_path, name)
