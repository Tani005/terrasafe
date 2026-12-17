"""The downloader is tested offline: a local zip stands in for the Zenodo archive.

The first half reads the zip straight from disk through a range reader. The
second half serves it with ``http.server`` on 127.0.0.1, with ``time.sleep``
patched out, so the HTTP layer, the cache and ``main()`` run for real.
"""
import contextlib
import errno
import http.client
import http.server
import importlib.util
import itertools
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import tracemalloc
import types
import zipfile
import zlib
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_msl_ncam.py"
spec = importlib.util.spec_from_file_location("fetch_msl_ncam", SCRIPT)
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
    "TODO.md": b"more dataset notes" * 20,  # a wanted file comes last, as in the real archive
}
STORED = {"msl/ncam/labels/train/NLB_1EDR_A.png", "msl/ncam/images/edr/NLB_3EDR_C.JPG", "info.md"}
DEFAULT = {k: v for k, v in FILES.items()  # what a run without --what must leave on disk
           if "UNLABELED" not in k and "mxy" not in k and "mcam" not in k and "eff/" not in k}
ctrl_c = pytest.mark.skipif(
    sys.platform == "win32" or signal.getsignal(signal.SIGINT) is not signal.default_int_handler,
    reason="needs SIGINT to reach Python as KeyboardInterrupt",
)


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


def opened(archive, what):
    """A local reader for the archive, its list of calls, the table of contents and the selection."""
    read_range, calls = local_reader(archive)
    toc = fetch_msl_ncam.read_table_of_contents(read_range, archive.stat().st_size)
    calls.clear()
    return read_range, calls, toc, fetch_msl_ncam.select(toc["members"], what)


def fetch_all(archive, dest, what, **options):
    read_range, calls, toc, wanted = opened(archive, what)
    options.setdefault("log", lambda *_: None)
    missing = fetch_msl_ncam.fetch(read_range, toc["start_dir"], toc["members"], wanted, dest, workers=2, **options)
    return missing, wanted, calls


def fetched(dest):
    return {p.relative_to(dest / ROOT).as_posix(): p.read_bytes() for p in (dest / ROOT).rglob("*") if p.is_file()}


def test_default_selection_fetches_labels_and_labeled_images(archive, tmp_path):
    missing, wanted, _ = fetch_all(archive, tmp_path / "data", {"labels", "images"})
    assert missing == 0
    assert fetched(tmp_path / "data") == DEFAULT
    assert len(wanted) == len(DEFAULT)


def test_labels_only_and_masks(archive, tmp_path):
    fetch_all(archive, tmp_path / "labels", {"labels"})
    assert set(fetched(tmp_path / "labels")) == {k for k in FILES if "/labels/" in k or k.endswith(".md")}
    fetch_all(archive, tmp_path / "masks", {"masks"})
    assert set(fetched(tmp_path / "masks")) == {"msl/ncam/images/mxy/NLB_1MXY_A.png"}


def test_second_run_downloads_nothing_and_a_missing_or_shortened_file_is_refetched(archive, tmp_path):
    dest = tmp_path / "data"
    fetch_all(archive, dest, {"labels", "images"})
    missing, _, calls = fetch_all(archive, dest, {"labels", "images"})
    assert missing == 0 and calls == []
    victim = dest / ROOT / "msl/ncam/images/edr/NLB_2EDR_B.JPG"
    for damage in (victim.unlink, lambda: victim.write_bytes(b"cut short")):
        damage()
        missing, _, calls = fetch_all(archive, dest, {"labels", "images"})
        assert missing == 0 and len(calls) == 1 and victim.read_bytes() == FILES["msl/ncam/images/edr/NLB_2EDR_B.JPG"]


@pytest.mark.parametrize("victim", ["msl/ncam/labels/train/NLB_1EDR_A.png",  # stored
                                    "msl/ncam/labels/train/NLB_2EDR_B.png"])  # deflated
def test_a_corrupted_member_is_not_written_and_its_neighbours_are(archive, tmp_path, victim):
    _, _, toc, _ = opened(archive, {"labels"})
    member = next(m for m in toc["members"] if m["name"] == ROOT + victim)
    raw = bytearray(archive.read_bytes())
    raw[member["offset"] + 30 + len(member["name"]) + member["compressed"] // 2] ^= 0xFF
    archive.write_bytes(raw)
    missing, wanted, calls = fetch_all(archive, tmp_path / "data", {"labels"})
    assert missing == 1 and len(calls) == 1  # one request held every label, the bad one included
    assert set(fetched(tmp_path / "data")) == {m["name"][len(ROOT):] for m in wanted} - {victim}
    assert not list((tmp_path / "data").rglob("*.part"))


def test_an_entry_whose_name_is_not_valid_utf8_fails_like_any_bad_member(archive):
    _, _, toc, _ = opened(archive, {"labels"})
    member = toc["members"][0]
    raw = bytearray(archive.read_bytes())
    struct.pack_into("<H", raw, member["offset"] + 6, 0x800)  # the flag that says the name is UTF-8
    raw[member["offset"] + 30] = 0xFF  # which it now is not
    with pytest.raises(OSError, match="expected"):
        fetch_msl_ncam.carve(memoryview(raw), 0, member)


def test_segments_split_at_the_size_limit(monkeypatch):
    members = [{"name": f"f{i}", "offset": i * 100, "compressed": 90, "size": 90, "method": 0, "crc": 0} for i in range(10)]
    monkeypatch.setattr(fetch_msl_ncam, "MAX_SEGMENT", 350)
    monkeypatch.setattr(fetch_msl_ncam, "MERGE_GAP", 100)
    segments = fetch_msl_ncam.plan_segments(members, members, 1000)
    assert [(s, e, len(g)) for s, e, g in segments] == [(0, 300, 3), (300, 600, 3), (600, 900, 3), (900, 1000, 1)]
    sparse = [members[0], members[1], members[7]]  # a gap larger than MERGE_GAP starts a new request
    assert [(s, e) for s, e, _ in fetch_msl_ncam.plan_segments(sparse, members, 1000)] == [(0, 200), (700, 800)]


def test_the_last_member_ends_where_the_table_of_contents_starts(archive):
    read_range, _, toc, wanted = opened(archive, {"labels"})
    assert archive.read_bytes()[toc["start_dir"] :].startswith(b"PK\x01\x02")  # a central directory entry
    *_, (_, end, group) = fetch_msl_ncam.plan_segments(wanted, toc["members"], toc["start_dir"])
    assert group[-1]["name"] == ROOT + "TODO.md" and end == toc["start_dir"] < archive.stat().st_size


@pytest.mark.parametrize("name", ["/etc/passwd", "a/../../b", "a//b", "a\\b", "./a"])
def test_unsafe_archive_names_are_refused(tmp_path, name):
    with pytest.raises(OSError):
        fetch_msl_ncam.safe_destination(tmp_path, name)


@pytest.mark.parametrize("first, second", [("d/Label.png", "d/label.png"),  # case
                                           ("d/caf\u00e9.png", "d/cafe\u0301.png"),  # composed and decomposed
                                           ("d/x.png", "d/x.png.part")])  # the temporary name of the first
def test_names_that_would_share_a_file_are_refused(tmp_path, first, second):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(ROOT + "msl/ncam/labels/" + first, b"one")
        z.writestr(ROOT + "msl/ncam/labels/" + second, b"two")
    with pytest.raises(OSError, match="same file"):
        fetch_all(path, tmp_path / "data", {"labels"})
    assert fetched(tmp_path / "data") == {}


def test_a_folder_that_leads_out_of_the_destination_is_refused(archive, tmp_path):
    dest, elsewhere = tmp_path / "data", tmp_path / "elsewhere"
    (dest / ROOT).mkdir(parents=True)
    elsewhere.mkdir()
    (dest / ROOT / "msl").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(OSError, match="outside"):
        fetch_all(archive, dest, {"labels"})
    assert not list(elsewhere.iterdir())


def test_inflation_stops_at_the_stated_size():
    name = ROOT + "bomb.png"
    stream = zlib.compressobj(1, zlib.DEFLATED, -15)
    raw = stream.compress(bytes(32 << 20)) + stream.flush()  # 32 MB of zeros in a member that claims 100 bytes
    header = struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, 8, 0, 0, 0, len(raw), 100, len(name), 0) + name.encode()
    member = {"name": name, "offset": 0, "compressed": len(raw), "size": 100, "method": 8, "crc": 0}
    tracemalloc.start()
    try:
        with pytest.raises(OSError):
            fetch_msl_ncam.carve(memoryview(header + raw), 0, member)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20


def test_a_range_that_raises_anything_is_counted_and_the_others_still_arrive(archive, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_msl_ncam, "MAX_SEGMENT", 1)  # every file in a request of its own
    read_range, _, toc, wanted = opened(archive, {"labels", "images"})

    def reader(start, end):
        if start == wanted[3]["offset"]:
            raise http.client.IncompleteRead(b"")  # not an OSError
        return read_range(start, end)

    lines = []
    missing = fetch_msl_ncam.fetch(reader, toc["start_dir"], toc["members"], wanted, tmp_path / "data",
                                   log=lines.append)
    assert missing == 1 and len(fetched(tmp_path / "data")) == len(wanted) - 1
    assert [line for line in lines if "failed" in line and "IncompleteRead" in line]


def test_no_download_starts_without_room_for_it(archive, tmp_path, monkeypatch):
    read_range, calls, toc, wanted = opened(archive, {"labels", "images"})
    monkeypatch.setattr(fetch_msl_ncam.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=1000))
    with pytest.raises(OSError, match="not enough disk space"):
        fetch_msl_ncam.fetch(read_range, toc["start_dir"], toc["members"], wanted, tmp_path / "data")
    assert calls == [] and fetched(tmp_path / "data") == {}


def failing_write(reason):
    """A stand-in for ``Path.write_bytes`` that gets ten bytes out and then fails with the given errno."""

    def write_bytes(path, data):
        with open(path, "wb") as partial:
            partial.write(data[:10])
        raise OSError(reason, os.strerror(reason))

    return write_bytes


@pytest.mark.parametrize("reason", [errno.ENOSPC, errno.EACCES])  # a full disk, a folder we may not write to
def test_an_unwritable_disk_stops_the_run_and_leaves_no_partial_file(archive, tmp_path, monkeypatch, reason):
    monkeypatch.setattr(fetch_msl_ncam, "MAX_SEGMENT", 1)  # every file in a request of its own
    monkeypatch.setattr(Path, "write_bytes", failing_write(reason))
    lines = []
    missing, wanted, calls = fetch_all(archive, tmp_path / "data", {"labels", "images"}, log=lines.append)
    assert missing == len(wanted) and len(calls) <= 2 < len(wanted)  # one per worker, then no more requests
    assert [line for line in lines if line.startswith("stopping")] and not list((tmp_path / "data").rglob("*.part"))


@ctrl_c
def test_an_interrupt_stops_the_download(archive, tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_msl_ncam, "MAX_SEGMENT", 1)  # every file in a request of its own
    read_range, calls, toc, wanted = opened(archive, {"labels", "images"})
    stop, once, workers = threading.Event(), threading.Lock(), set()

    def reader(start, end):
        workers.add(threading.current_thread())
        if once.acquire(blocking=False):  # the first request presses Ctrl-C
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        stop.wait(10)  # every request is held until fetch() has reacted
        return read_range(start, end)

    with pytest.raises(KeyboardInterrupt):
        fetch_msl_ncam.fetch(reader, toc["start_dir"], toc["members"], wanted, tmp_path / "data",
                             workers=2, stop=stop, log=lambda *_: None)
    assert stop.is_set()
    for worker in workers:
        worker.join(10)
    assert 1 <= len(calls) <= 2 < len(wanted)  # the requests in flight, and none of the queued ones
    assert fetched(tmp_path / "data") == {}  # what was in flight is dropped, not written


class Server(http.server.ThreadingHTTPServer):
    """An archive served on 127.0.0.1 with Range support.

    ``faults`` is consumed one entry per request, HEAD or GET: a status to
    answer with, "cut" to send half the body, "stall" to send half and then
    hang, "garbage" to answer with something that is not HTTP, "whole" to
    ignore the Range header, or None to behave. ``gets`` lists the byte ranges
    asked for.
    """

    def __init__(self, body):
        super().__init__(("127.0.0.1", 0), Handler)
        self.body, self.faults, self.gets, self.retry_after = body, iter(()), [], "7"
        self.stalled, self.released = threading.Event(), threading.Event()
        self.url = f"http://127.0.0.1:{self.server_address[1]}/archive.zip"
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        start, end = 0, len(server.body)
        if self.command == "GET":
            first, last = self.headers["Range"].split("=")[1].split("-")
            start, end = int(first), int(last) + 1
            server.gets.append((start, end))
        fault = next(server.faults, None)
        if fault == "garbage":
            self.wfile.write(b"this is not HTTP\r\n\r\n")
            return
        if isinstance(fault, int):
            self.send_response(fault)
            self.send_header("Retry-After", server.retry_after)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if fault == "whole":
            start, end = 0, len(server.body)
        self.send_response(200 if fault == "whole" or self.command == "HEAD" else 206)
        self.send_header("Content-Length", str(end - start))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(server.body[start : (start + end) // 2 if fault in ("cut", "stall") else end])
        if fault == "stall":
            self.wfile.flush()
            server.stalled.set()
            server.released.wait(30)

    do_HEAD = do_GET


@contextlib.contextmanager
def serving(body):
    server = Server(body)
    try:
        yield server
    finally:
        server.released.set()
        server.shutdown()
        server.server_close()


@pytest.fixture()
def sleeps(monkeypatch):
    """The pauses the downloader asked for, in seconds; none of them is slept."""
    asked = []
    monkeypatch.setattr(fetch_msl_ncam.time, "sleep", asked.append)
    return asked


@pytest.fixture()
def server(archive, sleeps):
    with serving(archive.read_bytes()) as server:
        yield server


def run(server, dest, *options):
    return fetch_msl_ncam.main(["--url", server.url, "--dest", str(dest), *options])


def test_main_downloads_the_default_selection_over_http(server, tmp_path, monkeypatch):
    dest = tmp_path / "data"
    monkeypatch.chdir(tmp_path)  # so that a wrong default could not touch the real ai4mars_data
    monkeypatch.setenv("TERRASAFE_DATA", str(dest))  # where --dest points when it is not given
    assert fetch_msl_ncam.main(["--url", server.url, "--dry-run"]) == 0
    assert fetched(dest) == {}
    for_the_table_of_contents = len(server.gets)
    assert fetch_msl_ncam.main(["--url", server.url]) == 0
    assert fetched(dest) == DEFAULT
    start_dir = json.loads((dest / fetch_msl_ncam.TOC_CACHE).read_text())["start_dir"]
    assert max(end for _, end in server.gets[for_the_table_of_contents:]) == start_dir  # not downloaded a second time
    requests = len(server.gets)
    assert fetch_msl_ncam.main(["--url", server.url]) == 0 and len(server.gets) == requests  # nothing left to fetch


@pytest.mark.parametrize("fault, pause", [(429, 7.0),  # rate limited, with Retry-After: 7
                                          (408, 4.0),
                                          (503, 4.0),
                                          ("cut", 4.0),  # http.client.IncompleteRead
                                          ("garbage", 4.0)])  # http.client.BadStatusLine
def test_a_passing_failure_is_retried(server, sleeps, fault, pause):
    lines = []
    reader = fetch_msl_ncam.HttpRanges(server.url, log=lines.append)
    server.faults = iter([fault])
    assert reader(10, 500) == server.body[10:500]
    assert server.gets == [(10, 500)] * 2 and sleeps == [pause] and len(lines) == 1


def test_the_size_request_is_retried_and_a_long_retry_after_is_capped(server, sleeps):
    server.faults, server.retry_after = iter([503, 429]), "86400"
    assert fetch_msl_ncam.HttpRanges(server.url, log=lambda line: None).size == len(server.body)
    assert sleeps == [4.0, fetch_msl_ncam.MAX_WAIT]


@pytest.mark.parametrize("fault, requests", [(404, 1), ("whole", 1), (503, 10)])
def test_a_lasting_failure_gives_up(server, sleeps, fault, requests):
    reader = fetch_msl_ncam.HttpRanges(server.url, log=lambda line: None)
    server.faults = itertools.repeat(fault)
    with pytest.raises(OSError, match="could not read bytes 10-499"):
        reader(10, 500)
    assert len(server.gets) == requests and len(sleeps) == requests - 1  # no pause after the last attempt


def test_no_request_is_sent_once_the_run_is_stopping(server):
    reader = fetch_msl_ncam.HttpRanges(server.url)
    reader.stop.set()
    with pytest.raises(fetch_msl_ncam.Stopped):
        reader(10, 500)
    assert server.gets == []


@ctrl_c
def test_ctrl_c_ends_the_process_even_with_a_stalled_connection(server, tmp_path):
    dest = tmp_path / "data"
    assert run(server, dest, "--dry-run") == 0  # the table of contents is cached from here on
    server.faults = iter([None, "stall"])  # the size request passes, the first range hangs half way
    child = subprocess.Popen([sys.executable, str(SCRIPT), "--url", server.url, "--dest", str(dest)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert server.stalled.wait(30)
        child.send_signal(signal.SIGINT)
        _, error = child.communicate(timeout=10)
    finally:
        child.kill()
    assert child.returncode == 130 and "resume" in error and "Traceback" not in error


def test_a_url_that_does_not_exist_is_reported_in_one_line(server, tmp_path, sleeps, capsys):
    server.faults = itertools.repeat(404)
    assert run(server, tmp_path / "data") == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "404" in error and error.count("\n") == 1 and sleeps == []


def test_a_failed_range_is_reported_and_the_next_run_resumes(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fetch_msl_ncam, "MAX_SEGMENT", 1)  # every file in a request of its own
    dest = tmp_path / "data"
    assert run(server, dest, "--dry-run") == 0  # the table of contents is cached from here on
    server.faults = iter([None, 404])  # the size request passes, the first range does not
    assert run(server, dest) == 1
    assert f"1 of {len(DEFAULT)} files not fetched" in capsys.readouterr().out
    assert len(fetched(dest)) == len(DEFAULT) - 1
    assert run(server, dest) == 0 and fetched(dest) == DEFAULT


def test_a_damaged_cache_is_rebuilt_and_an_old_one_still_works(server, tmp_path):
    dest = tmp_path / "data"
    cache = dest / fetch_msl_ncam.TOC_CACHE
    assert run(server, dest, "--dry-run") == 0
    good = cache.read_bytes()
    for damaged in (good[: len(good) // 2], b"", b"[]", b'{"size": %d}' % len(server.body)):
        cache.write_bytes(damaged)
        assert run(server, dest, "--dry-run") == 0 and cache.read_bytes() == good
    assert not list(dest.glob("*.part"))
    old = {key: value for key, value in json.loads(good).items() if key != "start_dir"}  # written by the first version
    cache.write_text(json.dumps(old))
    assert run(server, dest) == 0 and fetched(dest) == DEFAULT
    assert json.loads(cache.read_text()) == old


def test_a_cache_that_cannot_be_written_is_not_left_half_written(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "write_bytes", failing_write(errno.ENOSPC))
    assert run(server, tmp_path / "data", "--dry-run") == 1
    assert "No space left" in capsys.readouterr().err and not list((tmp_path / "data").iterdir())


def test_an_empty_selection_is_an_error(tmp_path, sleeps, capsys):
    path = tmp_path / "other.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("another-dataset-1.0/msl/ncam/labels/train/a.png", b"a label under another top folder")
    with serving(path.read_bytes()) as server:
        assert run(server, tmp_path / "data") == 1
    assert "matches" in capsys.readouterr().err and fetched(tmp_path / "data") == {}


def test_verify_refetches_a_file_damaged_on_disk(server, tmp_path):
    dest = tmp_path / "data"
    assert run(server, dest) == 0
    victim = dest / ROOT / "msl/ncam/images/edr/NLB_2EDR_B.JPG"
    good = victim.read_bytes()
    victim.write_bytes(good[:-1] + b"!")  # the same size, so a plain run does not notice
    assert run(server, dest) == 0 and victim.read_bytes() != good
    assert run(server, dest, "--verify") == 0 and victim.read_bytes() == good
    assert fetched(dest) == DEFAULT
