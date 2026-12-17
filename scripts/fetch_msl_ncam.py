#!/usr/bin/env python
"""Download only the part of AI4Mars v0.6 that TerraSafe uses.

The full archive on Zenodo is 16.2 GB. TerraSafe needs about a third of it: the
Curiosity Navcam label masks, the Navcam images that have a label, and the small
Spirit/Opportunity expert test set. Zenodo serves byte ranges and a zip file can
be read one member at a time, so this script reads the archive's table of
contents (27 MB) and then fetches only the byte ranges holding the files we
want. Each file is checked against the CRC stored in the archive, and a second
run picks up where the first one stopped.

    python scripts/fetch_msl_ncam.py                 # labels and images
    python scripts/fetch_msl_ncam.py --what labels   # label masks only
    python scripts/fetch_msl_ncam.py --dry-run       # show what would be fetched
    python scripts/fetch_msl_ncam.py --verify        # also re-check the files already on disk

                          files   in the archive   downloaded   on disk
    labels and images    34,802          5.58 GB      5.96 GB   5.62 GB
    --what labels        18,212            84 MB        86 MB    116 MB

The download is larger than the files are in the archive because neighbouring
files share one request, along with any unwanted files that lie between them.
The table of contents comes on top, once.

Files land under ai4mars_data/ai4mars-dataset-merged-0.6/ with the same folder
layout as the archive; --dest or $TERRASAFE_DATA names a folder other than
ai4mars_data. Needs only the Python standard library.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import http.client
import json
import os
import shutil
import struct
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ARCHIVE_URL = "https://zenodo.org/api/records/15995036/files/ai4mars-dataset-merged-0.6.zip/content"
ARCHIVE_ROOT = "ai4mars-dataset-merged-0.6/"
TOC_CACHE = ".ai4mars_toc.json"
MERGE_GAP = 2 << 20  # fetch through up to 2 MB of unwanted bytes rather than start a new request
MAX_SEGMENT = 48 << 20  # bytes per range request
MAX_WAIT = 120.0  # longest pause before a retry, whatever the server's Retry-After says
INTERRUPTED = 130  # exit status after Ctrl-C, the one a shell reports for it
HEADERS = {"User-Agent": "ai4mars-range-fetch"}
UNWRITABLE = (errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES, errno.EPERM)  # no room, or no permission

LABEL_PREFIXES = ("msl/ncam/labels/", "mer/labels/test/")
MASK_PREFIXES = ("msl/ncam/images/mxy/", "msl/ncam/images/rng-30m/")
EDR_PREFIX = "msl/ncam/images/edr/"
MER_IMAGE_PREFIX = "mer/images/test/"


class Stopped(Exception):
    """Raised in place of sending a request once the run is being stopped."""


class NoRetry(OSError):
    """A request failed in a way that trying again cannot fix."""


class HttpRanges:
    """Reads byte ranges of a URL. ``reader(start, end)`` returns bytes ``start..end-1``.

    A failed request is tried again up to ``retries`` times, with one line
    printed per retry. It fails at once where a retry cannot help: HTTP 4xx
    other than 408 and 429, or a server that ignores the Range header. Once
    ``stop`` is set, no further request is sent and ``Stopped`` is raised.
    """

    def __init__(self, url: str, retries: int = 10, stop: threading.Event | None = None, log=print):
        self.url, self.retries, self.log = url, retries, log
        self.stop = stop or threading.Event()
        self.size = self._retry("the archive's size", self._head)

    def __call__(self, start: int, end: int) -> bytes:
        return self._retry(f"bytes {start}-{end - 1}", lambda: self._get(start, end))

    def _head(self) -> int:
        request = urllib.request.Request(self.url, method="HEAD", headers=HEADERS)
        with urllib.request.urlopen(request, timeout=60) as response:
            return int(response.headers["Content-Length"])

    def _get(self, start: int, end: int) -> bytes:
        request = urllib.request.Request(self.url, headers={**HEADERS, "Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=180) as response:
            if response.status != 206:
                raise NoRetry(f"the server ignored the Range header (status {response.status})")
            data = response.read()
        if len(data) != end - start:
            raise OSError(f"short read: {len(data)} of {end - start} bytes")
        return data

    def _retry(self, what: str, attempt):
        """Call ``attempt`` until it succeeds, pausing longer before each retry."""
        for n in range(1, self.retries + 1):
            if self.stop.is_set():
                raise Stopped
            wait = 4.0 * n
            try:
                return attempt()
            except urllib.error.HTTPError as error:
                problem = f"HTTP {error.code} {error.reason}"
                final = 400 <= error.code < 500 and error.code not in (408, 429)
                if error.code == 429:  # rate limited: wait as long as the server asks, up to MAX_WAIT
                    try:
                        asked = float(error.headers.get("Retry-After") or 30)
                    except ValueError:
                        asked = 30.0
                    wait = max(wait, min(asked, MAX_WAIT))
            except (OSError, http.client.HTTPException) as error:  # HTTPException: a body cut short, among others
                problem = str(error) if isinstance(error, OSError) else repr(error)
                final = isinstance(error, NoRetry)
            if final or n == self.retries:
                raise OSError(f"could not read {what}: {problem}")
            self.log(f"  {what}: {problem}; retry {n} of {self.retries - 1} in {wait:.0f} s")
            time.sleep(wait)


class _RangeFile:
    """Just enough of a file object for ``zipfile`` to read a table of contents through a range reader."""

    def __init__(self, read_range, size: int):
        self.read_range, self.size, self.position = read_range, size, 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = (offset, self.position + offset, self.size + offset)[whence]
        return self.position

    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.position + n, self.size)
        if end <= self.position:
            return b""
        data = self.read_range(self.position, end)
        self.position = end
        return data


def read_table_of_contents(read_range, size: int) -> dict:
    """The archive's table of contents, in the form it is cached in.

    ``members`` lists every file: name, byte offset, compressed and real size,
    method and CRC. ``start_dir`` is the offset at which the table of contents
    itself starts, which is where the last member's bytes end.
    """
    with zipfile.ZipFile(_RangeFile(read_range, size)) as archive:
        members = [
            {"name": info.filename, "offset": info.header_offset, "compressed": info.compress_size,
             "size": info.file_size, "method": info.compress_type, "crc": info.CRC}
            for info in archive.infolist()
            if not info.is_dir()
        ]
        return {"size": size, "start_dir": archive.start_dir, "members": members}


def select(members: list[dict], what: set[str], root: str = ARCHIVE_ROOT) -> list[dict]:
    """Members to fetch for the requested parts: any of 'labels', 'images', 'masks'."""
    relative = {m["name"]: m["name"][len(root):] for m in members if m["name"].startswith(root)}
    labeled = set()
    for rel in relative.values():
        if rel.startswith("msl/ncam/labels/") and rel.endswith(".png"):
            stem = rel.rsplit("/", 1)[-1][: -len(".png")]
            labeled.add(stem[: -len("_merged")] if stem.endswith("_merged") else stem)
    wanted = []
    for m in members:
        rel = relative.get(m["name"])
        if rel is None:
            continue
        is_doc = rel.endswith((".md", ".json", ".txt"))  # the dataset's own notes, a few KB in total
        if "labels" in what and (is_doc or rel.startswith(LABEL_PREFIXES)):
            wanted.append(m)
        elif "masks" in what and rel.startswith(MASK_PREFIXES):
            wanted.append(m)
        elif "images" in what and rel.startswith(MER_IMAGE_PREFIX):
            wanted.append(m)
        elif "images" in what and rel.startswith(EDR_PREFIX) and rel.rsplit("/", 1)[-1].rsplit(".", 1)[0] in labeled:
            wanted.append(m)
    return sorted(wanted, key=lambda m: m["offset"])


def safe_destination(dest: Path, name: str) -> Path:
    """Path of an archive member under ``dest``; refuses names that would escape it."""
    parts = name.split("/")
    if name.startswith("/") or "\\" in name or any(p in ("", ".", "..") for p in parts):
        raise OSError(f"unsafe file name in archive: {name!r}")
    return dest.joinpath(*parts)


def destinations(dest: Path, wanted: list[dict]) -> dict[str, Path]:
    """Where each wanted member goes under ``dest``, by member name.

    Refuses a selection that cannot be written faithfully: a folder that
    resolves to somewhere outside ``dest`` (a symlink, or a drive letter in a
    name on Windows), or two members that would be one file on a disk that
    ignores case or Unicode form.
    """
    root, inside, taken, targets = dest.resolve(), {}, {}, {}
    for m in wanted:
        name = m["name"]
        target = safe_destination(dest, name)
        folder = target.parent
        if folder not in inside:  # resolved once per folder: thousands of members share one
            inside[folder] = folder.resolve().is_relative_to(root)
        if not inside[folder]:
            raise OSError(f"{name!r} would be written outside {dest}")
        for path in (name, name + ".part"):  # the file, and the temporary name it is written under
            key = unicodedata.normalize("NFC", path.casefold())
            if key in taken:
                raise OSError(f"{taken[key]!a} and {name!a} would be the same file on disk")
            taken[key] = name
        targets[name] = target
    return targets


def plan_segments(todo: list[dict], members: list[dict], data_end: int) -> list[tuple[int, int, list[dict]]]:
    """Group the wanted members into byte ranges ``(start, end, members)``.

    A member's bytes run from its offset to the next member's offset, or to
    ``data_end`` for the last member of the archive. Neighbouring wanted
    members share one request as long as it stays under ``MAX_SEGMENT``.
    """
    offsets = sorted(m["offset"] for m in members)
    next_offset = {o: (offsets[i + 1] if i + 1 < len(offsets) else data_end) for i, o in enumerate(offsets)}
    segments: list[list] = []
    for m in sorted(todo, key=lambda m: m["offset"]):
        end = next_offset[m["offset"]]
        if segments and m["offset"] - segments[-1][1] <= MERGE_GAP and end - segments[-1][0] <= MAX_SEGMENT:
            segments[-1][1] = end
            segments[-1][2].append(m)
        else:
            segments.append([m["offset"], end, [m]])
    return [(start, end, group) for start, end, group in segments]


def carve(buffer, base: int, member: dict) -> bytes:
    """Extract one member from a downloaded byte range that starts at archive offset ``base``."""
    at = member["offset"] - base
    try:
        fields = struct.unpack("<IHHHHHIIIHH", buffer[at : at + 30])
    except struct.error as error:
        raise OSError(f"byte range too short for {member['name']}") from error
    signature, flags, name_length, extra_length = fields[0], fields[2], fields[9], fields[10]
    if signature != 0x04034B50:
        raise OSError(f"no zip entry where {member['name']} should start")
    name = bytes(buffer[at + 30 : at + 30 + name_length]).decode("utf-8" if flags & 0x800 else "cp437", "replace")
    if name != member["name"]:
        raise OSError(f"archive entry is {name!r}, expected {member['name']!r}")
    start = at + 30 + name_length + extra_length
    raw = bytes(buffer[start : start + member["compressed"]])
    if len(raw) != member["compressed"]:
        raise OSError(f"byte range too short for {member['name']}")
    if member["method"] == zipfile.ZIP_STORED:
        data = raw
    elif member["method"] == zipfile.ZIP_DEFLATED:
        try:  # inflate no further than one byte past the stated size, however much the stream holds
            data = zlib.decompressobj(-15).decompress(raw, member["size"] + 1)
        except zlib.error as error:
            raise OSError(f"corrupt compressed data for {member['name']}") from error
    else:
        raise OSError(f"unsupported compression method {member['method']} for {member['name']}")
    if len(data) != member["size"] or (zlib.crc32(data) & 0xFFFFFFFF) != member["crc"]:
        raise OSError(f"checksum mismatch for {member['name']}")
    return data


def on_disk(target: Path, member: dict, verify: bool) -> bool:
    """Whether ``target`` already holds the member: the right size and, with ``verify``, the right CRC-32."""
    if not (target.is_file() and target.stat().st_size == member["size"]):
        return False
    return not verify or zlib.crc32(target.read_bytes()) == member["crc"]


def write_atomically(target: Path, data: bytes) -> None:
    """Write under a temporary name and rename, so that ``target`` never holds part of a file."""
    partial = target.with_name(target.name + ".part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(data)
        os.replace(partial, target)
    except BaseException:
        with contextlib.suppress(OSError):
            partial.unlink()
        raise


def fetch(read_range, data_end: int, members: list[dict], wanted: list[dict], dest, *, workers: int = 8,
          verify: bool = False, stop: threading.Event | None = None, log=print) -> int:
    """Download ``wanted`` into ``dest``. Returns the number of files still missing (0 means complete).

    ``data_end`` is where the last member's bytes end (see ``plan_segments``).
    With ``verify``, a file already on disk is fetched again unless its CRC-32
    matches. ``stop`` ends the run early: it is set by Ctrl-C and by a disk
    that is full or cannot be written, and the caller may set it too.
    """
    dest, stop = Path(dest), stop or threading.Event()
    targets = destinations(dest, wanted)
    if verify:
        log("checking the files already on disk against the archive's CRC-32")
    todo = [m for m in wanted if not on_disk(targets[m["name"]], m, verify)]
    log(f"{len(wanted):,} files wanted, {len(wanted) - len(todo):,} already here, {len(todo):,} to fetch")
    if not todo:
        return 0
    dest.mkdir(parents=True, exist_ok=True)
    needed, free = sum(m["size"] for m in todo), shutil.disk_usage(dest).free
    if needed > free:
        raise OSError(f"not enough disk space in {dest}: {needed / 1e6:,.0f} MB to write, {free / 1e6:,.0f} MB free")
    segments = plan_segments(todo, members, data_end)
    total = sum(end - start for start, end, _ in segments)
    log(f"{len(segments)} requests, {total / 1e6:,.0f} MB to transfer, {workers} at a time")
    lock, done, started = threading.Lock(), {"bytes": 0, "files": 0, "segments": 0}, time.time()

    def work(segment):
        start, end, group = segment
        if stop.is_set():
            return
        buffer = memoryview(read_range(start, end))
        for m in group:
            if stop.is_set():
                return
            target = targets[m["name"]]
            try:
                write_atomically(target, carve(buffer, start, m))
            except OSError as error:
                if error.errno not in UNWRITABLE:  # this member only: the rest of the range may be fine
                    log(f"  failed: {error}")
                    continue
                with lock:  # no later file can be written either
                    if not stop.is_set():
                        log(f"stopping: cannot write {target}: {error}")
                    stop.set()
                return
            with lock:
                done["files"] += 1
        with lock:
            done["bytes"] += end - start
            done["segments"] += 1
            if done["segments"] % 10 == 0 or done["segments"] == len(segments):
                elapsed = max(time.time() - started, 1e-9)
                log(f"  {done['files']:,}/{len(todo):,} files  {done['bytes'] / 1e6:,.0f}/{total / 1e6:,.0f} MB"
                    f"  {done['bytes'] / 1e6 / elapsed:.1f} MB/s")

    pool = ThreadPoolExecutor(workers)
    try:
        futures = {pool.submit(work, segment): segment for segment in segments}
        for future in as_completed(futures):
            try:
                future.result()
            except Stopped:
                pass
            except Exception as error:  # whatever went wrong with one range, the others go on
                detail = error if isinstance(error, OSError) else repr(error)
                log(f"  failed: {detail}; files affected: {len(futures[future][2]):,}")
    except KeyboardInterrupt:
        stop.set()
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return len(todo) - done["files"]


def load_table_of_contents(read_range, size: int, cache: Path) -> dict:
    """The table of contents from ``cache`` if it is for this archive, else read from the archive and cached.

    A cache that cannot be read is replaced. One written before ``start_dir``
    was recorded is kept, and the last member then runs to the end of the archive.
    """
    try:
        stored = json.loads(cache.read_bytes())
        if stored["size"] == size and isinstance(stored["members"], list):
            stored.setdefault("start_dir", size)
            return stored
    except (OSError, ValueError, TypeError, KeyError):
        pass
    toc = read_table_of_contents(read_range, size)
    write_atomically(cache, json.dumps(toc).encode())
    return toc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", default=os.environ.get("TERRASAFE_DATA") or "ai4mars_data",
                        help="download folder (default: $TERRASAFE_DATA, then ai4mars_data)")
    parser.add_argument("--what", nargs="+", default=["labels", "images"], choices=["labels", "images", "masks"],
                        help="labels: label masks and dataset notes; images: Navcam images that have a label, "
                             "plus the MER test images; masks: rover and 30 m range masks (not used by the pipeline)")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads")
    parser.add_argument("--verify", action="store_true",
                        help="check the CRC-32 of the files already on disk and fetch again any that differ")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched and stop")
    parser.add_argument("--url", default=ARCHIVE_URL)
    args = parser.parse_args(argv)

    dest, stop = Path(args.dest).expanduser(), threading.Event()
    try:
        reader = HttpRanges(args.url, stop=stop)
        print(f"archive: {reader.size / 1e9:.1f} GB at {args.url}")
        toc = load_table_of_contents(reader, reader.size, dest / TOC_CACHE)
        members = toc["members"]
        wanted = select(members, set(args.what))
        compressed = sum(m["compressed"] for m in wanted)
        print(f"selected {len(wanted):,} of {len(members):,} files ({compressed / 1e6:,.0f} MB)")
        if not wanted:
            raise OSError(f"no file under {ARCHIVE_ROOT} in this archive matches --what {' '.join(args.what)}")
        if args.dry_run:
            return 0
        started = time.time()
        missing = fetch(reader, toc["start_dir"], members, wanted, dest,
                        workers=args.workers, verify=args.verify, stop=stop)
    except KeyboardInterrupt:
        print("interrupted; run the same command again to resume", file=sys.stderr)
        return INTERRUPTED
    except (OSError, zipfile.BadZipFile) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if missing:
        print(f"{missing:,} of {len(wanted):,} files not fetched; run the same command again to resume")
        return 1
    print(f"done in {time.time() - started:.0f}s -> {dest / ARCHIVE_ROOT}")
    return 0


if __name__ == "__main__":
    status = main()
    if status == INTERRUPTED:  # leave now: a normal exit would first wait for the requests still in flight
        sys.stdout.flush()
        os._exit(status)
    sys.exit(status)
