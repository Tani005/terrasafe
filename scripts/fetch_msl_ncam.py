#!/usr/bin/env python
"""Download only the part of AI4Mars v0.6 that TerraSafe uses.

The full archive on Zenodo is 16.2 GB. TerraSafe needs about 6 GB of it: the
Curiosity Navcam label masks, the Navcam images that have a label, and the small
Spirit/Opportunity expert test set. Zenodo serves byte ranges and a zip file can
be read one member at a time, so this script reads the archive's table of
contents (27 MB) and then fetches only the byte ranges holding the files we
want. Each file is checked against the CRC stored in the archive, and a second
run picks up where the first one stopped.

    python scripts/fetch_msl_ncam.py                 # labels and images, about 6 GB
    python scripts/fetch_msl_ncam.py --what labels   # label masks only, about 90 MB
    python scripts/fetch_msl_ncam.py --dry-run       # show what would be fetched

Files land under ai4mars_data/ai4mars-dataset-merged-0.6/ with the same folder
layout as the archive. Needs only the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import threading
import time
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

LABEL_PREFIXES = ("msl/ncam/labels/", "mer/labels/test/")
MASK_PREFIXES = ("msl/ncam/images/mxy/", "msl/ncam/images/rng-30m/")
EDR_PREFIX = "msl/ncam/images/edr/"
MER_IMAGE_PREFIX = "mer/images/test/"


class HttpRanges:
    """Reads byte ranges of a URL. ``reader(start, end)`` returns bytes ``start..end-1``."""

    def __init__(self, url: str, retries: int = 10):
        self.url, self.retries = url, retries
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "terrasafe-fetch"})
        with urllib.request.urlopen(request, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def __call__(self, start: int, end: int) -> bytes:
        last_error = None
        for attempt in range(self.retries):
            try:
                request = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "terrasafe-fetch"}
                )
                with urllib.request.urlopen(request, timeout=180) as response:
                    if response.status != 206:
                        raise OSError(f"server ignored the range request (status {response.status})")
                    data = response.read()
                if len(data) != end - start:
                    raise OSError(f"short read: {len(data)} of {end - start} bytes")
                return data
            except urllib.error.HTTPError as error:
                last_error = error
                wait = 0.0
                if error.code == 429:  # rate limited: honour the server's delay
                    try:
                        wait = float(error.headers.get("Retry-After") or 30)
                    except ValueError:
                        wait = 30.0
                time.sleep(max(wait, 4.0 * (attempt + 1)))
            except OSError as error:
                last_error = error
                time.sleep(4.0 * (attempt + 1))
        raise OSError(f"could not read bytes {start}-{end} of the archive: {last_error!r}")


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


def read_table_of_contents(read_range, size: int) -> list[dict]:
    """Every file in the archive: name, byte offset, compressed and real size, method and CRC."""
    with zipfile.ZipFile(_RangeFile(read_range, size)) as archive:
        return [
            {"name": info.filename, "offset": info.header_offset, "compressed": info.compress_size,
             "size": info.file_size, "method": info.compress_type, "crc": info.CRC}
            for info in archive.infolist()
            if not info.is_dir()
        ]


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


def plan_segments(todo: list[dict], members: list[dict], size: int) -> list[tuple[int, int, list[dict]]]:
    """Group the wanted members into byte ranges ``(start, end, members)``.

    A member's bytes run from its offset to the next member's offset. Neighbouring
    wanted members share one request as long as it stays under ``MAX_SEGMENT``.
    """
    offsets = sorted(m["offset"] for m in members)
    next_offset = {o: (offsets[i + 1] if i + 1 < len(offsets) else size) for i, o in enumerate(offsets)}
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
    name = bytes(buffer[at + 30 : at + 30 + name_length]).decode("utf-8" if flags & 0x800 else "cp437")
    if name != member["name"]:
        raise OSError(f"archive entry is {name!r}, expected {member['name']!r}")
    start = at + 30 + name_length + extra_length
    raw = bytes(buffer[start : start + member["compressed"]])
    if len(raw) != member["compressed"]:
        raise OSError(f"byte range too short for {member['name']}")
    if member["method"] == zipfile.ZIP_STORED:
        data = raw
    elif member["method"] == zipfile.ZIP_DEFLATED:
        try:
            data = zlib.decompress(raw, -15)
        except zlib.error as error:
            raise OSError(f"corrupt compressed data for {member['name']}") from error
    else:
        raise OSError(f"unsupported compression method {member['method']} for {member['name']}")
    if len(data) != member["size"] or (zlib.crc32(data) & 0xFFFFFFFF) != member["crc"]:
        raise OSError(f"checksum mismatch for {member['name']}")
    return data


def fetch(read_range, size: int, members: list[dict], wanted: list[dict], dest, *, workers: int = 8, log=print) -> int:
    """Download ``wanted`` into ``dest``. Returns the number of failed byte ranges (0 means complete)."""
    dest = Path(dest)
    todo = [m for m in wanted
            if not (safe_destination(dest, m["name"]).is_file()
                    and safe_destination(dest, m["name"]).stat().st_size == m["size"])]
    log(f"{len(wanted):,} files wanted, {len(wanted) - len(todo):,} already here, {len(todo):,} to fetch")
    if not todo:
        return 0
    segments = plan_segments(todo, members, size)
    total = sum(end - start for start, end, _ in segments)
    log(f"{len(segments)} requests, {total / 1e6:,.0f} MB to transfer, {workers} at a time")
    lock, done, started = threading.Lock(), {"bytes": 0, "files": 0, "segments": 0}, time.time()

    def work(segment):
        start, end, group = segment
        buffer = memoryview(read_range(start, end))
        for m in group:
            target = safe_destination(dest, m["name"])
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(carve(buffer, start, m))
            os.replace(partial, target)
        with lock:
            done["bytes"] += end - start
            done["files"] += len(group)
            done["segments"] += 1
            if done["segments"] % 10 == 0 or done["segments"] == len(segments):
                elapsed = max(time.time() - started, 1e-9)
                log(f"  {done['files']:,}/{len(todo):,} files  {done['bytes'] / 1e6:,.0f}/{total / 1e6:,.0f} MB"
                    f"  {done['bytes'] / 1e6 / elapsed:.1f} MB/s")

    errors = 0
    with ThreadPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(work, s) for s in segments]):
            try:
                future.result()
            except OSError as error:
                errors += 1
                log(f"  failed: {error}")
    return errors


def load_table_of_contents(read_range, size: int, cache: Path) -> list[dict]:
    if cache.is_file():
        stored = json.loads(cache.read_text())
        if stored.get("size") == size:
            return stored["members"]
    members = read_table_of_contents(read_range, size)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"size": size, "members": members}))
    return members


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", default="ai4mars_data", help="download folder (default: ai4mars_data)")
    parser.add_argument("--what", nargs="+", default=["labels", "images"], choices=["labels", "images", "masks"],
                        help="labels: label masks and dataset notes; images: Navcam images that have a label, "
                             "plus the MER test images; masks: rover and 30 m range masks (not used by the pipeline)")
    parser.add_argument("--workers", type=int, default=8, help="parallel downloads")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched and stop")
    parser.add_argument("--url", default=ARCHIVE_URL)
    args = parser.parse_args(argv)

    dest = Path(args.dest)
    reader = HttpRanges(args.url)
    print(f"archive: {reader.size / 1e9:.1f} GB at {args.url}")
    members = load_table_of_contents(reader, reader.size, dest / TOC_CACHE)
    wanted = select(members, set(args.what))
    print(f"selected {len(wanted):,} of {len(members):,} files ({sum(m['compressed'] for m in wanted) / 1e6:,.0f} MB)")
    if args.dry_run:
        return 0
    started = time.time()
    errors = fetch(reader, reader.size, members, wanted, dest, workers=args.workers)
    if errors:
        print(f"{errors} byte ranges failed; run the same command again to resume")
        return 1
    print(f"done in {time.time() - started:.0f}s -> {dest / ARCHIVE_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
