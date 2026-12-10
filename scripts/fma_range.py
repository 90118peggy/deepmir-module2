"""Bounded, verified HTTP-range reads from the official FMA ZIPs; no full download."""

import argparse
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://os.unil.cloud.switch.ch/fma/"


class RangeFile(io.RawIOBase):
    """Seekable read-only HTTP file with strict range and transfer limits."""

    def __init__(self, url, budget=200_000_000):
        self.url, self.pos, self.used, self.budget = url, 0, 0, budget
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:
                raise RuntimeError("Server ignored range; refusing full download")
            self.size = int(r.headers["Content-Range"].split("/")[-1])
            self.etag = r.headers.get("ETag")
            r.read(1)

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (
            offset
            if whence == 0
            else self.pos + offset if whence == 1 else self.size + offset
        )
        if not 0 <= self.pos <= self.size:
            raise ValueError("seek outside archive")
        return self.pos

    def read(self, n=-1):
        n = min(self.size - self.pos, n if n >= 0 else self.size - self.pos)
        if not n:
            return b""
        if n > 128_000_000 or self.used + n > self.budget:
            raise RuntimeError("Range transfer budget exceeded")
        start, end = self.pos, self.pos + n - 1
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}"}
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            expected = f"bytes {start}-{end}/{self.size}"
            if r.status != 206 or r.headers.get("Content-Range") != expected:
                raise RuntimeError(
                    f'Incorrect range response: {r.headers.get("Content-Range")}'
                )
            if self.etag and r.headers.get("ETag") != self.etag:
                raise RuntimeError("Archive changed during transfer")
            data = r.read(n + 1)
        if len(data) != n:
            raise RuntimeError("Incomplete range")
        self.pos += n
        self.used += n
        return data


def fetch(archive, members, destination):
    """Save specific members and checksum/CRC evidence without unsafe extraction."""
    destination.mkdir(parents=True, exist_ok=True)
    remote = RangeFile(BASE + archive)
    receipts = []
    with zipfile.ZipFile(remote) as z:
        for member in members:
            info = z.getinfo(member)
            if info.file_size > 512_000_000:
                raise RuntimeError("Member too large")
            data = z.read(member)  # zipfile verifies member CRC
            path = destination / Path(member).name
            if path.exists():
                raise FileExistsError(path)
            path.write_bytes(data)
            receipts.append(
                dict(
                    url=remote.url,
                    member=member,
                    bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest(),
                    crc32=info.CRC,
                    etag=remote.etag,
                    zip_crc_verified=True,
                )
            )
    (destination / (archive + ".receipt.json")).write_text(
        json.dumps(receipts, indent=2)
    )
    print(json.dumps({"files": receipts, "network_bytes": remote.used}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "archive", choices=["fma_metadata.zip", "fma_small.zip", "fma_full.zip"]
    )
    p.add_argument("destination", type=Path)
    p.add_argument("members", nargs="+")
    a = p.parse_args()
    fetch(a.archive, a.members, a.destination)
