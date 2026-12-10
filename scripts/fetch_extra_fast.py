"""Bounded concurrent public ZIP member reads with exact range, CRC and length checks."""

import concurrent.futures, hashlib, json, struct, urllib.request, zipfile, zlib
from find_data import ROOT, fetcher

IDS = [16337, 16338, 16339, 42936, 42937, 42938, 62649, 62650, 62651]


def main():
    remote = fetcher.RangeFile(fetcher.BASE + "fma_full.zip", budget=40_000_000)
    with zipfile.ZipFile(remote) as z:
        infos = [z.getinfo(f"fma_full/{i//1000:03d}/{i:06d}.mp3") for i in IDS]
    dest = ROOT / "data/audio"
    dest.mkdir(exist_ok=True)

    def get(info):
        path = dest / info.filename.split("/")[-1]
        receipt = path.with_suffix(".receipt.json")
        if path.exists():
            assert receipt.exists()
            return
        if info.file_size > 30_000_000:
            raise ValueError("member exceeds limit")
        start = info.header_offset
        n = 30 + len(info.filename.encode()) + 64 + info.compress_size
        end = start + n - 1
        req = urllib.request.Request(
            remote.url, headers={"Range": f"bytes={start}-{end}"}
        )
        with urllib.request.urlopen(req, timeout=90) as r:
            assert (
                r.status == 206
                and r.headers["Content-Range"] == f"bytes {start}-{end}/{remote.size}"
            )
            assert r.headers.get("ETag") == remote.etag
            blob = r.read(n + 1)
        assert len(blob) == n and blob[:4] == b"PK\x03\x04"
        header = struct.unpack("<4s5H3I2H", blob[:30])
        flags = header[2]
        method = header[3]
        namelen, extralen = header[-2:]
        assert not (flags & 1) and extralen <= 64
        offset = 30 + namelen + extralen
        compressed = blob[offset : offset + info.compress_size]
        if method == 0:
            data = compressed
        else:
            decoder = zipfile._get_decompressor(method)
            data = decoder.decompress(compressed)
            assert decoder.eof
        assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
        path.write_bytes(data)
        receipt.write_text(
            json.dumps(
                {
                    "url": remote.url,
                    "member": info.filename,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "crc32": info.CRC,
                    "zip_crc_verified": True,
                    "etag": remote.etag,
                },
                indent=2,
            )
        )
        print("downloaded", path.name, len(data), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get, infos))


if __name__ == "__main__":
    main()
