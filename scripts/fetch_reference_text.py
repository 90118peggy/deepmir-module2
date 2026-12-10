"""Read artist-published lyrics and session notes for source checking, no audio upload."""

import concurrent.futures, hashlib, html, json, re, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URLS = {
    "lorenzo-ep": "https://lorenzosmusic.bandcamp.com/album/just-had-to-let-you-know",
    "picture-it-all": "https://lorenzosmusic.bandcamp.com/track/picture-it-all",
    "lorenzo-feel-notes": "https://wiki.lorenzosmusic.com/practice/albums/you-got-to-feel-it-tonight",
    "lorenzo-know-notes": "https://wiki.lorenzosmusic.com/practice/albums/bluesy-twosy",
}


def get(item):
    name, url = item
    p = ROOT / "data/source_pages"
    b = urllib.request.urlopen(url, timeout=45).read()
    (p / (name + ".html")).write_bytes(b)
    (p / (name + ".receipt.json")).write_text(
        json.dumps({"url": url, "sha256": hashlib.sha256(b).hexdigest()}, indent=2)
    )
    return name


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        print(list(pool.map(get, URLS.items())))
    refs = json.loads((ROOT / "data/reference_lyrics.json").read_text())
    for name in ["lorenzo-ep", "picture-it-all"]:
        s = (ROOT / "data/source_pages" / f"{name}.html").read_text()
        m = re.search(
            r'<script[^>]*type="application/ld\+json"[^>]*>([\s\S]*?)</script>', s
        )
        d = json.loads(html.unescape(m.group(1)))
        entries = (
            [v["item"] for v in d["track"]["itemListElement"]] if "track" in d else [d]
        )
        for v in entries:
            refs[v["name"]] = {
                "source": v["@id"],
                "lyrics": v.get("recordingOf", {}).get("lyrics", {}).get("text", ""),
                "page_license": v.get("copyrightNotice"),
                "usage": "reference checking; audio adaptation permission from separately saved FMA track license",
            }
    (ROOT / "data/reference_lyrics.json").write_text(
        json.dumps(refs, indent=2, ensure_ascii=False)
    )
    print("references", len(refs))
