"""Select, document and fetch bounded FMA candidates, subject to downstream rights audit."""

import argparse, hashlib, importlib.util, json, re, zipfile, os
from pathlib import Path
import pandas as pd
from project_paths import ROOT, REF, FMA_METADATA
import fma_range as fetcher

MODERN = [70212, 70213, 70217, 70219, 70221, 70223, 70225, 52928, 52929, 91205]
HELD = [46012, 46013]
OLD = [
    82462,
    82463,
    82464,
    82465,
    82466,
    82467,
    82468,
    82469,
    56658,
    56659,
    10575,
    10577,
]
OLD_HELD = [11912, 11913, 11914, 11915]
SOURCES = {
    "Kaleidoscope": (
        "https://freemusicarchive.org/music/Monk_Turner/Kaleidoscope",
        2012,
        "Album credits explicitly say all recorded July–September 2012; selected singing tracks, excluding spoken poems.",
    ),
    "Just Had To Let You Know": (
        "https://freemusicarchive.org/music/Lorenzos_Music/Just_Had_To_Let_You_Know",
        2011,
        "2011 original EP notes songs written/released over the last few months; year inferred from contemporary notes, not an exact session date.",
    ),
    "Picture it all": (
        "https://freemusicarchive.org/music/Lorenzos_Music/Picture_it_all/Lorenzos_Music_-_01_Picture_It_All/",
        2013,
        "Original 2013 single; recording year not explicitly stated. Excludes the separate instrumental version.",
    ),
    "Live at Caledonia Lounge 3/21/2011": (
        "https://freemusicarchive.org/music/Obits/Live_at_Caledonia_Lounge_3212011",
        2011,
        "Live performance 2011-03-21; recorded/mastered by Sloan Simpson.",
    ),
    "Live on Noise from Neville 1985": (
        "https://freemusicarchive.org/music/Throwing_Muses/Live_on_Noise_from_Neville_1985",
        1985,
        "Explicit studio radio recording 1985-01-26 in album notes.",
    ),
    "WGNS session Feb. 20, 1993": (
        "https://freemusicarchive.org/music/Smooch/WGNS_session_Feb_20_1993",
        1993,
        "Explicit recording 1993-02-20 at WGNS in album notes; excludes Smooch Instrumentals and basement tapes.",
    ),
    "Harvest of Dreams": (
        "https://freemusicarchive.org/music/Bobb_Trimble/Harvest_of_Dreams",
        1982,
        "Official metadata track.date_recorded=1982. Later reissues exist; master provenance unresolved.",
    ),
    "Iron Curtain Innocence": (
        "https://freemusicarchive.org/music/Bobb_Trimble/Iron_Curtain_Innocence",
        1980,
        "Official metadata track.date_recorded=1980. Later reissues exist; master provenance unresolved.",
    ),
    'An Announcement [7" EP]': (
        "https://freemusicarchive.org/music/Jasmine_Love_Bomb",
        1988,
        "Official track.date_recorded=1988, despite album release 1992; held out as one artist.",
    ),
    "That River": (
        "https://freemusicarchive.org/music/Jasmine_Love_Bomb",
        1988,
        "Official metadata track.date_recorded=1988; held out as one artist.",
    ),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    meta = FMA_METADATA
    df = pd.read_csv(meta, index_col=0, header=[0, 1], low_memory=False)
    meta_sha = hashlib.sha256(meta.read_bytes()).hexdigest()
    rows = []
    for tid in MODERN + HELD + OLD + OLD_HELD:
        r = df.loc[tid]
        album = str(r.album.title)
        url, year, evidence = SOURCES[album]
        license = str(r.track.license)
        assert "Attribution" in license and not re.search(
            "NoDeriv|No Deriv", license, re.I
        )
        group = (
            "D1_train"
            if tid in MODERN
            else (
                "D1_heldout"
                if tid in HELD
                else "D2_calibration" if tid in OLD else "D2_heldout"
            )
        )
        exact = album not in ["Just Had To Let You Know", "Picture it all"]
        row = {
            "id": f"fma-{tid:06d}",
            "track_id": tid,
            "artist_id": int(r.artist.id),
            "artist": r.artist["name"],
            "title": r.track.title,
            "album": album,
            "group": group,
            "year": year,
            "year_evidence": evidence,
            "recording_year_explicit": exact,
            "album_release_date": str(r.album.date_released),
            "track_recorded_date": str(r.track.date_recorded),
            "source_page": url,
            "license": license,
            "license_url": (
                "https://creativecommons.org/licenses/by-nc/4.0/"
                if license == "Attribution-NonCommercial"
                else (
                    "https://creativecommons.org/licenses/by-sa/3.0/"
                    if "Attribution-ShareAlike" in license
                    else "https://creativecommons.org/licenses/by-nc-sa/3.0/us/"
                )
            ),
            "license_evidence": "Official FMA per-track tracks.csv; noncommercial private classroom pilot only",
            "metadata_sha256": meta_sha,
            "metadata_duration_seconds": int(r.track.duration),
            "album_notes": str(r.album.information),
            "track_notes": str(r.track.information),
            "local_path": f"data/audio/{tid:06d}.mp3",
            "audio_verified": False,
            "generation_lyrics_verified": False,
            "sections_beats_verified": False,
            "eligibility": "candidate only; rights provenance and formal D1 gate not passed",
        }
        rows.append(row)
    for l, r in [("D1_train", "D1_heldout"), ("D2_calibration", "D2_heldout")]:
        assert not {x["artist_id"] for x in rows if x["group"] == l} & {
            x["artist_id"] for x in rows if x["group"] == r
        }
    (ROOT / "data/candidates.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2)
    )
    if a.download:
        dest = ROOT / "data/audio"
        dest.mkdir(exist_ok=True)
        remote = fetcher.RangeFile(fetcher.BASE + "fma_full.zip", budget=400_000_000)
        with zipfile.ZipFile(remote) as z:
            for row in rows:
                tid = row["track_id"]
                path = ROOT / row["local_path"]
                receipt = path.with_suffix(".receipt.json")
                if path.exists():
                    old = json.loads(receipt.read_text())
                    assert (
                        hashlib.sha256(path.read_bytes()).hexdigest() == old["sha256"]
                    )
                    print("verified existing", tid, flush=True)
                    continue
                member = f"fma_full/{tid//1000:03d}/{tid:06d}.mp3"
                info = z.getinfo(member)
                if info.file_size > 30_000_000:
                    raise ValueError("unexpected song size")
                blob = z.read(member)
                path.write_bytes(blob)
                receipt.write_text(
                    json.dumps(
                        {
                            "url": remote.url,
                            "member": member,
                            "bytes": len(blob),
                            "crc32": info.CRC,
                            "zip_crc_verified": True,
                            "sha256": hashlib.sha256(blob).hexdigest(),
                            "etag": remote.etag,
                        },
                        indent=2,
                    )
                )
                print("downloaded", tid, len(blob), flush=True)
        print("network_bytes", remote.used)
    print(
        "candidate_counts",
        pd.Series([r["group"] for r in rows]).value_counts().to_dict(),
    )


if __name__ == "__main__":
    main()
