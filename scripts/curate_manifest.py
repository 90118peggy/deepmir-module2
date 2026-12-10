"""Apply reviewed provenance corrections without rewriting earlier evaluation cohorts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    old = ROOT / "data/manifest.json"
    snapshot = ROOT / "data/manifest_at_era_probe.json"
    if old.exists() and not snapshot.exists():
        snapshot.write_bytes(old.read_bytes())
    rows = json.loads((ROOT / "data/candidates.json").read_text())
    for r in rows:
        if r["track_id"] in [52928, 52929]:
            r["year"] = 2010
            r["recording_year_explicit"] = True
            r["recording_date_source"] = (
                "https://wiki.lorenzosmusic.com/practice/albums/"
                + (
                    "you-got-to-feel-it-tonight"
                    if r["track_id"] == 52928
                    else "bluesy-twosy"
                )
            )
            r["year_evidence"] = (
                "Artist session diary documents 2010 recording/vocal/mixing sessions; 2011 is EP release, not session year."
            )
        if r["track_id"] == 91205:
            r["year_evidence"] = (
                "Artist original single release 2013-09-23 and FMA upload 2013-09-25; exact recording date remains undocumented."
            )
        if r["track_id"] in [10575, 10577]:
            r["calibration_eligibility"] = (
                "excluded: later reissue/master provenance unclear"
            )
        if r["track_id"] == 52928:
            r["training_eligibility"] = (
                "excluded: no exact ASR/reference lyric agreement crop; retained as licensed candidate"
            )
        r["source_format"] = (
            "MP3 from official fma_full.zip; not claimed original uncompressed master"
        )
        r["rights_scope"] = (
            "noncommercial private research/classroom only, per-track FMA CC license; no public redistribution"
        )
    (ROOT / "data/candidates.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )
    print("curated_candidates", len(rows))


if __name__ == "__main__":
    main()
