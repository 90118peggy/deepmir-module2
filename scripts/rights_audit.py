"""Record contradictory license signals; do not turn discovery into clearance."""

import json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "data/manifest.json"
    rows = json.loads(path.read_text())
    audit = []
    for r in rows:
        info = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format_tags",
                    "-of",
                    "json",
                    str(ROOT / r["local_path"]),
                ]
            )
        )
        tags = info.get("format", {}).get("tags", {})
        evidence = {
            k: v
            for k, v in tags.items()
            if any(t in k.lower() for t in ["copyright", "license", "comment"])
        }
        nd = any(
            "by-nc-nd" in str(v).lower() or "no derivatives" in str(v).lower()
            for v in evidence.values()
        )
        if r["license"] == "Attribution-NonCommercial":
            r["license_url"] = None
            r["license_version_confirmed"] = False
        r["embedded_license_signals"] = evidence
        r["rights_signals_conflict"] = nd
        r["eligibility"] = (
            "local method precheck only; formal recording-year, alignment and rights gates not all passed"
        )
        r["rights_scope"] = (
            "No public redistribution. FMA metadata is a rights claim, not complete clearance; embedded tags and artist-page terms may disagree."
        )
        audit.append(
            {
                k: r.get(k)
                for k in [
                    "id",
                    "artist",
                    "title",
                    "license",
                    "license_url",
                    "source_page",
                    "embedded_license_signals",
                    "rights_signals_conflict",
                    "recording_year_explicit",
                    "eligibility",
                ]
            }
        )
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    (ROOT / "reports/rights_audit.json").write_text(
        json.dumps(
            {
                "tracks": audit,
                "metadata_vs_embedded_conflict_count": sum(
                    r["rights_signals_conflict"] for r in audit
                ),
                "artist_page_additional_conflict": "Monk Turner Bandcamp page uses ND while indexed FMA album/track metadata uses NC. Resolve before formal corpus use or redistribution.",
                "formal_corpus_cleared": False,
                "raw_audio_lyrics_checkpoints_publicly_distributed": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(
        "license signal conflicts",
        sum(r["rights_signals_conflict"] for r in audit),
        "/",
        len(rows),
    )


if __name__ == "__main__":
    main()
