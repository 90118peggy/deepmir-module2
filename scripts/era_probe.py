"""Artist-disjoint MERT linear probe and empirical distributions, small-data diagnostics only."""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEYS = [
    "rolloff85_hz",
    "side_mid_db",
    "lufs",
    "crest_db",
    "short_range_db",
    "quiet10_dbfs",
]


def main():
    rows = json.loads((ROOT / "data/manifest_at_era_probe.json").read_text())
    feat = json.loads((ROOT / "data/production_features.json").read_text())["rows"]
    exclude = {"fma-010575", "fma-010577"}
    train = [
        r
        for r in rows
        if r["group"] in ["D1_train", "D2_calibration"] and r["id"] not in exclude
    ]
    test = [r for r in rows if "heldout" in r["group"]]
    assert not {r["artist_id"] for r in train} & {r["artist_id"] for r in test}

    def matrix(rs):
        return np.stack(
            [np.load(ROOT / "data/mert" / f"{r['id']}.npy") for r in rs]
        ).astype(float)

    x = matrix(train)
    z = matrix(test)
    mean = x.mean(0)
    std = np.maximum(x.std(0), 0.01)
    x = (x - mean) / std
    z = (z - mean) / std
    x = np.c_[x, np.ones(len(x))]
    z = np.c_[z, np.ones(len(z))]
    y = np.array([1 if r["group"].startswith("D1") else -1 for r in train])
    truth = np.array([1 if r["group"].startswith("D1") else -1 for r in test])
    # Each artist has equal mass within its class; class totals are equal.
    weights = []
    for r, label in zip(train, y):
        same = [q for q, v in zip(train, y) if v == label]
        nartists = len({q["artist_id"] for q in same})
        nsongs = sum(q["artist_id"] == r["artist_id"] for q in same)
        weights.append(1 / (nartists * nsongs))
    weights = np.array(weights) * len(train) / 2
    sq = np.sqrt(weights)
    a = x * sq[:, None]
    b = y * sq
    coef = a.T @ np.linalg.solve(a @ a.T + 10 * np.eye(len(a)), b)
    scores = z @ coef
    pred = np.where(scores >= 0, 1, -1)
    np.savez(ROOT / "data/era_linear_probe.npz", mean=mean, std=std, coef=coef)
    details = [
        {
            "id": r["id"],
            "artist": r["artist"],
            "truth": "modern" if t == 1 else "pre2000",
            "prediction": "modern" if p == 1 else "pre2000",
            "score": float(s),
        }
        for r, t, p, s in zip(test, truth, pred, scores)
    ]
    summary = {}
    for group in ["D1_train", "D2_calibration", "D1_heldout", "D2_heldout"]:
        fs = [
            r
            for r in feat
            if r["group"] == group
            and r["id"] not in exclude
            and r["id"] in {q["id"] for q in rows}
        ]
        # Song-level mean first. Quantiles are descriptive, not confidence intervals.
        songs = []
        for tid in sorted({r["id"] for r in fs}):
            subset = [r for r in fs if r["id"] == tid]
            songs.append(
                {k: float(np.mean([r["features"][k] for r in subset])) for k in KEYS}
            )
        summary[group] = {
            "song_count": len(songs),
            "artist_count": len({r["artist_id"] for r in fs}),
            "descriptive_song_quantiles": {
                k: np.percentile([r[k] for r in songs], [10, 50, 90]).tolist()
                for k in KEYS
            },
        }
    report = {
        "method": "frozen MERT-v1-95M last-layer mean + L2 ridge linear classifier; lambda=10 fixed before heldout",
        "train_tracks": len(train),
        "train_artists": len({r["artist_id"] for r in train}),
        "heldout_tracks": len(test),
        "heldout_artists": len({r["artist_id"] for r in test}),
        "artist_overlap": False,
        "heldout_accuracy": float(np.mean(pred == truth)),
        "heldout_balanced_accuracy": float(
            np.mean([np.mean(pred[truth == k] == k) for k in [-1, 1]])
        ),
        "predictions": details,
        "distributions": summary,
        "excluded_master_uncertain": sorted(exclude),
        "formal_era_classifier_validated": False,
        "limitations": [
            "Two heldout artists cannot establish era generalization.",
            "Modern training uses two artists; genre, performance and mastering remain confounded.",
            "Quiet-frame energy is not isolated noise.",
            "MP3 source/mastering quality affects measurements.",
            "Code Monkey 2006 demo is outside the pre-2000 cohort.",
        ],
    }
    (ROOT / "reports/era_probe.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "train_tracks",
                    "heldout_tracks",
                    "heldout_accuracy",
                    "heldout_balanced_accuracy",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
