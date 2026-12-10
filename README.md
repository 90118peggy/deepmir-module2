# DeepMIR · Module 2

**Clean vs. era-augmented Repaint LoRA for ACE-Step 1.5.**

This repository contains a small, completed engineering pilot: train two adapters,
regenerate a 12-second A section, and join it to an unchanged 12-second B excerpt.
The experiment ran, but **musical quality and era control are not validated**.

## Start here

| I want to… | Read / run |
| --- | --- |
| Understand clean LoRA and the vintage processing | [Method](docs/METHOD.md) |
| See what was measured and what failed | [Results](docs/RESULTS.md) |
| Inspect the code without downloading models | Quick start below |
| Restore the experiment and run a stage | [Reproduction guide](docs/REPRODUCE.md) |
| Check data, licenses and missing assets | [Data and assets](docs/DATA.md) |
| Find a particular implementation | [Script map](scripts/README.md) |

## Quick start — no models or audio required

Python 3.10+ is enough for these read-only checks:

```bash
python run_module2.py status
python run_module2.py check
python run_module2.py render --arm clean --official-text --dry-run
python -m unittest discover -s tests -v
```

`check` checks the **saved report hashes and source syntax**. It does not run
training, listen to audio, or re-verify B without the original WAVs.
`doctor` lists local dependencies and assets; a fresh clone is expected to report
missing items. It never downloads them.

## What is compared?

| Arm | Protected training context | Regenerated target |
| --- | --- | --- |
| Clean LoRA | Original middle | Original left and right |
| Era LoRA | Aged middle | Original left and right |

Both arms use the same base model, ten clips, 60 steps and seed 3029.
The middle of the era target is the **same aged audio** used as context.
Aging uses measured EQ, saturation, stereo width and loudness targets from older
recordings. It does not directly request an older-sounding A.

The demo uses a soft melody guide plus repaint conditioning. At final assembly,
B is copied from the baseline PCM. **Final B equality is an assembly guarantee,
not proof that the model reconstructed B exactly.**

## Repository layout

```text
run_module2.py          one command-line entry point
scripts/               readable, stage-specific implementation
docs/                  method, results, reproduction and data notes
reports/pilot/         immutable records from the original experiment
tests/                 offline CLI, path and integrity checks
env.example            local asset path settings
asset_index.json       recorded upstream revisions and asset hashes
requirements-observed.txt   versions recorded in the pilot
```

New runs write to ignored `data/`, `outputs/` and `reports/` paths; the saved
`reports/pilot/` records stay separate.

## Current limits

- Only ten training tracks from two main artists; licensing metadata conflicts affect nine tracks.
- The adapters used the earlier lyric format. Later inference used corrected
  official formatting, but **the adapters were not retrained**.
- Melody/lyric retention was weak; the small era classifier got only 1/6 held-out
  tracks correct.
- Full data curation, random bar masks, noise calibration, ablations and listening
  tests remain unfinished.

Audio, complete third-party lyrics, model weights and adapters are excluded.
This is a Module 2 pilot, not a Lyra paper reproduction. See [provenance](docs/PROVENANCE.md).
