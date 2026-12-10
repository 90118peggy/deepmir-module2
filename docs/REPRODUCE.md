# Reproduction guide

## 1. Inspect a fresh clone

```bash
python run_module2.py --help
python run_module2.py status
python run_module2.py check
python -m unittest discover -s tests -v
python run_module2.py doctor
```

The first four commands need only Python's standard library. Doctor exits with
code 2 when assets or packages are missing; this is expected on a fresh clone.
These checks do not download anything or rerun the model.

## 2. Restore an experiment environment

Full model execution was recorded on Linux/Python 3.12 with CPU BF16.
[requirements-observed.txt](../requirements-observed.txt) records package versions;
it is **not a complete lockfile or a fresh-install guarantee**. PyTorch CPU wheels
require their appropriate package index. Use the pinned upstream ACE-Step
environment instructions and install compatible dependencies in a separate venv.

Set paths before running model stages. See [env.example](../env.example).
Relative paths resolve against this repository, not your current shell directory.

| Variable | Expected contents |
| --- | --- |
| DEEPMIR_ACE_REPO | ACE-Step source checkout at the recorded commit |
| DEEPMIR_MODEL_ROOT | Directory containing checkpoints/acestep-v15-base, vae, Qwen3-Embedding-0.6B |
| DEEPMIR_SILENCE | Official silence_latent.pt |
| DEEPMIR_BASELINE_WAV | Exact original 24-second classroom baseline |
| DEEPMIR_GUIDE_WAV | Exact 12-second melody guide |
| DEEPMIR_FMA_METADATA | Locally obtained tracks.csv |

Default paths are repository-relative. The optional DEEPMIR_REFERENCE_ROOT
retains compatibility with the older experiment layout when explicitly set.
The model and guide revisions/hashes are in [asset_index.json](../asset_index.json).
Model inference uses local files; model and data downloads are separate scripts.

Training also requires the original local manifests, selected lyrics and caches.
They are not reconstructible from the sanitized reports alone. See [Data](DATA.md)
before obtaining or reusing training audio. Do not treat the archived candidate
list as a rights-cleared corpus.

## 3. Run one stage at a time

For an authorized, restored dataset:

```bash
python run_module2.py prepare --dry-run
python run_module2.py prepare
```

Preparation runs wave, VAE, text and decoder-condition stages, then demo
preparation. It preserves the historical text path for auditability.
For future corrected training, explicitly repair the cache:

```bash
python run_module2.py repair-training-text
python run_module2.py train --arm clean --official-text
python run_module2.py train --arm aged --official-text
```

**Corrected training is provided as a future workflow. It has not been model-tested
during this cleanup and was not completed in the original pilot.**

To reproduce the recorded listening variants with the old adapters:

```bash
python run_module2.py prepare-official-text
python run_module2.py render --arm clean --official-text
python run_module2.py render --arm aged --official-text
python run_module2.py verify --official-text
```

Here `--official-text` changes inference conditioning; it does not repair weights.
After actually completing corrected training, render with both
`--official-text --adapter-official`. The corrected-adapter validation path is
not covered by the historical `verify` command; do not report it as validated.

`--dry-run` is available for every stage that executes scripts and prints the
commands without loading models. `status` distinguishes archived records from
current local outputs. Model stages stop early when required assets are missing.
Completed training/render directories are not overwritten.

## 4. Outputs and diagnostics

Raw audio: `outputs/demo_<arm>_official/raw_decoder_float_48k.wav`.

Listening files:

- `outputs/DeepMIR-01-clean-LoRA-24s-official-text.wav`
- `outputs/DeepMIR-02-era-LoRA-24s-official-text.wav`

New reports go directly under `reports/`; the immutable pilot is under
`reports/pilot/`. For pitch/lyric screening, run the separate
`scripts/analyze_demo.py` with the same `--arm` and `--official-text` options.
It needs local ASR/separation assets; Demucs may retrieve weights if absent.
No model, data download, training or rendering was performed for this cleanup.
