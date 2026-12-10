# Script map

Use [run_module2.py](../run_module2.py) as the normal entry point.

| Stage | Implementation | Purpose |
| --- | --- | --- |
| Paths and local checks | project_paths.py, project_checks.py | No ML imports or network calls |
| Features | features.py, mert_features.py | Production measurements and MERT embeddings |
| Augmentation | augment.py | Match an empirical joint target |
| Training inputs | prepare_selected.py | Clean/composite pairs, VAE, text, mask |
| Demo inputs | prepare_demo.py | Melody guide and original B |
| Text repair | prepare_official_text.py, repair_training_conditions.py | Inference / future training correction |
| Training | train_lora.py | Frozen base + decoder attention LoRA |
| Generation | infer_demo.py | Hybrid cover + repaint |
| Assembly | decode_demo.py | Save raw output; copy final B PCM |
| Validation | validate.py, analyze_demo.py, era_probe.py | Integrity and diagnostic measurements |
| Historical data preparation | find_data.py, extra_data.py, fetch_extra_fast.py, curate_manifest.py, fma_range.py | Candidate collection, not a cleared corpus |
| Lyrics and auditing | fetch_reference_text.py, transcribe_context.py, select_lyric_clips.py, rights_audit.py | Automatic screening and source audit |
| Optional model assets | download_models.py, download_asr_base.py | Explicit downloads |
| Detailed report | make_report.py | Build a report from a completed local run |

The fixed crop, training size and frame boundaries reproduce the small pilot.
They are not a general dataset-training API. A separate experiment should define
its own validated manifest and evaluation protocol.
