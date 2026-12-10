# Recorded pilot results

These are **historical measurements**, not results from the repository cleanup.
The complete machine-readable record is [final_summary.json](../reports/pilot/final_summary.json).
The relevant listening versions used corrected inference text and the earlier adapters.

| Measurement | Clean LoRA | Era LoRA |
| --- | ---: | ---: |
| Fixed-noise diagnostic loss, before → after | 0.877 → 0.617 | 0.912 → 0.635 |
| Training steps | 60 | 60 |
| 500 ms seam RMS jump, B minus A | +8.74 dB | +5.98 dB |
| Median absolute F0 error vs. guide | 394 cents | 364 cents |
| ASR WER proxy | 0.913 | 0.870 |
| Final B PCM equal to baseline | Yes | Yes |

Lower loss shows fitting on the small training set. A smaller RMS jump is not a
perceptual verdict. ASR and autocorrelation F0 on separated vocals are screening
proxies, not human ground truth. No blind listening result is claimed.

The original baseline's F0 proxy was about 27 cents. Guide retention in the
adapter outputs was weak. The frozen MERT + ridge era classifier got **1/6**
held-out tracks correct (balanced accuracy **0.125**), so it does not establish
era generalization. It is separate from Module 3's Music4All experiment.

## Preservation

The listening files were 24.0 s, 44.1 kHz, stereo PCM16.
The final B PCM SHA-256 was:

```text
41f48e2e0c6c5bdbf38bc6c1a879e69362c9843688785983fdcfaddd511f25b4
```

A had zero clipped samples after local peak adjustment. Three maximum-value
samples already present in B were preserved. Raw decoder B was not bit-exact;
final equality came from copying B. Zero postprocessing delay compensation
does not mean model latency was measured as zero.

## Unfinished

1. Retrain both adapters after rebuilding official text conditioning.
2. Replace or clear tracks with conflicting rights signals, and expand artist diversity.
3. Verify recording years and word/beat/section alignment.
4. Add random 2/4/8-bar masks, calibrated noise and the uniform-target ablation.
5. Evaluate multiple seeds, melody/lyric retention, listening quality and era leakage.

The archived validation says `passed: true` for engineering checks and
`formal_goal_passed: false` for the research goal.
