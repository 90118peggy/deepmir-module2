# Method

## Question

Does training with older-sounding context help repaint generation handle a
production contrast? Clean LoRA controls for ordinary repaint fine-tuning.
Neither arm is Module 3's text-only A0: both receive context at demo inference.

## Training example

Each clip is 12 seconds. The fixed middle interval is 4–8 seconds.

```text
                      0–4 s       4–8 s          8–12 s
Source                silence     protected      silence
Repaint mask          1           0              1
Clean target          original    original       original
Era target            original    aged           original
```

For the era arm, the protected source and target contain the same aged middle.
The generated flanks keep their original production style in the target.
Training therefore does not directly instruct A to become vintage.

The VAE operates at 48 kHz stereo, producing 300 × 64 latent features.
Protected latent frames are [100:200). Source and mask concatenate to 300 × 128.
Flow matching predicts noise minus target; MSE covers **all target latents**.

## Empirical augmentation

Sample an artist uniformly, then one of that artist's older reference clips.
Use that clip's joint feature vector:

- 29 one-third-octave LTAS bands; 513-tap centered FIR; EQ limited to ±12 dB.
- Tanh saturation fitted to crest factor; drive 0.01–10.
- Side/mid scaling 0.05–4.
- LUFS matching with gain limited to ±18 dB, followed by local clipping protection.

No artificial hiss is added. Quiet musical frames do not isolate a noise floor.
Feature residuals are saved; dynamics and stereo targets were not all matched.
These operations do not control harmony, instrumentation or groove.

## Model settings

| Setting | Recorded value |
| --- | --- |
| Base | ACE-Step 1.5, frozen |
| Adapter | Decoder q/k/v/o attention projections |
| LoRA | Rank 16, alpha 32, dropout 0 |
| Trainable parameters | 11,010,048 |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01 |
| Gradient clipping / CFG dropout | 1.0 / 0.15 |
| Schedule | 60 steps per arm; seed 3029 |
| Execution | CPU BF16; VAE FP32; gradient checkpointing |

## Demo inference

A: 12-second original English guide, 160 BPM, E major, fixed supplied lyrics.
B: the existing 12-second Jonathan Coulton *Code Monkey* (2006) excerpt.
The hybrid cover + repaint path is a project extension, not hard MIDI locking.

Both arms use 50 Euler steps, CFG 7, cover strength 0.85 and repaint injection 1.
Raw 48 kHz decoder audio is retained. Only A is resampled to 44.1 kHz and
peak-adjusted if needed. Final B is copied as PCM16, with no crossfade,
whole-file normalization or B resampling.

Code: [preparation](../scripts/prepare_selected.py),
[augmentation](../scripts/augment.py), [training](../scripts/train_lora.py),
[inference](../scripts/infer_demo.py), [assembly](../scripts/decode_demo.py).
