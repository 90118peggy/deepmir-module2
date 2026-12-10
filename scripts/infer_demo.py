"""Matched guide-conditioned cover + repaint; original B latents protected at every step."""

import argparse, time
from runtime import *
from peft import PeftModel
from acestep.models.base.modeling_acestep_v15_base import (
    AceStepConditionGenerationModel,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["clean", "aged"], required=True)
    p.add_argument("--train-steps", type=int, default=60)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--official-text", action="store_true")
    p.add_argument("--adapter-official", action="store_true")
    a = p.parse_args()
    if a.adapter_official and not a.official_text:
        p.error("--adapter-official requires --official-text")
    setup()
    start = time.time()
    out = (
        ROOT
        / "outputs"
        / (
            f"demo_{a.arm}"
            + (
                "_official_trained"
                if a.adapter_official
                else "_official" if a.official_text else ""
            )
        )
    )
    out.mkdir(exist_ok=a.retry_failed)
    inputs = ROOT / "data/demo"
    if (out / "generated_latents.pt").exists():
        raise FileExistsError("Completed render must not be overwritten")
    model = AceStepConditionGenerationModel.from_pretrained(
        str(BASE / "checkpoints/acestep-v15-base"),
        local_files_only=True,
        torch_dtype=DTYPE,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).eval()
    adapter = (
        ROOT
        / "outputs"
        / (
            f"lora_{a.arm}_{a.train_steps}steps"
            + ("_official" if a.adapter_official else "")
        )
    )
    model.decoder = PeftModel.from_pretrained(
        model.decoder, adapter, is_trainable=False
    ).eval()
    source = torch.load(inputs / "B_source_latents.pt", weights_only=True)
    guide = torch.load(inputs / "melody_guide_latents.pt", weights_only=True)
    silence = torch.load(SILENCE, weights_only=True).transpose(1, 2).to(DTYPE)
    src = source.clone()
    src[:, :300] = silence[:, :300]
    mask = torch.zeros_like(src)
    mask[:, :300] = 1
    generate = mask[..., 0].bool()
    with torch.inference_mode(), torch.autocast("cpu", dtype=DTYPE):
        q, _, _ = model.tokenize(guide, silence, torch.ones(1, 600, dtype=DTYPE))
        hints = model.detokenize(q)[:, :600].clone()
        hints[:, 300:] = source[:, 300:]
    checks = {}

    def hook(module, args, kw):
        if checks:
            return
        ctx = kw["context_latents"][:1]
        checks.update(
            shape=list(ctx.shape),
            B_context_equals_original_encoded_B=bool(
                torch.equal(ctx[:, 300:, :64], source[:, 300:])
            ),
            A_context_equals_guide_hints=bool(
                torch.equal(ctx[:, :300, :64], hints[:, :300])
            ),
            mask_A_1_B_0=bool(
                (ctx[:, :300, 64:] == 1).all() and (ctx[:, 300:, 64:] == 0).all()
            ),
        )
        assert all(
            checks[k]
            for k in [
                "B_context_equals_original_encoded_B",
                "A_context_equals_guide_hints",
                "mask_A_1_B_0",
            ]
        )
        torch.save(ctx, out / "actual_decoder_context.pt")

    handle = model.decoder.register_forward_pre_hook(hook, with_kwargs=True)
    kwargs = torch.load(
        inputs / ("official_text.pt" if a.official_text else "text.pt"),
        weights_only=True,
    )
    kwargs["non_cover_text_hidden_states"] = kwargs["text_hidden_states"]
    kwargs["non_cover_text_attention_mask"] = kwargs["text_attention_mask"]
    kwargs.update(
        refer_audio_acoustic_hidden_states_packed=torch.zeros(1, 1, 64, dtype=DTYPE),
        refer_audio_order_mask=torch.zeros(1, dtype=torch.long),
        src_latents=src,
        chunk_masks=mask,
        is_covers=torch.ones(1, dtype=torch.bool),
        silence_latent=silence,
        seed=SEED,
        infer_steps=a.steps,
        diffusion_guidance_scale=7.0,
        audio_cover_strength=0.85,
        precomputed_lm_hints_25Hz=hints,
        repaint_mask=generate,
        clean_src_latents=source,
        repaint_crossfade_frames=0,
        repaint_injection_ratio=1.0,
        infer_method="ode",
        sampler_mode="euler",
        shift=1.0,
        dcw_enabled=False,
        use_progress_bar=True,
    )
    with torch.inference_mode(), torch.autocast("cpu", dtype=DTYPE):
        res = model.generate_audio(**kwargs)
    handle.remove()
    latent = res["target_latents"].cpu()
    assert torch.isfinite(latent).all()
    torch.save(latent, out / "generated_latents.pt")
    write_json(
        out / "generation.json",
        {
            "arm": a.arm,
            "official_text_format": a.official_text,
            "training_uses_legacy_lyric_format": not a.adapter_official,
            "LoRA_loaded": True,
            "adapter_sha256": sha(adapter / "adapter_model.safetensors"),
            "seed": SEED,
            "inference_steps": a.steps,
            "cfg": 7,
            "cover_strength": 0.85,
            "sampler": "Euler",
            "repaint_injection_ratio": 1,
            "crossfade": 0,
            "actual_context": checks,
            "final_B_latents_equal": bool(
                torch.equal(latent[:, 300:], source[:, 300:])
            ),
            "preservation_source": "forced source latent reinjection, not proof of learned preservation",
            "melody_hard_lock": False,
            "official_cover_repaint_plus_hybrid_context_extension": "A uses supplied guide LM hints; B uses actual encoded B; same extension in both arms",
            "seconds": time.time() - start,
            "peak_rss_mb": rss(),
            "model_times": res["time_costs"],
        },
    )
    print("generated", a.arm, flush=True)


if __name__ == "__main__":
    main()
