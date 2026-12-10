"""Matched real CPU Repaint LoRA prechecks on ten newly sourced vocal recordings."""

import argparse, importlib.util, time
from runtime import *
from peft import LoraConfig, get_peft_model
from acestep.models.base.modeling_acestep_v15_base import (
    AceStepConditionGenerationModel,
)

spec = importlib.util.spec_from_file_location(
    "official_sampling", UPSTREAM / "acestep/training_v2/timestep_sampling.py"
)
sampling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampling)


def loss_for(model, batch, index, diagnostic=False):
    if diagnostic:
        torch.manual_seed(SEED + 100000 + index)
    target = batch["target_latents"]
    noise = torch.randn_like(target)
    if diagnostic:
        t = torch.full((1,), 0.5, dtype=DTYPE)
        hs = batch["encoder_hidden_states"]
    else:
        hs = sampling.apply_cfg_dropout(
            batch["encoder_hidden_states"], model.null_condition_emb, 0.15
        )
        t, _ = sampling.sample_timesteps(
            1, "cpu", DTYPE, timestep_mu=-0.4, timestep_sigma=1, use_meanflow=False
        )
    xt = t[:, None, None] * noise + (1 - t[:, None, None]) * target
    with torch.autocast("cpu", dtype=DTYPE):
        pred = model.decoder(
            hidden_states=xt,
            timestep=t,
            timestep_r=t,
            attention_mask=batch["attention_mask"],
            encoder_hidden_states=hs,
            encoder_attention_mask=batch["encoder_attention_mask"],
            context_latents=batch["context_latents"],
        )[0]
        loss = torch.nn.functional.mse_loss(pred.float(), (noise - target).float())
    return loss


def diagnostic(model, batches):
    model.eval()
    with torch.no_grad():
        values = [float(loss_for(model, b, i, True)) for i, b in enumerate(batches)]
    return {"per_song": values, "mean": sum(values) / len(values)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["clean", "aged"], required=True)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--official-text", action="store_true")
    a = p.parse_args()
    setup()
    start = time.time()
    out = (
        ROOT
        / "outputs"
        / (f"lora_{a.arm}_{a.steps}steps" + ("_official" if a.official_text else ""))
    )
    out.mkdir(exist_ok=False)
    rows = json.loads((ROOT / "data/precheck_ten.json").read_text())
    assert len(rows) == 10
    batches = [
        torch.load(
            ROOT
            / ("data/train_cache_official" if a.official_text else "data/train_cache")
            / f"{r['id']}_{a.arm}_batch.pt",
            weights_only=True,
        )
        for r in rows
    ]
    model = AceStepConditionGenerationModel.from_pretrained(
        str(BASE / "checkpoints/acestep-v15-base"),
        local_files_only=True,
        torch_dtype=DTYPE,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.requires_grad_(False)
    model.decoder = get_peft_model(
        model.decoder,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    model.decoder.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01)
    before = diagnostic(model, batches)
    print("before", before["mean"], flush=True)
    model.train()
    log = []
    actual = {}

    def hook(module, args, kwargs):
        if actual:
            return
        context = kwargs["context_latents"]
        requested = batches[0]["context_latents"]
        actual.update(
            context_shape=list(context.shape),
            equals_cached_context=bool(torch.equal(context, requested)),
            mask_values=[float(context[0, i, 64]) for i in [0, 99, 100, 199, 200, 299]],
            source_B_equals_target_B=bool(
                torch.equal(
                    context[:, 100:200, :64], batches[0]["target_latents"][:, 100:200]
                )
            ),
        )
        assert actual["equals_cached_context"] and actual["source_B_equals_target_B"]

    h = model.decoder.register_forward_pre_hook(hook, with_kwargs=True)
    for step in range(a.steps):
        torch.manual_seed(SEED + step)
        optim.zero_grad(set_to_none=True)
        b = batches[step % 10]
        loss = loss_for(model, b, step)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("non-finite gradient")
        optim.step()
        log.append(
            {
                "step": step + 1,
                "id": rows[step % 10]["id"],
                "loss": float(loss),
                "preclip_grad_norm": float(norm),
            }
        )
        if (step + 1) % 10 == 0:
            print(
                "step",
                step + 1,
                "loss",
                float(loss),
                "seconds",
                round(time.time() - start, 1),
                flush=True,
            )
    h.remove()
    after = diagnostic(model, batches)
    model.decoder.save_pretrained(out, safe_serialization=True)
    report = {
        "status": "REAL_TEN_SONG_REPAINT_LORA_PRECHECK_TRAINED",
        "arm": a.arm,
        "official_text_format": a.official_text,
        "steps": a.steps,
        "seed": SEED,
        "rank": 16,
        "alpha": 32,
        "lr": 1e-4,
        "cfg_dropout": 0.15,
        "loss_region": "all target latents, including protected composite B",
        "model_commit": "ca1e85fe9430179831e6bc6be790c332190a3866",
        "checkpoint_revision": "e432212fec32b8965a14ffa57ae653438d6abd14",
        "torch": torch.__version__,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "dataset_ids": [r["id"] for r in rows],
        "data_label_status": "official words + independent ASR agreement; automatic timing/sections not human audited",
        "before": before,
        "after": after,
        "diagnostic_loss_decreased": after["mean"] < before["mean"],
        "diagnostic_noise": "same per-song seed and t=0.5 before and after; training uses random logit-normal times and noise",
        "actual_training_decoder_input": actual,
        "training_log": log,
        "seconds": time.time() - start,
        "peak_rss_mb": rss(),
        "formal_scale_training_complete": False,
        "era_quality_validated": False,
    }
    write_json(out / "training.json", report)
    print("after", after["mean"], "saved", out, flush=True)


if __name__ == "__main__":
    main()
