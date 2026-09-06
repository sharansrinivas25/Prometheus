"""Every experiment reported in the README. Writes results/experiments.json.

Roughly 45 minutes on two CPU cores. Results are written after each section, so
an interrupted run still leaves usable output.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from prometheus.base import CharDataset, load_checkpoint
from prometheus.corpora import ADAPTER_DOMAINS, BASE_DOMAIN, load_all
from prometheus.finetune import (
    TuneConfig, evaluate_loss, finetune_full, finetune_lora, optimiser_state_bytes,
)
from prometheus.lora import (
    LoRAConfig, inject_lora, lora_modules, merge_adapter, parameter_summary,
    total_parameters, trainable_parameters,
)
from prometheus.serving import AdapterServer, benchmark_swap, memory_comparison

RESULTS = Path("results")
CKPT = RESULTS / "base.pt"
TUNE = TuneConfig(steps=400, batch_size=16, lr=1e-3, eval_every=100, eval_batches=15)


def save(out: dict) -> None:
    (RESULTS / "experiments.json").write_text(json.dumps(out, indent=2, default=float))


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    t_start = time.time()
    out: dict = {"tune": {"steps": TUNE.steps, "batch_size": TUNE.batch_size, "lr": TUNE.lr}}

    base, tok = load_checkpoint(CKPT)
    domains = load_all()
    block = base.config.block_size
    ds = {n: CharDataset(d.text, tok, block) for n, d in domains.items()}

    out["base"] = {
        "params": total_parameters(base),
        "non_embedding": base.num_params(),
        "vocab_size": tok.vocab_size,
        "config": base.config.to_dict(),
        "pretrained_on": BASE_DOMAIN,
        "loss": {n: evaluate_loss(base, d, 25) for n, d in ds.items()},
    }
    print(f"base model {total_parameters(base):,} params")
    print("  base losses:", {k: round(v, 3) for k, v in out["base"]["loss"].items()})
    save(out)

    # ---- 1. parameter and memory cost by rank ----------------------------
    print("\n1. parameter cost by rank")
    rows = []
    for r in (1, 2, 4, 8, 16, 32):
        adapted = inject_lora(base, LoRAConfig(r=r))
        s = parameter_summary(adapted)
        rows.append({"r": r, **s, "n_lora_layers": len(lora_modules(adapted)),
                     "optimiser_bytes": optimiser_state_bytes(adapted)})
        print(f"   r={r:<3} {s['trainable']:>8,} trainable ({s['trainable_pct']:.2f}%)")
    full_opt = total_parameters(base) * 4 * 3
    out["parameter_cost"] = {"by_rank": rows, "full_finetune_trainable": total_parameters(base),
                             "full_finetune_optimiser_bytes": full_opt}
    save(out)

    # ---- 2. quality and forgetting, per domain ---------------------------
    print("\n2. LoRA vs full fine-tuning on each domain")
    base_shakespeare = out["base"]["loss"][BASE_DOMAIN]
    adapters, per_domain = {}, []
    for domain in ADAPTER_DOMAINS:
        base_target = out["base"]["loss"][domain]
        lora_model, adapter, lr_res = finetune_lora(
            base, ds[domain], LoRAConfig(r=8), TUNE, domain=domain)
        full_model, f_res = finetune_full(base, ds[domain], TUNE)
        adapters[domain] = adapter

        row = {
            "domain": domain,
            "base_target_loss": base_target,
            "base_source_loss": base_shakespeare,
            "lora": {
                "target_loss": lr_res.final_loss,
                "source_loss": evaluate_loss(lora_model, ds[BASE_DOMAIN], 25),
                "trainable": lr_res.trainable, "seconds": lr_res.seconds,
            },
            "full": {
                "target_loss": f_res.final_loss,
                "source_loss": evaluate_loss(full_model, ds[BASE_DOMAIN], 25),
                "trainable": f_res.trainable, "seconds": f_res.seconds,
            },
        }
        for k in ("lora", "full"):
            row[k]["learned"] = base_target - row[k]["target_loss"]
            row[k]["forgotten"] = row[k]["source_loss"] - base_shakespeare
        per_domain.append(row)
        print(f"   {domain:<11} lora: learned {row['lora']['learned']:+.3f} "
              f"forgot {row['lora']['forgotten']:+.3f} | "
              f"full: learned {row['full']['learned']:+.3f} "
              f"forgot {row['full']['forgotten']:+.3f}", flush=True)
    out["per_domain"] = per_domain
    save(out)

    # ---- 3. rank ablation on a near and a far domain ----------------------
    print("\n3. rank ablation")
    rank_rows = []
    for domain in ("austen", "python"):
        for r in (1, 2, 4, 8, 16, 32):
            m, _, res = finetune_lora(base, ds[domain], LoRAConfig(r=r), TUNE, domain=domain)
            rank_rows.append({
                "domain": domain, "r": r, "trainable": res.trainable,
                "target_loss": res.final_loss,
                "source_loss": evaluate_loss(m, ds[BASE_DOMAIN], 20),
                "learned": out["base"]["loss"][domain] - res.final_loss,
            })
            print(f"   {domain:<8} r={r:<3} loss {res.final_loss:.3f} "
                  f"({rank_rows[-1]['learned']:+.3f})", flush=True)
    out["rank_ablation"] = rank_rows
    save(out)

    # ---- 4. which layers to adapt ----------------------------------------
    print("\n4. target module ablation (austen, rank 8)")
    targets = {
        "attention only": ("qkv", "proj"),
        "mlp only": ("fc",),
        "attention + mlp": ("qkv", "proj", "fc"),
    }
    mod_rows = []
    for label, mods in targets.items():
        cfg = LoRAConfig(r=8, target_modules=mods)
        m, _, res = finetune_lora(base, ds["austen"], cfg, TUNE, domain="austen")
        mod_rows.append({"targets": label, "modules": list(mods), "trainable": res.trainable,
                         "target_loss": res.final_loss,
                         "source_loss": evaluate_loss(m, ds[BASE_DOMAIN], 20)})
        print(f"   {label:<18} {res.trainable:>7,} params  loss {res.final_loss:.3f}", flush=True)
    out["module_ablation"] = mod_rows
    save(out)

    # ---- 5. merging: identical output, and what it costs at inference -----
    print("\n5. merge equivalence and inference cost")
    m, adapter, _ = finetune_lora(base, ds["austen"], LoRAConfig(r=8), TUNE, domain="austen")
    idx = torch.randint(0, tok.vocab_size, (1, 64))

    def timed(model, repeats=30):
        with torch.no_grad():
            for _ in range(5):
                model(idx)
            t0 = time.perf_counter()
            for _ in range(repeats):
                model(idx)
        return (time.perf_counter() - t0) / repeats * 1000

    with torch.no_grad():
        before = m(idx)[0].clone()
    unmerged_ms = timed(m)
    merge_adapter(m)
    merged_ms = timed(m)
    with torch.no_grad():
        after = m(idx)[0].clone()
    out["merging"] = {
        "max_abs_difference": (before - after).abs().max().item(),
        "unmerged_ms": unmerged_ms, "merged_ms": merged_ms,
        "overhead_pct": (unmerged_ms - merged_ms) / merged_ms * 100,
    }
    print(f"   max output difference {out['merging']['max_abs_difference']:.2e}")
    print(f"   unmerged {unmerged_ms:.2f} ms vs merged {merged_ms:.2f} ms "
          f"({out['merging']['overhead_pct']:+.1f}%)")
    save(out)

    # ---- 6. serving ------------------------------------------------------
    print("\n6. multi-adapter serving")
    server = AdapterServer(base, tok, LoRAConfig(r=8))
    for a in adapters.values():
        server.register(a)
    swap = benchmark_swap(server, ["base", *adapters.keys()], repeats=40)
    adapter_params = trainable_parameters(inject_lora(base, LoRAConfig(r=8)))
    mem = [memory_comparison(total_parameters(base), adapter_params, n).__dict__
           for n in (1, 2, 4, 10, 50)]
    out["serving"] = {"swap": swap, "memory": mem}
    print(f"   swap {swap['swap_ms_median']:.2f} ms vs full model copy "
          f"{swap['full_model_copy_ms']:.1f} ms ({swap['speedup']:.0f}x)")

    # sample text per adapter, so the adapters are visibly doing something
    samples = {}
    for name in ["base", *adapters.keys()]:
        samples[name] = server.generate("The ", adapter=name, max_new_tokens=180,
                                        temperature=0.8, top_k=40, seed=7).text
    out["samples"] = samples
    out["runtime_seconds"] = round(time.time() - t_start, 1)
    save(out)
    print(f"\nwrote results/experiments.json in {out['runtime_seconds']:.0f}s")


if __name__ == "__main__":
    main()
