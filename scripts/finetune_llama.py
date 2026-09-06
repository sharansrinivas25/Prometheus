"""The same experiment against a real open-source LLM, using HuggingFace PEFT.

The Prometheus package implements LoRA from scratch on a small transformer,
which is what let me measure it properly. This script is the other half: the
same idea applied to Llama 3.2 with the standard tooling, so the numbers can be
checked at a scale that matters.

It is deliberately the *same* protocol as `scripts/run_experiments.py`: fine-tune
on a target domain, then measure loss on both the target and a held-out source
domain, so learning and forgetting are both visible.

    pip install -e ".[llm]"
    huggingface-cli login          # Llama is a gated model; accept the licence
    python scripts/finetune_llama.py --model meta-llama/Llama-3.2-1B --domain austen

Device notes:
  * CUDA        4-bit QLoRA by default, so a 1B model trains in a few GB.
  * Apple MPS   bitsandbytes has no MPS build, so 4-bit is skipped
                automatically and it trains in fp16. A 1B model fits in
                about 8 GB; use --model with a smaller checkpoint if not.
  * CPU         works, slowly. Drop --max-steps to something small first.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_domain_text(name: str) -> str:
    """Reuses the same corpora as the from-scratch experiments."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from prometheus.corpora import load_domain
    return load_domain(name).text


def build_dataset(text: str, tokenizer, block_size: int, limit_chars: int):
    from datasets import Dataset

    ids = tokenizer(text[:limit_chars], return_tensors=None)["input_ids"]
    # pack into fixed-length blocks; causal LM labels are the inputs shifted,
    # which the collator handles, so labels == input_ids here
    blocks = [ids[i:i + block_size] for i in range(0, len(ids) - block_size, block_size)]
    return Dataset.from_dict({"input_ids": blocks, "labels": [list(b) for b in blocks]})


def evaluate_loss(model, dataset, batch_size: int = 2) -> float:
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size)
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            ids = torch.stack([torch.tensor(x) for x in zip(*batch["input_ids"])]).to(device)
            out = model(input_ids=ids, labels=ids)
            total += out.loss.item()
            n += 1
    model.train()
    return total / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--domain", default="austen", help="target domain to adapt to")
    ap.add_argument("--source", default="shakespeare", help="domain to measure forgetting on")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--limit-chars", type=int, default=400_000)
    ap.add_argument("--no-4bit", action="store_true", help="disable QLoRA even on CUDA")
    ap.add_argument("--out", default="results/llama_lora.json")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
    )

    device = pick_device()
    use_4bit = device == "cuda" and not args.no_4bit
    print(f"device: {device}   4-bit: {use_4bit}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict = {"dtype": torch.float16 if device != "cpu" else torch.float32}
    if use_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    if not use_4bit:
        model = model.to(device)

    target_text = load_domain_text(args.domain)
    source_text = load_domain_text(args.source)
    target_ds = build_dataset(target_text, tokenizer, args.block_size, args.limit_chars)
    source_ds = build_dataset(source_text, tokenizer, args.block_size, 60_000)
    print(f"{args.domain}: {len(target_ds)} blocks | {args.source}: {len(source_ds)} blocks")

    print("\nmeasuring the base model before any adaptation")
    base_target = evaluate_loss(model, target_ds)
    base_source = evaluate_loss(model, source_ds)
    print(f"  {args.domain:<12} loss {base_target:.4f}  (ppl {math.exp(base_target):.1f})")
    print(f"  {args.source:<12} loss {base_source:.4f}  (ppl {math.exp(base_source):.1f})")

    peft_config = LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        # the attention projections, the usual choice for a Llama-style block
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, peft_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nLoRA rank {args.r}: {trainable:,} trainable of {total:,} "
          f"({100 * trainable / total:.3f}%)")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="results/llama_run", max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr, warmup_steps=20, logging_steps=25,
            save_strategy="no", report_to=[],
            fp16=(device == "cuda"),
        ),
        train_dataset=target_ds,
    )
    trainer.train()

    print("\nafter fine-tuning")
    tuned_target = evaluate_loss(model, target_ds)
    tuned_source = evaluate_loss(model, source_ds)
    print(f"  {args.domain:<12} {base_target:.4f} -> {tuned_target:.4f}  "
          f"(learned {base_target - tuned_target:+.4f})")
    print(f"  {args.source:<12} {base_source:.4f} -> {tuned_source:.4f}  "
          f"(forgot {tuned_source - base_source:+.4f})")

    out = {
        "model": args.model, "device": device, "four_bit": use_4bit,
        "domain": args.domain, "source": args.source,
        "r": args.r, "alpha": args.alpha, "max_steps": args.max_steps,
        "trainable": trainable, "total": total,
        "trainable_pct": 100 * trainable / total,
        "base_target_loss": base_target, "base_source_loss": base_source,
        "tuned_target_loss": tuned_target, "tuned_source_loss": tuned_source,
        "learned": base_target - tuned_target,
        "forgotten": tuned_source - base_source,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    model.save_pretrained(f"results/llama_adapter_{args.domain}")
    print(f"\nwrote {args.out} and the adapter to results/llama_adapter_{args.domain}")


if __name__ == "__main__":
    main()
