"""Command line interface.

    prometheus adapters                       list trained adapters
    prometheus generate "The " --adapter bible
    prometheus compare "The "                 same prompt through every adapter
    prometheus finetune --domain austen --r 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .base import CharDataset, load_checkpoint
from .corpora import ADAPTER_DOMAINS, load_domain
from .finetune import TuneConfig, finetune_lora
from .lora import Adapter, LoRAConfig
from .serving import BASE, AdapterServer

ADAPTER_DIR = Path("results/adapters")


def load_server(ckpt: str, r: int = 8) -> AdapterServer:
    base, tok = load_checkpoint(ckpt)
    server = AdapterServer(base, tok, LoRAConfig(r=r))
    if ADAPTER_DIR.exists():
        for p in sorted(ADAPTER_DIR.glob("*.pt")):
            adapter = Adapter.load(p)
            if adapter.config.r == r:
                server.register(adapter)
    return server


def cmd_adapters(args) -> None:
    server = load_server(args.ckpt, args.r)
    if not server.adapters:
        print(f"no rank-{args.r} adapters in {ADAPTER_DIR}. Train one with: "
              f"prometheus finetune --domain austen")
        return
    print(f"base model: {args.ckpt}")
    for name, state in sorted(server.adapters.items()):
        n = sum(v.numel() for v in state.values())
        print(f"  {name:<12} {n:>8,} parameters  {n * 4 / 1024:>7.0f} KB")


def cmd_generate(args) -> None:
    server = load_server(args.ckpt, args.r)
    out = server.generate(args.prompt, adapter=args.adapter, max_new_tokens=args.tokens,
                          temperature=args.temperature, top_k=args.top_k, seed=args.seed)
    print(f"\n--- {out.adapter} ---")
    print(out.text)
    print(f"\n({out.swap_ms:.2f} ms swap, {out.generate_ms:.0f} ms generation)")


def cmd_compare(args) -> None:
    server = load_server(args.ckpt, args.r)
    for name in [BASE, *sorted(server.adapters)]:
        out = server.generate(args.prompt, adapter=name, max_new_tokens=args.tokens,
                              temperature=args.temperature, top_k=args.top_k, seed=args.seed)
        print(f"\n=== {name} ({out.swap_ms:.2f} ms swap) ===")
        print(out.text)


def cmd_finetune(args) -> None:
    base, tok = load_checkpoint(args.ckpt)
    domain = load_domain(args.domain)
    ds = CharDataset(domain.text, tok, base.config.block_size)
    print(f"fine-tuning on {domain} at rank {args.r}")
    _, adapter, result = finetune_lora(
        base, ds, LoRAConfig(r=args.r), TuneConfig(steps=args.steps), domain=args.domain,
        verbose=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    path = ADAPTER_DIR / f"{args.domain}-r{args.r}.pt"
    adapter.save(path)
    print(f"\n{result.trainable:,} parameters trained in {result.seconds:.0f}s")
    print(f"final loss {result.final_loss:.4f} -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="prometheus",
                                 description="LoRA fine-tuning and multi-adapter serving")
    ap.add_argument("--ckpt", default="results/base.pt")
    ap.add_argument("--r", type=int, default=8)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("adapters", help="list available adapters")
    p.set_defaults(func=cmd_adapters)

    p = sub.add_parser("generate", help="generate with one adapter")
    p.add_argument("prompt")
    p.add_argument("--adapter", default=BASE)
    p.add_argument("--tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("compare", help="same prompt through every adapter")
    p.add_argument("prompt")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("finetune", help="train a new adapter")
    p.add_argument("--domain", default="austen", choices=list(ADAPTER_DOMAINS))
    p.add_argument("--steps", type=int, default=400)
    p.set_defaults(func=cmd_finetune)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
