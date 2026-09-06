"""Pretrain the base model on Shakespeare.

This is the frozen model everything else adapts. Trained on one domain only,
with a vocabulary covering all five, so the adapters have somewhere to start
and something to forget.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from prometheus.base import CharDataset, GPT, GPTConfig, save_checkpoint
from prometheus.corpora import BASE_DOMAIN, load_all, shared_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-iters", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="results/base.pt")
    args = ap.parse_args()

    torch.manual_seed(1337)
    domains = load_all()
    tok = shared_tokenizer(domains)
    print(f"shared vocabulary: {tok.vocab_size} characters")

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                    dropout=0.1)
    model = GPT(cfg)
    print(f"base model: {model.num_params():,} non-embedding parameters")

    ds = CharDataset(domains[BASE_DOMAIN].text, tok, cfg.block_size)
    print(f"pretraining on {BASE_DOMAIN}: {ds}")

    opt = model.configure_optimizer(0.1, args.lr, (0.9, 0.95))
    warmup = 100
    history, best, t0 = [], float("inf"), time.time()

    for it in range(args.max_iters + 1):
        # linear warmup then cosine decay
        if it < warmup:
            lr = args.lr * (it + 1) / warmup
        else:
            p = (it - warmup) / max(1, args.max_iters - warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
        for g in opt.param_groups:
            g["lr"] = lr

        if it % 250 == 0 or it == args.max_iters:
            model.eval()
            with torch.no_grad():
                def mean_loss(split):
                    tot = 0.0
                    for _ in range(20):
                        x, y = ds.get_batch(split, 32)
                        tot += model(x, targets=y)[1].item()
                    return tot / 20
                tr, va = mean_loss("train"), mean_loss("val")
            model.train()
            print(f"iter {it:5d} | train {tr:.4f} | val {va:.4f} | {(time.time()-t0)/60:.1f} min",
                  flush=True)
            history.append({"iter": it, "train": tr, "val": va})
            if va < best:
                best = va
                save_checkpoint(args.out, model, tok, it, va, history)

        if it == args.max_iters:
            break
        x, y = ds.get_batch("train", args.batch_size)
        opt.zero_grad(set_to_none=True)
        model(x, targets=y)[1].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    Path("results/base_history.json").write_text(json.dumps(history, indent=2))
    print(f"done in {(time.time()-t0)/60:.1f} min | best val {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
