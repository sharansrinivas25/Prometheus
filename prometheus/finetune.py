"""Fine-tuning, for both LoRA and the full-model baseline.

One loop serves both: it optimises whatever has ``requires_grad``. That is
deliberate, because the comparison is only fair if the two runs differ in
exactly one thing, which parameters are trainable, and share everything else
(schedule, batches, clipping, seed).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import torch

from .base import CharDataset, GPT
from .lora import Adapter, LoRAConfig, adapter_state_dict, inject_lora, trainable_parameters


@dataclass
class TuneConfig:
    steps: int = 600
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    warmup: int = 30
    grad_clip: float = 1.0
    eval_every: int = 100
    eval_batches: int = 20
    seed: int = 0


@dataclass
class TuneResult:
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0
    trainable: int = 0
    optimiser_state_bytes: int = 0

    @property
    def final_loss(self) -> float:
        return self.history[-1]["val"] if self.history else float("nan")


def optimiser_state_bytes(model: torch.nn.Module) -> int:
    """Memory AdamW needs beyond the weights themselves.

    Adam keeps two running averages per *trainable* parameter, plus the
    gradient. So the training-time overhead is about 3 x trainable x 4 bytes,
    and it is the real reason LoRA lets you fine-tune a model that would
    otherwise not fit: the frozen weights need no gradient, no momentum and no
    variance term.
    """
    return trainable_parameters(model) * 4 * 3


@torch.no_grad()
def evaluate_loss(model: GPT, dataset: CharDataset, batches: int = 20,
                  batch_size: int = 32, split: str = "val") -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    for _ in range(batches):
        x, y = dataset.get_batch(split, batch_size)
        total += model(x, targets=y)[1].item()
    if was_training:
        model.train()
    return total / batches


def finetune(model: GPT, dataset: CharDataset, config: TuneConfig | None = None,
             label: str = "", verbose: bool = False) -> TuneResult:
    """Train whatever is trainable. Returns history and cost."""
    config = config or TuneConfig()
    torch.manual_seed(config.seed)

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("nothing to train: every parameter is frozen")
    opt = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay,
                            betas=(0.9, 0.95))

    result = TuneResult(trainable=trainable_parameters(model),
                        optimiser_state_bytes=optimiser_state_bytes(model))
    model.train()
    t0 = time.perf_counter()

    for step in range(config.steps + 1):
        if step < config.warmup:
            lr = config.lr * (step + 1) / config.warmup
        else:
            p = (step - config.warmup) / max(1, config.steps - config.warmup)
            lr = config.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
        for g in opt.param_groups:
            g["lr"] = lr

        if step % config.eval_every == 0 or step == config.steps:
            val = evaluate_loss(model, dataset, config.eval_batches)
            result.history.append({"step": step, "val": val, "lr": lr})
            if verbose:
                print(f"  {label:<18} step {step:5d} | val {val:.4f}", flush=True)

        if step == config.steps:
            break
        x, y = dataset.get_batch("train", config.batch_size)
        opt.zero_grad(set_to_none=True)
        model(x, targets=y)[1].backward()
        torch.nn.utils.clip_grad_norm_(params, config.grad_clip)
        opt.step()

    result.seconds = time.perf_counter() - t0
    model.eval()
    return result


def finetune_lora(base: GPT, dataset: CharDataset, lora_config: LoRAConfig,
                  tune_config: TuneConfig | None = None, domain: str = "",
                  verbose: bool = False) -> tuple[GPT, Adapter, TuneResult]:
    """Inject an adapter, train only it, and return the adapter as an artefact."""
    model = inject_lora(base, lora_config)
    result = finetune(model, dataset, tune_config, label=f"lora r={lora_config.r}",
                      verbose=verbose)
    adapter = Adapter(
        name=f"{domain}-r{lora_config.r}", domain=domain, config=lora_config,
        state=adapter_state_dict(model),
        metrics={"final_loss": result.final_loss, "seconds": result.seconds,
                 "trainable": result.trainable},
    )
    return model, adapter, result


def finetune_full(base: GPT, dataset: CharDataset, tune_config: TuneConfig | None = None,
                  verbose: bool = False) -> tuple[GPT, TuneResult]:
    """The baseline: update every weight in the model."""
    model = copy.deepcopy(base)
    for p in model.parameters():
        p.requires_grad = True
    return model, finetune(model, dataset, tune_config, label="full", verbose=verbose)
