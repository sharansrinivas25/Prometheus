"""LoRA: Low-Rank Adaptation, implemented directly.

The idea
--------
Fine-tuning changes a weight matrix W into W + dW. LoRA's claim is that dW is
usually *low rank*: the update a single task needs points in far fewer
directions than the matrix has. So instead of storing and training a full dW
(d_out x d_in numbers), factor it:

    dW = B @ A          A is (r, d_in),  B is (d_out, r),  r << min(d_in, d_out)

and train only A and B. For a 192x576 matrix at rank 8 that is 6,144 numbers
instead of 110,592, a 94% reduction.

The forward pass becomes

    y = W x + (alpha / r) * B (A x)

with W frozen. Two details that are easy to get wrong and both matter:

* **B is initialised to zero.** So B @ A starts as exactly zero and the adapted
  model is bit-for-bit the original. Training begins from the pretrained model
  rather than from a random perturbation of it. (A is random; if both were zero
  the gradient would be zero and nothing would ever learn.)

* **The alpha/r scaling** keeps the update's magnitude roughly constant when you
  change r, so a learning rate tuned at rank 8 still works at rank 32. Without
  it, raising the rank silently raises the effective step size too.

Merging
-------
At inference the adapter can be folded into the frozen weight: W' = W + BA*scale.
The result is an ordinary Linear layer, so a merged model costs exactly nothing
extra at inference. The catch is that a merged model serves one adapter; keeping
them separate is what allows swapping per request.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    #: which Linear layers to wrap, matched by attribute name
    target_modules: tuple[str, ...] = ("qkv", "proj", "fc")

    def __post_init__(self) -> None:
        if self.r < 1:
            raise ValueError(f"rank must be >= 1, got {self.r}")

    @property
    def scaling(self) -> float:
        return self.alpha / self.r

    def to_dict(self) -> dict:
        return {"r": self.r, "alpha": self.alpha, "dropout": self.dropout,
                "target_modules": list(self.target_modules)}


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with a trainable low-rank update."""

    def __init__(self, linear: nn.Linear, config: LoRAConfig):
        super().__init__()
        self.linear = linear
        self.r = config.r
        self.scaling = config.scaling
        self.merged = False

        for p in self.linear.parameters():
            p.requires_grad = False

        d_out, d_in = linear.weight.shape
        self.lora_A = nn.Parameter(torch.empty(config.r, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, config.r))
        # Kaiming init on A matches the reference implementation; B stays zero
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.merged:
            return out          # the update already lives inside linear.weight
        # (x @ A^T) @ B^T rather than x @ (B@A)^T: the first goes through an
        # r-dimensional bottleneck, the second materialises the full d_out x d_in
        # matrix on every forward pass.
        return out + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the adapter into the frozen weight. Inference cost drops to zero."""
        if self.merged:
            return
        self.linear.weight += self.delta_weight()
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        self.linear.weight -= self.delta_weight()
        self.merged = False

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"r={self.r}, scaling={self.scaling:g}, merged={self.merged}")


# --------------------------------------------------------------------- #
def inject_lora(model: nn.Module, config: LoRAConfig, inplace: bool = False) -> nn.Module:
    """Replace every targeted nn.Linear with a LoRALinear and freeze the rest."""
    import copy

    if not inplace:
        model = copy.deepcopy(model)
    for p in model.parameters():
        p.requires_grad = False

    replaced = 0

    def walk(module: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in config.target_modules:
                setattr(module, name, LoRALinear(child, config))
                replaced += 1
            else:
                walk(child)

    walk(model)
    if replaced == 0:
        raise ValueError(
            f"no Linear layers matched {config.target_modules}. "
            f"Available: {sorted({n.split('.')[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear)})}"
        )
    model.lora_config = config
    return model


def lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def total_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def parameter_summary(model: nn.Module) -> dict:
    trainable = trainable_parameters(model)
    total = total_parameters(model)
    return {
        "trainable": trainable,
        "total": total,
        "trainable_pct": 100.0 * trainable / total if total else 0.0,
        "adapter_bytes": trainable * 4,
        "full_model_bytes": total * 4,
    }


# --------------------------------------------------------------------- #
def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Just the adapter tensors. This is the whole artefact a fine-tune produces."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()
            if "lora_A" in k or "lora_B" in k}


def load_adapter(model: nn.Module, state: dict[str, torch.Tensor], strict: bool = True) -> nn.Module:
    """Load adapter weights into an already-injected model."""
    current = adapter_state_dict(model)
    if strict:
        missing = set(current) - set(state)
        extra = set(state) - set(current)
        if missing or extra:
            raise ValueError(f"adapter does not fit this model. missing={sorted(missing)[:3]} "
                             f"unexpected={sorted(extra)[:3]}")
        # Names alone are not enough: an adapter trained at a different rank has
        # exactly the same keys and different shapes, and torch would raise a
        # bare RuntimeError several frames deeper.
        bad = [(k, tuple(state[k].shape), tuple(current[k].shape))
               for k in current if state[k].shape != current[k].shape]
        if bad:
            k, got, want = bad[0]
            raise ValueError(
                f"adapter does not fit this model: {k} has shape {got}, expected {want}. "
                f"Most likely it was trained at a different rank ({len(bad)} tensors differ)."
            )
    model.load_state_dict(state, strict=False)
    return model


@torch.no_grad()
def merge_adapter(model: nn.Module) -> nn.Module:
    for _, m in lora_modules(model):
        m.merge()
    return model


@torch.no_grad()
def unmerge_adapter(model: nn.Module) -> nn.Module:
    for _, m in lora_modules(model):
        m.unmerge()
    return model


@dataclass
class Adapter:
    """A saved fine-tune: the tensors plus what produced them."""

    name: str
    domain: str
    config: LoRAConfig
    state: dict[str, torch.Tensor] = field(repr=False, default_factory=dict)
    metrics: dict = field(default_factory=dict)

    @property
    def n_parameters(self) -> int:
        return sum(v.numel() for v in self.state.values())

    def save(self, path) -> None:
        torch.save({"name": self.name, "domain": self.domain,
                    "config": self.config.to_dict(), "state": self.state,
                    "metrics": self.metrics}, path)

    @classmethod
    def load(cls, path) -> "Adapter":
        d = torch.load(path, map_location="cpu", weights_only=False)
        cfg = d["config"]
        return cls(d["name"], d["domain"],
                   LoRAConfig(r=cfg["r"], alpha=cfg["alpha"], dropout=cfg["dropout"],
                              target_modules=tuple(cfg["target_modules"])),
                   d["state"], d.get("metrics", {}))
