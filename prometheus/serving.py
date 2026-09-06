"""Serving many adapters from one base model.

The production argument for LoRA is not really training cost, it is serving. Ten
customers with ten fully fine-tuned models means ten copies of the weights
resident in memory. Ten LoRA adapters means one copy plus ten small tensor sets,
and switching between them is a tensor copy rather than a model load.

:class:`AdapterServer` implements that: one frozen base model with adapter
modules already injected, and a registry of adapter states that can be swapped
into place per request. :func:`memory_comparison` quantifies the saving.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch

from .base import GPT, CharTokenizer, generate
from .lora import (
    Adapter, LoRAConfig, adapter_state_dict, inject_lora, merge_adapter, total_parameters, unmerge_adapter,
)

#: name used for "no adapter, the original pretrained model"
BASE = "base"


@dataclass
class ServeResult:
    text: str
    adapter: str
    swap_ms: float = 0.0
    generate_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.swap_ms + self.generate_ms


class AdapterServer:
    """One base model, many hot-swappable adapters.

    All adapters must share a rank and target set, because the LoRA modules are
    injected once and only their contents change. That is the same constraint
    real multi-adapter servers impose, and it is why rank is usually fixed
    across a fleet rather than tuned per customer.
    """

    def __init__(self, base: GPT, tokenizer: CharTokenizer, lora_config: LoRAConfig):
        self.tokenizer = tokenizer
        self.lora_config = lora_config
        self.base_state = {k: v.clone() for k, v in adapter_state_dict(
            inject_lora(base, lora_config)).items()}
        self.model = inject_lora(base, lora_config).eval()
        self.adapters: dict[str, dict[str, torch.Tensor]] = {}
        self.active = BASE
        self._merged = False

    def __repr__(self) -> str:
        return (f"AdapterServer(base={total_parameters(self.model):,} params, "
                f"adapters={sorted(self.adapters)}, active={self.active!r})")

    # ------------------------------------------------------------------ #
    def register(self, adapter: Adapter) -> "AdapterServer":
        if adapter.config.r != self.lora_config.r:
            raise ValueError(
                f"adapter {adapter.name!r} has rank {adapter.config.r}, "
                f"but this server was built for rank {self.lora_config.r}"
            )
        self.adapters[adapter.domain] = adapter.state
        return self

    def swap(self, name: str) -> float:
        """Activate an adapter. Returns how long it took, in milliseconds."""
        if name != BASE and name not in self.adapters:
            raise KeyError(f"no adapter named {name!r}; have {sorted(self.adapters)}")
        t0 = time.perf_counter()
        if self._merged:
            unmerge_adapter(self.model)
            self._merged = False
        # BASE restores the zero-initialised state, which makes the adapter a
        # no-op again and gives back the original pretrained behaviour.
        state = self.base_state if name == BASE else self.adapters[name]
        self.model.load_state_dict(state, strict=False)
        self.active = name
        return (time.perf_counter() - t0) * 1000

    def merge_active(self) -> None:
        """Fold the active adapter in, for a server that will not swap again."""
        merge_adapter(self.model)
        self._merged = True

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(self, prompt: str, adapter: str = BASE, max_new_tokens: int = 200,
                 temperature: float = 0.8, top_k: int = 40, seed: int | None = None) -> ServeResult:
        swap_ms = self.swap(adapter) if adapter != self.active else 0.0

        ids = self.tokenizer.encode(prompt)
        idx = torch.tensor([ids or [0]], dtype=torch.long)
        g = torch.Generator().manual_seed(seed) if seed is not None else None

        t0 = time.perf_counter()
        out = generate(self.model, idx, max_new_tokens, temperature, top_k, generator=g)
        gen_ms = (time.perf_counter() - t0) * 1000

        return ServeResult(self.tokenizer.decode(out[0].tolist()), adapter, swap_ms, gen_ms)


# --------------------------------------------------------------------- #
@dataclass
class MemoryComparison:
    n_adapters: int
    base_params: int
    adapter_params: int
    lora_total_bytes: int
    separate_total_bytes: int

    @property
    def ratio(self) -> float:
        return self.separate_total_bytes / self.lora_total_bytes

    def __str__(self) -> str:
        return (f"{self.n_adapters} tasks: LoRA {self.lora_total_bytes/1e6:.2f} MB vs "
                f"separate models {self.separate_total_bytes/1e6:.2f} MB "
                f"({self.ratio:.1f}x smaller)")


def memory_comparison(base_params: int, adapter_params: int, n_adapters: int,
                      bytes_per_param: int = 4) -> MemoryComparison:
    """Serving n tasks: one shared base plus n adapters, versus n full models."""
    lora = (base_params + n_adapters * adapter_params) * bytes_per_param
    separate = n_adapters * base_params * bytes_per_param
    return MemoryComparison(n_adapters, base_params, adapter_params, lora, separate)


def benchmark_swap(server: AdapterServer, names: list[str], repeats: int = 20) -> dict:
    """How long a swap takes, against the cost of loading a whole model instead."""
    for n in names:                      # warm up
        server.swap(n)

    swap_times = []
    for i in range(repeats):
        swap_times.append(server.swap(names[i % len(names)]))

    t0 = time.perf_counter()
    for _ in range(3):
        copy.deepcopy(server.model)      # the alternative: a second full model
    deepcopy_ms = (time.perf_counter() - t0) / 3 * 1000

    swap_times.sort()
    return {
        "swap_ms_median": swap_times[len(swap_times) // 2],
        "swap_ms_max": swap_times[-1],
        "full_model_copy_ms": deepcopy_ms,
        "speedup": deepcopy_ms / max(1e-9, swap_times[len(swap_times) // 2]),
        "n_swaps": repeats,
    }
