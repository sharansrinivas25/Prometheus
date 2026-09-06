"""Fine-tuning mechanics and multi-adapter serving."""

import pytest
import torch

from prometheus.base import CharDataset, CharTokenizer, GPT, GPTConfig
from prometheus.finetune import (
    TuneConfig, evaluate_loss, finetune, finetune_full, finetune_lora, optimiser_state_bytes,
)
from prometheus.lora import Adapter, LoRAConfig, inject_lora, trainable_parameters
from prometheus.serving import (
    BASE, AdapterServer, benchmark_swap, memory_comparison,
)

TEXT = "the quick brown fox jumps over the lazy dog. " * 200


@pytest.fixture
def tokenizer():
    return CharTokenizer.from_text(TEXT)


@pytest.fixture
def model(tokenizer):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=tokenizer.vocab_size, block_size=32,
                         n_layer=2, n_head=2, n_embd=32, dropout=0.0)).eval()


@pytest.fixture
def dataset(tokenizer, model):
    return CharDataset(TEXT, tokenizer, model.config.block_size)


@pytest.fixture
def tune():
    return TuneConfig(steps=30, batch_size=8, eval_every=15, eval_batches=3, lr=3e-3)


# --------------------------------------------------------------------- #
# fine-tuning
# --------------------------------------------------------------------- #
def test_lora_finetuning_reduces_loss(model, dataset, tune):
    before = evaluate_loss(model, dataset, batches=5)
    tuned, adapter, result = finetune_lora(model, dataset, LoRAConfig(r=4), tune, domain="fox")
    assert result.final_loss < before
    assert adapter.domain == "fox" and adapter.n_parameters > 0


def test_full_finetuning_also_reduces_loss(model, dataset, tune):
    before = evaluate_loss(model, dataset, batches=5)
    _, result = finetune_full(model, dataset, tune)
    assert result.final_loss < before


def test_lora_trains_far_fewer_parameters(model, dataset, tune):
    _, _, lora_result = finetune_lora(model, dataset, LoRAConfig(r=4), tune)
    _, full_result = finetune_full(model, dataset, tune)
    assert lora_result.trainable < full_result.trainable / 5


def test_optimiser_state_scales_with_trainable_only(model):
    """Adam's memory is the real training-time saving, not the weights."""
    adapted = inject_lora(model, LoRAConfig(r=4))
    full = GPT(model.config)
    assert optimiser_state_bytes(adapted) < optimiser_state_bytes(full) / 5
    assert optimiser_state_bytes(adapted) == trainable_parameters(adapted) * 12


def test_finetuning_a_fully_frozen_model_is_an_error(model, dataset, tune):
    for p in model.parameters():
        p.requires_grad = False
    with pytest.raises(ValueError, match="nothing to train"):
        finetune(model, dataset, tune)


def test_base_weights_survive_lora_finetuning(model, dataset, tune):
    """The frozen weights must be bit-identical afterwards. That is the whole
    premise: one base model shared by every adapter."""
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    tuned, _, _ = finetune_lora(model, dataset, LoRAConfig(r=4), tune)
    for n, p in model.named_parameters():
        torch.testing.assert_close(p, before[n])
    frozen = [p for p in tuned.parameters() if not p.requires_grad]
    assert frozen, "expected frozen parameters in the adapted model"


# --------------------------------------------------------------------- #
# serving
# --------------------------------------------------------------------- #
def test_server_starts_on_the_base_model(model, tokenizer):
    server = AdapterServer(model, tokenizer, LoRAConfig(r=4))
    assert server.active == BASE
    assert server.adapters == {}


def test_registering_and_swapping(model, tokenizer, dataset, tune):
    cfg = LoRAConfig(r=4)
    _, adapter, _ = finetune_lora(model, dataset, cfg, tune, domain="fox")
    server = AdapterServer(model, tokenizer, cfg).register(adapter)
    assert "fox" in server.adapters
    server.swap("fox")
    assert server.active == "fox"


def test_swapping_changes_the_output(model, tokenizer, dataset, tune):
    """If swapping does not change what the model produces, it is not working."""
    cfg = LoRAConfig(r=4)
    _, adapter, _ = finetune_lora(model, dataset, cfg, tune, domain="fox")
    server = AdapterServer(model, tokenizer, cfg).register(adapter)

    idx = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        server.swap(BASE)
        base_logits = server.model(idx)[0].clone()
        server.swap("fox")
        fox_logits = server.model(idx)[0].clone()
    assert not torch.allclose(base_logits, fox_logits)


def test_swapping_back_to_base_restores_the_original(model, tokenizer, dataset, tune):
    cfg = LoRAConfig(r=4)
    _, adapter, _ = finetune_lora(model, dataset, cfg, tune, domain="fox")
    server = AdapterServer(model, tokenizer, cfg).register(adapter)

    idx = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        first = server.model(idx)[0].clone()
        server.swap("fox")
        server.swap(BASE)
        restored = server.model(idx)[0].clone()
    torch.testing.assert_close(first, restored, rtol=1e-5, atol=1e-6)


def test_unknown_adapter_is_rejected(model, tokenizer):
    server = AdapterServer(model, tokenizer, LoRAConfig(r=4))
    with pytest.raises(KeyError, match="no adapter named"):
        server.swap("nonexistent")


def test_rank_mismatch_is_rejected_at_registration(model, tokenizer):
    server = AdapterServer(model, tokenizer, LoRAConfig(r=4))
    wrong = Adapter("x", "x", LoRAConfig(r=16), {})
    with pytest.raises(ValueError, match="rank 16"):
        server.register(wrong)


def test_server_generates_text(model, tokenizer, dataset, tune):
    cfg = LoRAConfig(r=4)
    _, adapter, _ = finetune_lora(model, dataset, cfg, tune, domain="fox")
    server = AdapterServer(model, tokenizer, cfg).register(adapter)
    out = server.generate("the ", adapter="fox", max_new_tokens=20, seed=0)
    assert out.adapter == "fox"
    assert len(out.text) > 4
    assert out.total_ms >= 0


def test_merged_server_still_serves(model, tokenizer, dataset, tune):
    cfg = LoRAConfig(r=4)
    _, adapter, _ = finetune_lora(model, dataset, cfg, tune, domain="fox")
    server = AdapterServer(model, tokenizer, cfg).register(adapter)
    server.swap("fox")

    idx = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        before = server.model(idx)[0].clone()
        server.merge_active()
        after = server.model(idx)[0].clone()
    torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------- #
# memory arithmetic
# --------------------------------------------------------------------- #
def test_memory_saving_grows_with_the_number_of_tasks():
    one = memory_comparison(1_000_000, 20_000, 1)
    ten = memory_comparison(1_000_000, 20_000, 10)
    assert ten.ratio > one.ratio


def test_a_single_task_barely_saves_anything():
    """Worth knowing: for one task LoRA is about serving-time flexibility and
    training memory, not about disk."""
    assert memory_comparison(1_000_000, 20_000, 1).ratio < 1.05


def test_benchmark_swap_reports_a_speedup(model, tokenizer, dataset, tune):
    cfg = LoRAConfig(r=4)
    _, adapter, _ = finetune_lora(model, dataset, cfg, tune, domain="fox")
    server = AdapterServer(model, tokenizer, cfg).register(adapter)
    stats = benchmark_swap(server, [BASE, "fox"], repeats=6)
    assert stats["swap_ms_median"] >= 0
    assert stats["full_model_copy_ms"] > 0
