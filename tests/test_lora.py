"""LoRA correctness.

The properties that matter: the adapted model starts identical to the base,
only adapter tensors train, merging changes nothing observable, and an adapter
is a small self-contained artefact.
"""

import pytest
import torch
import torch.nn as nn

from prometheus.base import GPT, GPTConfig
from prometheus.lora import (
    Adapter, LoRAConfig, LoRALinear, adapter_state_dict, inject_lora, load_adapter,
    lora_modules, merge_adapter, parameter_summary, trainable_parameters, unmerge_adapter,
)


@pytest.fixture
def config():
    return GPTConfig(vocab_size=40, block_size=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)


@pytest.fixture
def model(config):
    torch.manual_seed(0)
    return GPT(config).eval()


# --------------------------------------------------------------------- #
# the layer
# --------------------------------------------------------------------- #
def test_rank_must_be_positive():
    with pytest.raises(ValueError, match="rank"):
        LoRAConfig(r=0)


def test_scaling_is_alpha_over_r():
    assert LoRAConfig(r=8, alpha=16).scaling == 2.0
    assert LoRAConfig(r=16, alpha=16).scaling == 1.0


def test_b_starts_at_zero_so_the_adapter_is_initially_a_no_op():
    """The single most important initialisation detail.

    If B were random, injecting an adapter would perturb a trained model before
    a single gradient step, and fine-tuning would start from something worse
    than the checkpoint you began with.
    """
    lin = nn.Linear(16, 8)
    lora = LoRALinear(lin, LoRAConfig(r=4))
    assert torch.all(lora.lora_B == 0)
    assert not torch.all(lora.lora_A == 0)      # A must not be zero, or no gradient
    x = torch.randn(3, 16)
    torch.testing.assert_close(lora(x), lin(x))


def test_delta_weight_has_the_expected_rank():
    lora = LoRALinear(nn.Linear(32, 32), LoRAConfig(r=4))
    with torch.no_grad():
        lora.lora_B.normal_()
    assert torch.linalg.matrix_rank(lora.delta_weight()).item() <= 4


def test_frozen_weight_does_not_require_grad():
    lora = LoRALinear(nn.Linear(16, 8), LoRAConfig(r=4))
    assert not lora.linear.weight.requires_grad
    assert lora.lora_A.requires_grad and lora.lora_B.requires_grad


def test_merge_is_observationally_identical():
    """A merged adapter must produce the same numbers, just faster."""
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(16, 8), LoRAConfig(r=4))
    with torch.no_grad():
        lora.lora_B.normal_(std=0.1)
    x = torch.randn(5, 16)
    before = lora(x)
    lora.merge()
    torch.testing.assert_close(before, lora(x), rtol=1e-5, atol=1e-6)


def test_merge_then_unmerge_restores_the_weight():
    torch.manual_seed(0)
    lin = nn.Linear(16, 8)
    original = lin.weight.detach().clone()
    lora = LoRALinear(lin, LoRAConfig(r=4))
    with torch.no_grad():
        lora.lora_B.normal_(std=0.1)
    lora.merge()
    assert not torch.allclose(lora.linear.weight, original)
    lora.unmerge()
    torch.testing.assert_close(lora.linear.weight, original, rtol=1e-5, atol=1e-6)


def test_merging_twice_is_harmless():
    lora = LoRALinear(nn.Linear(8, 8), LoRAConfig(r=2))
    with torch.no_grad():
        lora.lora_B.normal_()
    lora.merge()
    w = lora.linear.weight.detach().clone()
    lora.merge()
    torch.testing.assert_close(lora.linear.weight, w)


# --------------------------------------------------------------------- #
# injection into a real model
# --------------------------------------------------------------------- #
def test_injection_leaves_the_model_unchanged(model, config):
    idx = torch.randint(0, config.vocab_size, (2, 8))
    with torch.no_grad():
        before = model(idx)[0]
        after = inject_lora(model, LoRAConfig(r=4)).eval()(idx)[0]
    torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)


def test_injection_does_not_mutate_the_original(model, config):
    inject_lora(model, LoRAConfig(r=4))
    assert not lora_modules(model), "the base model was modified in place"
    assert all(p.requires_grad for p in model.parameters())


def test_only_adapter_tensors_are_trainable(model):
    adapted = inject_lora(model, LoRAConfig(r=4))
    names = {n for n, p in adapted.named_parameters() if p.requires_grad}
    assert names
    assert all("lora_A" in n or "lora_B" in n for n in names), sorted(names)[:5]


def test_adapter_is_a_small_fraction_of_the_model(model):
    adapted = inject_lora(model, LoRAConfig(r=4))
    s = parameter_summary(adapted)
    assert s["trainable_pct"] < 10.0, s
    assert s["adapter_bytes"] < s["full_model_bytes"] / 10


def test_higher_rank_means_more_trainable_parameters(model):
    counts = [trainable_parameters(inject_lora(model, LoRAConfig(r=r))) for r in (2, 4, 8, 16)]
    assert counts == sorted(counts)
    assert counts[-1] == counts[0] * 8          # exactly linear in r


def test_target_modules_control_what_is_adapted(model):
    attn_only = inject_lora(model, LoRAConfig(r=4, target_modules=("qkv",)))
    both = inject_lora(model, LoRAConfig(r=4, target_modules=("qkv", "proj")))
    assert len(lora_modules(attn_only)) < len(lora_modules(both))


def test_unmatched_target_raises_with_a_useful_message(model):
    with pytest.raises(ValueError, match="no Linear layers matched"):
        inject_lora(model, LoRAConfig(r=4, target_modules=("nonexistent",)))


def test_gradients_reach_only_the_adapter(model, config):
    adapted = inject_lora(model, LoRAConfig(r=4))
    idx = torch.randint(0, config.vocab_size, (2, 8))
    adapted(idx, targets=idx)[1].backward()
    for name, p in adapted.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
        else:
            assert p.grad is None, f"frozen parameter got a gradient: {name}"


def test_A_gets_no_gradient_on_the_very_first_step(model, config):
    """A consequence of B starting at zero, and it surprised me.

    The update is s * B @ (A x), so dL/dA is proportional to B. With B all
    zeros, A receives exactly zero gradient on the first backward pass. Only
    once the optimiser has moved B off zero does A start learning.

    It is not a bug: the model still trains, because B does get a gradient
    immediately (dL/dB depends on A, which is randomly initialised, not zero).
    But it is why both matrices cannot be zero-initialised, and why a single
    gradient step is not enough to tell whether an adapter is wired up.
    """
    adapted = inject_lora(model, LoRAConfig(r=4))
    idx = torch.randint(0, config.vocab_size, (2, 8))
    adapted(idx, targets=idx)[1].backward()

    A = [p for n, p in adapted.named_parameters() if "lora_A" in n]
    B = [p for n, p in adapted.named_parameters() if "lora_B" in n]
    assert all(p.grad.abs().sum() == 0 for p in A), "A should be starved while B is zero"
    assert any(p.grad.abs().sum() > 0 for p in B), "B must receive gradient immediately"

    # after one optimiser step B is non-zero, so A starts learning
    opt = torch.optim.SGD([p for p in adapted.parameters() if p.requires_grad], lr=0.1)
    opt.step()
    opt.zero_grad()
    adapted(idx, targets=idx)[1].backward()
    assert any(p.grad.abs().sum() > 0 for p in A), "A should learn once B is off zero"


def test_model_level_merge_preserves_output(model, config):
    torch.manual_seed(1)
    adapted = inject_lora(model, LoRAConfig(r=4)).eval()
    with torch.no_grad():
        for _, m in lora_modules(adapted):
            m.lora_B.normal_(std=0.05)
        idx = torch.randint(0, config.vocab_size, (2, 8))
        before = adapted(idx)[0]
        merge_adapter(adapted)
        merged = adapted(idx)[0]
        unmerge_adapter(adapted)
        restored = adapted(idx)[0]
    torch.testing.assert_close(before, merged, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(before, restored, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------- #
# adapters as artefacts
# --------------------------------------------------------------------- #
def test_adapter_state_dict_holds_only_adapter_tensors(model):
    adapted = inject_lora(model, LoRAConfig(r=4))
    state = adapter_state_dict(adapted)
    assert state
    assert all("lora_" in k for k in state)


def test_adapter_round_trips_between_models(model, config):
    torch.manual_seed(2)
    cfg = LoRAConfig(r=4)
    trained = inject_lora(model, cfg)
    with torch.no_grad():
        for _, m in lora_modules(trained):
            m.lora_B.normal_(std=0.05)

    fresh = inject_lora(model, cfg).eval()
    load_adapter(fresh, adapter_state_dict(trained))

    idx = torch.randint(0, config.vocab_size, (1, 8))
    with torch.no_grad():
        torch.testing.assert_close(trained.eval()(idx)[0], fresh(idx)[0], rtol=1e-5, atol=1e-6)


def test_mismatched_adapter_is_rejected(model):
    small = inject_lora(model, LoRAConfig(r=2))
    big = inject_lora(model, LoRAConfig(r=8))
    with pytest.raises(ValueError, match="does not fit"):
        load_adapter(small, adapter_state_dict(big))


def test_adapter_saves_and_loads(model, tmp_path):
    adapted = inject_lora(model, LoRAConfig(r=4))
    a = Adapter("test", "austen", LoRAConfig(r=4), adapter_state_dict(adapted), {"loss": 1.5})
    path = tmp_path / "a.pt"
    a.save(path)
    b = Adapter.load(path)
    assert b.name == "test" and b.domain == "austen"
    assert b.config.r == 4 and b.metrics["loss"] == 1.5
    assert b.n_parameters == a.n_parameters
