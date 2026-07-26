"""CPU unit tests for the kernel-matched Attention Sink ablation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from core.model.gpt import GPTConfig
from projects.hackathon2.attention_sink.attention_sink_gpt import (
    AttentionSinkGPT,
    ExplicitMHAAttention,
    ExplicitMHAGPT,
    explicit_causal_attention_with_sink,
)


def tiny_config() -> GPTConfig:
    return GPTConfig(
        sequence_len=16,
        vocab_size=64,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=16,
        n_token_types=3,
    )


def test_trunks_share_attention_class_but_not_sink_parameterization():
    s0 = ExplicitMHAGPT(tiny_config())
    s1 = AttentionSinkGPT(tiny_config())

    assert ExplicitMHAGPT.Config is GPTConfig
    assert AttentionSinkGPT.Config is GPTConfig
    assert all(isinstance(block.attn, ExplicitMHAAttention) for block in s0.blocks)
    assert all(isinstance(block.attn, ExplicitMHAAttention) for block in s1.blocks)

    s0_parameters = set(dict(s0.named_parameters()))
    s1_parameters = set(dict(s1.named_parameters()))
    assert not any(name.endswith("sink_logits") for name in s0_parameters)
    assert sum(name.endswith("sink_logits") for name in s1_parameters) == 2


def test_disabled_sink_matches_pytorch_causal_sdpa():
    torch.manual_seed(7)
    q = torch.randn(2, 3, 6, 8)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    disabled = torch.full((q.shape[1],), float("-inf"))

    actual = explicit_causal_attention_with_sink(q, k, v, disabled)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_zero_logit_sink_absorbs_expected_probability_mass():
    # With zero Q/K scores, query position t has t+1 real keys, all with logit
    # zero, plus one zero-logit sink. Unit values therefore yield (t+1)/(t+2).
    q = torch.zeros(1, 2, 4, 8)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    output = explicit_causal_attention_with_sink(
        q, k, v, torch.zeros(q.shape[1])
    )
    expected_mass = torch.tensor([0.5, 2 / 3, 3 / 4, 4 / 5])
    expected = expected_mass.view(1, 1, 4, 1).expand_as(output)
    torch.testing.assert_close(output, expected, rtol=1e-6, atol=1e-6)


def test_sink_logits_receive_finite_nonzero_gradients():
    torch.manual_seed(11)
    q = torch.randn(2, 3, 5, 8)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    sink = torch.zeros(3, requires_grad=True)

    explicit_causal_attention_with_sink(q, k, v, sink).square().mean().backward()

    assert sink.grad is not None
    assert torch.isfinite(sink.grad).all()
    assert torch.count_nonzero(sink.grad) == sink.numel()


def test_non_mha_configuration_is_rejected():
    config = tiny_config()
    config.n_kv_head = 1
    try:
        ExplicitMHAAttention(config, layer_idx=0, learnable_sink=True)
    except ValueError as exc:
        assert "full MHA" in str(exc)
    else:
        raise AssertionError("S1 accepted an MQA configuration")
