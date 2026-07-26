"""CPU unit tests for the A2 Shared-KV attention implementation."""

from __future__ import annotations

import torch

import projects.hackathon2.a2_shared_kv.shared_kv_gpt as a2_module
from core.model.gpt import GPTConfig, apply_rotary_emb
from projects.hackathon2.a2_shared_kv.shared_kv_gpt import (
    SharedKVCausalSelfAttention,
    SharedKVGPT,
)


def tiny_config() -> GPTConfig:
    return GPTConfig(
        sequence_len=16,
        vocab_size=64,
        n_layer=2,
        n_head=2,
        n_kv_head=1,
        n_embd=16,
        n_token_types=3,
    )


def test_a2_declares_reference_config_and_exposes_blocks():
    model = SharedKVGPT(tiny_config())
    assert SharedKVGPT.Config is GPTConfig
    assert len(model.blocks) == 2
    assert all(
        isinstance(block.attn, SharedKVCausalSelfAttention)
        for block in model.blocks
    )


def test_attention_has_exactly_one_kv_projection():
    attention = SharedKVCausalSelfAttention(tiny_config(), layer_idx=0)
    names = set(dict(attention.named_parameters()))
    assert "c_kv.weight" in names
    assert "c_k.weight" not in names
    assert "c_v.weight" not in names
    assert attention.c_kv.out_features == attention.head_dim


def test_forward_passes_identical_tensor_as_key_and_value(monkeypatch):
    attention = SharedKVCausalSelfAttention(tiny_config(), layer_idx=0)
    seen = {}

    def fake_sdpa(q, k, v, *, is_causal, enable_gqa):
        seen["is_causal"] = is_causal
        seen["enable_gqa"] = enable_gqa
        torch.testing.assert_close(k, v, rtol=0, atol=0)
        return v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)

    monkeypatch.setattr(
        a2_module.F, "scaled_dot_product_attention", fake_sdpa
    )
    x = torch.randn(2, 6, tiny_config().n_embd)
    cos = torch.ones(1, 6, 1, attention.head_dim // 2)
    sin = torch.zeros_like(cos)
    output = attention(x, (cos, sin), kv_cache=None)

    assert output.shape == x.shape
    assert seen == {"is_causal": True, "enable_gqa": True}


def test_inverse_rope_round_trip():
    x = torch.randn(2, 7, 2, 8)
    angles = torch.randn(1, 7, 1, 4)
    cos, sin = angles.cos(), angles.sin()
    rotated = apply_rotary_emb(x, cos, sin)
    recovered = apply_rotary_emb(rotated, cos, -sin)
    torch.testing.assert_close(recovered, x, rtol=1e-5, atol=1e-5)


def test_non_single_kv_head_is_rejected():
    config = tiny_config()
    config.n_kv_head = 2
    try:
        SharedKVCausalSelfAttention(config, layer_idx=0)
    except ValueError as exc:
        assert "n_kv_head=1" in str(exc)
    else:
        raise AssertionError("A2 accepted a non-single KV head")
