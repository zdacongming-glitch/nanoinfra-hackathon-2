"""GPT trunk for the A2 strict Shared-KV ablation.

Relative to A1 standard MQA, this module replaces the independent one-head key
and value projections with one normalized, RoPE-rotated tensor used as both K
and V. Because V carries positional phase, the attention output is rotated by
the inverse query-position RoPE before the heads are reassembled.

Everything outside attention remains the reference nanoinfra GPT.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.model.gpt import (
    GPT,
    GPTConfig,
    MLP,
    apply_rotary_emb,
    norm,
)


class SharedKVCausalSelfAttention(nn.Module):
    """Causal MQA with one tensor serving as both rotated key and value."""

    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        if config.n_kv_head != 1:
            raise ValueError(
                "A2 strict Shared-KV requires n_kv_head=1; "
                f"received {config.n_kv_head}"
            )
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.enable_gqa = self.n_head != self.n_kv_head

        self.c_q = nn.Linear(
            self.n_embd, self.n_head * self.head_dim, bias=False
        )
        self.c_kv = nn.Linear(
            self.n_embd, self.n_kv_head * self.head_dim, bias=False
        )
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

    def forward(self, x, cos_sin, kv_cache, block_mask=None):
        if kv_cache is not None:
            raise NotImplementedError(
                "A2 is a training/evaluation ablation and does not implement "
                "incremental KV-cache decoding"
            )
        if block_mask is not None:
            raise NotImplementedError(
                "A2 uses the same full causal attention pattern as A0/A1"
            )

        batch_size, seq_len, _ = x.shape
        cos, sin = cos_sin

        q = self.c_q(x).view(
            batch_size, seq_len, self.n_head, self.head_dim
        )
        shared_kv = self.c_kv(x).view(
            batch_size, seq_len, self.n_kv_head, self.head_dim
        )

        # The shared tensor is normalized once, then rotated once, and the exact
        # same result is supplied as K and V.
        q = norm(apply_rotary_emb(q, cos, sin))
        shared_kv = apply_rotary_emb(norm(shared_kv), cos, sin)

        q = q.transpose(1, 2)
        shared_kv = shared_kv.transpose(1, 2)
        if self.enable_gqa:
            y = F.scaled_dot_product_attention(
                q,
                shared_kv,
                shared_kv,
                is_causal=True,
                enable_gqa=True,
            )
        else:
            y = F.scaled_dot_product_attention(
                q,
                shared_kv,
                shared_kv,
                is_causal=True,
            )

        # Values carry RoPE phase when K=V. Remove the phase associated with the
        # current query position before concatenating the query heads.
        y = y.transpose(1, 2)
        y = apply_rotary_emb(y, cos, -sin)
        y = y.contiguous().view(batch_size, seq_len, self.n_embd)
        return self.c_proj(y)


class SharedKVBlock(nn.Module):
    """Reference GPT block with only its attention module replaced."""

    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = SharedKVCausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, cos_sin, kv_cache, block_mask=None):
        x = x + self.attn(norm(x), cos_sin, kv_cache, block_mask)
        x = x + self.mlp(norm(x))
        return x


class SharedKVGPT(GPT):
    """Reference GPT trunk using strict Shared-KV attention in every layer."""

    Config = GPTConfig

    def __init__(self, config: GPTConfig):
        super().__init__(config)
        self.transformer["h"] = nn.ModuleList(
            [SharedKVBlock(config, layer_idx) for layer_idx in range(config.n_layer)]
        )
