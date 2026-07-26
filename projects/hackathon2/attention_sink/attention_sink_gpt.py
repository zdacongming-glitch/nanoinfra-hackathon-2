"""Kernel-matched MHA trunks for the Attention Sink ablation.

S0 and S1 share the same explicit causal-attention implementation. S0 uses a
fixed negative-infinity sink logit, which gives the ordinary softmax over real
tokens. S1 replaces that buffer with one learnable scalar logit per query head.
The sink has zero value, so its probability mass is discarded before value
aggregation.

Everything outside attention is inherited from the reference nanoinfra GPT.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from core.model.gpt import GPT, GPTConfig, MLP, apply_rotary_emb, norm


def explicit_causal_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute causal attention with an optional zero-value sink.

    Args:
        q, k, v: Tensors shaped ``[batch, heads, time, head_dim]``.
        sink_logits: One scalar per head, shaped ``[heads]``. A value of
            negative infinity disables the sink exactly.
    """
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            "S0/S1 require full MHA with matching Q/K/V shapes; "
            f"received q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if sink_logits.ndim != 1 or sink_logits.numel() != q.shape[1]:
        raise ValueError(
            f"sink_logits must contain one scalar per head ({q.shape[1]}); "
            f"received shape={tuple(sink_logits.shape)}"
        )

    time = q.shape[2]
    scale = 1.0 / math.sqrt(q.shape[-1])

    # Keep the tensor-core QK matmul in the model dtype, then perform masking,
    # normalization, and sink-mass calculation in fp32 for numerical stability.
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    causal = torch.ones(
        (time, time), dtype=torch.bool, device=scores.device
    ).tril()
    scores_fp32 = scores.float().masked_fill(~causal, float("-inf"))

    real_token_probs = torch.softmax(scores_fp32, dim=-1).to(v.dtype)
    output = torch.matmul(real_token_probs, v)

    # If Z is the real-token softmax denominator and s is the sink logit,
    # Z / (Z + exp(s)) is the total probability retained by real values.
    log_real_partition = torch.logsumexp(scores_fp32, dim=-1, keepdim=True)
    sink = sink_logits.float().view(1, -1, 1, 1)
    real_value_mass = torch.sigmoid(log_real_partition - sink)
    return output * real_value_mass.to(output.dtype)


class ExplicitMHAAttention(nn.Module):
    """Full MHA using the shared explicit S0/S1 attention kernel."""

    def __init__(
        self,
        config: GPTConfig,
        layer_idx: int,
        *,
        learnable_sink: bool,
    ):
        super().__init__()
        if config.n_kv_head != config.n_head:
            raise ValueError(
                "The Attention Sink ablation requires full MHA "
                f"(n_kv_head == n_head); received {config.n_kv_head} and "
                f"{config.n_head}"
            )
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.learnable_sink = learnable_sink

        self.c_q = nn.Linear(
            self.n_embd, self.n_head * self.head_dim, bias=False
        )
        self.c_k = nn.Linear(
            self.n_embd, self.n_head * self.head_dim, bias=False
        )
        self.c_v = nn.Linear(
            self.n_embd, self.n_head * self.head_dim, bias=False
        )
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

        if learnable_sink:
            # DeepSeek-style per-head attention sink, initialized neutrally at
            # logit zero and learned independently in every transformer layer.
            self.sink_logits = nn.Parameter(torch.zeros(self.n_head))
        else:
            # The same arithmetic path as S1, but sigmoid(logZ - -inf) == 1.
            self.register_buffer(
                "sink_logits",
                torch.full((self.n_head,), float("-inf")),
                persistent=False,
            )

    def forward(self, x, cos_sin, kv_cache, block_mask=None):
        if kv_cache is not None:
            raise NotImplementedError(
                "S0/S1 are training/evaluation ablations and do not implement "
                "incremental KV-cache decoding"
            )
        if block_mask is not None:
            raise NotImplementedError(
                "S0/S1 use the same full causal attention pattern as A0"
            )

        batch_size, seq_len, _ = x.shape
        q = self.c_q(x).view(
            batch_size, seq_len, self.n_head, self.head_dim
        )
        k = self.c_k(x).view(
            batch_size, seq_len, self.n_head, self.head_dim
        )
        v = self.c_v(x).view(
            batch_size, seq_len, self.n_head, self.head_dim
        )

        cos, sin = cos_sin
        q = norm(apply_rotary_emb(q, cos, sin))
        k = norm(apply_rotary_emb(k, cos, sin))
        q, k, v = (
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
        )

        y = explicit_causal_attention_with_sink(
            q, k, v, self.sink_logits
        )
        y = y.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.n_embd
        )
        return self.c_proj(y)


class ExplicitMHABlock(nn.Module):
    """Reference GPT block with only its attention implementation replaced."""

    def __init__(
        self,
        config: GPTConfig,
        layer_idx: int,
        *,
        learnable_sink: bool,
    ):
        super().__init__()
        self.attn = ExplicitMHAAttention(
            config, layer_idx, learnable_sink=learnable_sink
        )
        self.mlp = MLP(config)

    def forward(self, x, cos_sin, kv_cache, block_mask=None):
        x = x + self.attn(norm(x), cos_sin, kv_cache, block_mask)
        x = x + self.mlp(norm(x))
        return x


class _ExplicitMHAGPTBase(GPT):
    """Shared GPT construction for the two kernel-matched arms."""

    Config = GPTConfig
    learnable_sink: bool

    def __init__(self, config: GPTConfig):
        super().__init__(config)
        self.transformer["h"] = nn.ModuleList(
            [
                ExplicitMHABlock(
                    config,
                    layer_idx,
                    learnable_sink=self.learnable_sink,
                )
                for layer_idx in range(config.n_layer)
            ]
        )


class ExplicitMHAGPT(_ExplicitMHAGPTBase):
    """S0 implementation control: explicit MHA with the sink disabled."""

    learnable_sink = False


class AttentionSinkGPT(_ExplicitMHAGPTBase):
    """S1 treatment: explicit MHA with one learnable sink logit per head."""

    learnable_sink = True
