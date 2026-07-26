# A2: Strict Shared-KV Ablation

## Question

Starting from A1 standard MQA, does replacing the independent one-head key and
value projections with DeepSeek V4-style strict Shared-KV improve validation
BPB?

## Treatment

A1 uses two independent projections:

```text
K = RoPE(norm(Wk x))
V = Wv x
```

A2 uses one projection and the same rotated tensor as both key and value:

```text
KV = RoPE(norm(Wkv x))
K = KV
V = KV
output = inverse_RoPE(attention(Q, K, V))
```

The inverse output rotation is mathematically coupled to strict Shared-KV:
values carry positional phase because they are identical to keys. A2 does not
add attention sinks, partial RoPE, Q-LoRA, grouped output projection, sliding
attention, compression, MoE, or mHC.

## Controls

- A0 MHA: three query heads and three independent KV heads.
- A1 standard MQA: three query heads, one key head, one value head.
- A2 Shared-KV: three query heads and one tensor used as both K and V.

All three formal runs use 2,750 steps, seed 42, 131,072 tokens per optimizer
step, sequence length 512, peak learning rate 3e-4, 20% warmdown, and a final
1,048,576-token evaluation.

## Unit tests

From the repository root:

```bash
pytest -q projects/hackathon2/a2_shared_kv/test_shared_kv_gpt.py
```

The tests check the trunk contract, the single KV projection, exact K/V tensor
identity at the attention call, inverse-RoPE round-trip behavior, and rejection
of non-single KV-head configurations.

## 50-step smoke test

```bash
RUN_NAME=a2_shared_kv_smoke_s42_steps50 \
MAX_STEPS=50 \
EVAL_TOKENS=65536 \
bash projects/hackathon2/a2_shared_kv/run_a2_shared_kv.sh
```

The smoke test is an implementation check and is not a formal ablation result.
It must finish with exit status zero, finite losses, and a final validation
record before the formal run starts.

## Formal run

```bash
bash projects/hackathon2/a2_shared_kv/run_a2_shared_kv.sh
```

Artifacts are written to:

```text
outputs/h2/a2_shared_kv_d6_lr3e4_s42_steps2750
```

The script refuses to overwrite an existing `train.log` and records the Git
commit, dirty status, source diff, hardware, resolved experiment settings,
training log, wall time, and exit status.

## Visualization

After the formal A2 run completes:

```bash
python projects/hackathon2/a2_shared_kv/plot_comparison.py \
  --baseline-dir outputs/h2/baseline_plain_mha_d6_lr3e4_s42_steps2750 \
  --a1-dir outputs/h2/a1_mqa_d6_lr3e4_s42_steps2750 \
  --a2-dir outputs/h2/a2_shared_kv_d6_lr3e4_s42_steps2750 \
  --output-dir outputs/h2/a2_shared_kv_d6_lr3e4_s42_steps2750/figures
```

The visualization exports:

- `a2_comparison.png`
- `a2_comparison.pdf`
- `a2_summary.csv`
- `a2_training_metrics.csv`

## Decision rule

The causal A2 comparison is against A1; the Hackathon benchmark remains A0.

- If A2 improves on A1 by at least 0.005 BPB, proceed to the attention-sink
  ablation.
- If A2 is within 0.005 BPB of A0, repeat with seed 43 before making a strong
  architectural claim.
- If A2 is worse than A1 by more than 0.005 BPB, stop the Shared-KV chain and
  test attention sinks directly on the A0 MHA architecture.
