# Attention Sink Independent Ablation

## Question

Does a DeepSeek V4-style per-head learnable Attention Sink improve validation
BPB when added directly to the successful A0 full-MHA architecture?

The failed A2 Shared-KV treatment is not part of this experiment. This avoids
stacking a new mechanism on an architecture that already lost 0.0259 BPB
against A1.

## Kernel-matched design

Attention Sink requires access to the attention normalization denominator, so
the fused SDPA call is replaced with explicit causal attention. To separate the
kernel change from the Sink effect, the experiment contains two new arms:

- S0 Explicit MHA: full MHA using the explicit attention kernel, with a fixed
  negative-infinity Sink logit. This is the implementation control.
- S1 MHA + Sink: the exact same explicit kernel, with one learnable Sink logit
  per layer and query head. Sink logits are initialized to zero.

Both arms use a zero-value Sink. If the real-token softmax denominator is $Z$
and the Sink logit is $s$, the probability retained by real values is
$Z/(Z+\exp(s))$. S0 sets $s=-\infty$, so the retained mass is exactly one.

The causal treatment comparison is S1 versus S0. A0 versus S0 measures kernel
drift and throughput cost.

## Fixed controls

All formal runs use:

- depth 6, width 384, 3 query heads, and 3 KV heads;
- 2,750 optimizer steps and seed 42;
- sequence length 512;
- 131,072 tokens per optimizer step;
- peak learning rate 3e-4 with 20% warmdown;
- final evaluation over 1,048,576 tokens;
- two GPUs, compilation enabled, and checkpoints disabled.

No MQA, Shared-KV, inverse RoPE, partial RoPE, Q-LoRA, sliding attention, MoE,
or mHC change is included.

## Unit tests

From the repository root:

```bash
pytest -q projects/hackathon2/attention_sink/test_attention_sink_gpt.py
```

The tests verify the kernel-matched trunk structure, equivalence of the
disabled Sink to causal SDPA, the exact probability absorbed by a zero-logit
Sink, Sink gradients, and rejection of non-MHA configurations.

## Smoke tests

Run S0 and S1 for 50 steps before the formal experiment:

```bash
RUN_NAME=s0_explicit_mha_smoke_s42_steps50 \
MAX_STEPS=50 \
EVAL_TOKENS=65536 \
bash projects/hackathon2/attention_sink/run_arm.sh s0

RUN_NAME=s1_attention_sink_smoke_s42_steps50 \
MAX_STEPS=50 \
EVAL_TOKENS=65536 \
bash projects/hackathon2/attention_sink/run_arm.sh s1
```

Each smoke test must finish with exit status zero, finite losses, and a final
validation record. Smoke results are implementation checks, not formal
ablation results.

## Formal runs

```bash
bash projects/hackathon2/attention_sink/run_arm.sh s0
bash projects/hackathon2/attention_sink/run_arm.sh s1
```

Artifacts are written to:

```text
outputs/h2/s0_explicit_mha_d6_lr3e4_s42_steps2750
outputs/h2/s1_attention_sink_d6_lr3e4_s42_steps2750
```

The runner refuses to overwrite an existing training log and records the Git
commit, dirty status, source diff, hardware, resolved settings, training log,
wall time, and exit status.

## Visualization

After both formal runs finish:

```bash
python projects/hackathon2/attention_sink/plot_comparison.py \
  --baseline-dir outputs/h2/baseline_plain_mha_d6_lr3e4_s42_steps2750 \
  --s0-dir outputs/h2/s0_explicit_mha_d6_lr3e4_s42_steps2750 \
  --s1-dir outputs/h2/s1_attention_sink_d6_lr3e4_s42_steps2750 \
  --output-dir outputs/h2/s1_attention_sink_d6_lr3e4_s42_steps2750/figures
```

The visualization exports:

- `attention_sink_comparison.png`;
- `attention_sink_comparison.pdf`;
- `attention_sink_summary.csv`;
- `attention_sink_training_metrics.csv`.

## Decision rules

1. Check implementation drift first. If the absolute S0 minus A0 BPB difference
   exceeds 0.005, debug or repeat the kernel control before interpreting S1.
2. If S1 improves over S0 by at least 0.005 BPB, repeat S0/S1 with seed 43.
3. If the S1 minus S0 difference is within plus or minus 0.005 BPB, repeat with
   seed 43 before drawing a conclusion.
4. If S1 is worse than S0 by more than 0.005 BPB, stop the Attention Sink branch.
5. Record throughput separately: a quality gain that causes a large explicit
   attention slowdown may be scientifically interesting but not competitive
   under the Hackathon wall-clock objective.
