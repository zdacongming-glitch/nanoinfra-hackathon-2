# A1: Standard MQA Ablation

## Question

Does replacing the baseline's three KV heads with one KV head improve validation
BPB or throughput when all other settings and the number of training tokens are
held fixed?

## Treatment

The only model change is:

```text
model.n_kv_head: 3 -> 1
```

The existing GPT implementation keeps separate `c_k` and `c_v` projections.
Therefore this experiment tests standard MQA, not DeepSeek V4's shared `K=V`
projection.

## Control

The control is:

```text
outputs/h2/baseline_plain_mha_d6_lr3e4_s42_steps2750
```

Its recorded result is:

- wall time: 1,658 seconds;
- validation CE: 4.2168;
- validation BPB: 1.3769.

## Run

From the repository root:

```bash
bash projects/hackathon2/a1_mqa/run_a1_mqa.sh
```

The script refuses to overwrite an existing `train.log`, verifies the text-only
recipe, records the source and hardware state, and writes all artifacts to:

```text
outputs/h2/a1_mqa_d6_lr3e4_s42_steps2750
```

## Visualize

After A1 completes:

```bash
python projects/hackathon2/a1_mqa/plot_comparison.py \
  --baseline-dir outputs/h2/baseline_plain_mha_d6_lr3e4_s42_steps2750 \
  --a1-dir outputs/h2/a1_mqa_d6_lr3e4_s42_steps2750 \
  --output-dir outputs/h2/a1_mqa_d6_lr3e4_s42_steps2750/figures
```

The plotting script exports:

- `a1_comparison.png`
- `a1_comparison.pdf`
- `a1_summary.csv`
- `a1_training_metrics.csv`

## Decision rule

A1 advances to the fixed-wall-clock stage if either:

- its BPB is lower than 1.3769; or
- its BPB is within 0.005 of the baseline and throughput improves by more than
  5%.

If the BPB difference is smaller than 0.005, repeat the comparison with seed 43
before making a strong architectural claim.
