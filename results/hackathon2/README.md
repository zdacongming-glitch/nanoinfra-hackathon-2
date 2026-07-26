# Hackathon 2 Experiments

## Corrected MHA baseline

- Hardware: 2 × NVIDIA GeForce RTX 5090
- Model: depth 6, hidden dimension 384
- Attention heads: 3
- KV heads: 3
- Sequence length: 512
- Training steps: 2,750
- Training tokens: 360,448,000
- Wall time: 1,658 seconds
- Validation cross-entropy: 4.2168
- Validation bits per byte: 1.3769
- Exit status: 0

The text-only sequence recipe is used so that training and evaluation consume
the same sequence format. The original control-token-wrapped recipe produced
incomparable training and validation losses and is not used for this baseline.

![Baseline training curves](baseline_plain_mha_d6_lr3e4_s42_steps2750/figures/baseline_training_curves.png)

### Reproduce the visualization

From the repository root:

```bash
python scripts/plot_h2_baseline.py \
  --log results/hackathon2/baseline_plain_mha_d6_lr3e4_s42_steps2750/train.log \
  --output-dir results/hackathon2/baseline_plain_mha_d6_lr3e4_s42_steps2750/figures
```

The script exports the parsed metrics as CSV and the figure as both PNG and
vector PDF.

## A1: Standard MQA

A1 changes only the number of KV heads from 3 to 1. Keys and values still use
separate projections, so this is standard MQA rather than DeepSeek V4 shared
`K=V`.

| Metric | A0 MHA | A1 MQA | A1 minus A0 |
|---|---:|---:|---:|
| Validation CE | 4.2168 | 4.2456 | +0.0288 |
| Validation BPB | 1.3769 | 1.3863 | +0.0094 |
| Wall time | 1,658 s | 1,666 s | +8 s |
| Mean tokens/s | 220,814 | 219,720 | -1,094 |
| Mean MFU | 8.08% | 7.67% | -0.41 points |

A1 exited successfully but was worse in both validation BPB and throughput, so
it does not advance to the fixed-wall-clock stage.

![A1 MHA versus MQA comparison](a1_mqa_d6_lr3e4_s42_steps2750/figures/a1_comparison.png)
