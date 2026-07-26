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
