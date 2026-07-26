# Hackathon 2 Experiments

This directory contains reproducible experiment drivers and visualization code
for the DeepSeek V4 ablation program described in
[`HACKATHON2_DEEPSEEK_V4_ABLATION_PLAN.md`](../../HACKATHON2_DEEPSEEK_V4_ABLATION_PLAN.md).

Each experiment lives in its own directory. Raw run artifacts are written under
`outputs/h2/` and remain ignored by Git until selected results are copied into
`results/hackathon2/`.

Current experiments:

- `a1_mqa`: standard multi-query attention with one KV head and separate K/V
  projections.
- `a2_shared_kv`: strict one-head Shared-KV attention with `K=V` and inverse
  RoPE on the attention output.
