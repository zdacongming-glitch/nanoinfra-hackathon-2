# Hackathon 2: DeepSeek V4 消融实验计划

## 1. 目标

在两张 RTX 5090、单次训练不超过 30 分钟的条件下，从 NanoInfra
标准 GPT 出发，逐步加入 DeepSeek V4 的关键机制，并以验证集
bits per byte（BPB，越低越好）作为主要指标。

本计划不直接把完整 `nano_dsv4` 与 GPT 比较。完整模型同时改变注意力、
残差流和前馈网络，无法把结果归因到某个组件；现有 MoE 专家循环也不能
有效编译，不适合作为固定墙钟竞赛的第一组实验。

## 2. 已确认的对照组 A0

| 项目 | 设置或结果 |
|---|---|
| 模型 | 标准 GPT，MHA |
| 层数 / 隐藏维度 | 6 / 384 |
| Query heads / KV heads | 3 / 3 |
| 序列长度 | 512 |
| 总 batch tokens | 131,072 |
| 优化器峰值学习率 | 3e-4 |
| Warmdown | 最后 20% |
| 随机种子 | 42 |
| 训练步数 | 2,750 |
| 训练 token 数 | 360,448,000 |
| 墙钟时间 | 1,658 秒 |
| 验证 CE | 4.2168 |
| 验证 BPB | 1.3769 |

训练和评估都使用纯文本序列，不再使用
`bos/text_start/text_end/eos` 包装，从而保证两条数据路径一致。

## 3. V4 注意力主线

| ID | 相对上一组的唯一变化 | 研究问题 |
|---|---|---|
| A0 | MHA，3 个 KV heads | 标准对照组 |
| A1 | KV heads 从 3 改为 1 | 标准 MQA 是否改善质量或吞吐？ |
| A2 | MQA 改为单一共享投影 K=V，并在输出端做逆 RoPE | V4 shared-KV 核心是否有效？ |
| A3 | A2 加入每个注意力头的可学习 sink | Attention sink 是否进一步降低 BPB？ |
| A4 | A3 加入滑窗和 CSA/HCA 压缩记忆 | V4 注意力金字塔是否有效？ |

A1 仍然具有独立的 K 和 V 投影，只共享 KV head 数量。因此 A1 是
进入 V4 主线的第一步，而不是完整的 V4 shared-KV。

## 4. A4 的后续拆分

只有当 A1–A3 中至少有一组不劣于 A0 时，才进入压缩注意力实验：

| ID | 注意力结构 |
|---|---|
| B0 | 完整因果注意力 |
| B1 | 仅 96-token 滑窗 |
| B2 | 滑窗 + HCA 32:1 |
| B3 | 滑窗 + CSA 4:1、top-48 |
| B4 | 滑窗 + CSA/HCA 交替 |

序列长度只有 512，CSA/HCA 的长上下文优势可能不明显。当前参考实现还会
构造稠密 logits，因此 B 组主要回答建模问题，不应默认它会提高吞吐。

## 5. mHC 与 MoE 支线

在注意力主线完成后再考虑：

- mHC：普通残差流、2 条流、4 条流。
- MoE：Dense SwiGLU、32 experts top-4、加入 shared expert、加入前 3 层
  hash routing。

MoE 必须先构造 active-FLOPs 和前馈激活函数匹配的 Dense SwiGLU
对照组。不能把 ReLU² Dense GPT 与完整 V4 MoE 直接比较后，把所有差异
归因于稀疏专家。

## 6. 公平比较规则

### 阶段一：等 token

所有结构固定训练 2,750 steps，共 360,448,000 token。该阶段用于回答
架构在相同数据量下的效果。

固定变量：

- 数据分片、tokenizer 和纯文本 recipe；
- depth 6、dim 384、sequence length 512；
- device batch size 16、total batch size 131,072；
- seed 42、峰值学习率 3e-4；
- warmup 0、warmdown ratio 0.2；
- 两张 RTX 5090；
- 最终评估 1,048,576 token；
- 不保存 checkpoint，不做中途完整验证。

### 阶段二：等墙钟

从阶段一选出最佳结构，根据实测稳定 step time 调整最大步数，使完整运行
不超过 1,800 秒。该阶段用于最终 Hackathon 排名。

## 7. 指标

主要指标：

- 最终 `val/bpb`。

次要指标：

- `val/text_ce`；
- 墙钟时间；
- 训练 token 数；
- tokens/s；
- MFU；
- 参数量；
- 峰值显存；
- 梯度范数和训练稳定性。

## 8. 重复与决策规则

- 第一次筛选统一使用 seed 42。
- 如果候选组和 A0 的 BPB 差距小于 0.005，则使用 seed 43 复验。
- 独立随机种子才是重复实验；同一次运行中的多个日志点不是独立重复。
- 若候选组 BPB 更低，或 BPB 基本持平但吞吐提升超过 5%，则进入下一阶段。
- 若训练出现非有限 loss、最终评估缺失、退出码非零或墙钟超过 1,800 秒，
  该次运行不进入正式比较。

## 9. 结果目录约定

```text
outputs/h2/
├── baseline_plain_mha_d6_lr3e4_s42_steps2750/
├── a1_mqa_d6_lr3e4_s42_steps2750/
├── a2_shared_kv_d6_lr3e4_s42_steps2750/
└── a3_shared_kv_sink_d6_lr3e4_s42_steps2750/
```

每个正式实验至少保存：

- `train.log`
- `time.txt`
- `run_config.txt`
- `git_commit.txt`
- `git_status.txt`
- `hardware.txt`
- `source.diff`

可视化同时导出 PNG、PDF 和 CSV。

## 10. 当前状态

- A0：完成并上传。
- A1：完成。验证 BPB 为 1.3863，比 A0 高 0.0094；标准 MQA 未进入等墙钟阶段。
- A2：代码、单元测试、运行脚本和可视化已实现，尚未运行。
- A3–A4：尚未实现或运行。
