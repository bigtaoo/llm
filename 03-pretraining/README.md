# 阶段 3：预训练（大纲）

**目标**：理解一个基座模型是怎么"读完互联网"的，并在小规模上亲手跑一遍完整的预训练。
**预计**：3–4 周 · **硬件**：本机可跑 10M 级模型；更大的用 Kaggle

## 路线
1. **数据**：数据来源、清洗、去重、质量过滤、配比；tokenize 后打包成训练序列。数据质量往往比模型结构更重要。
2. **Scaling Laws**：Kaplan（2020）与 Chinchilla（2022）。给定算力，参数量和数据量怎么分配？
3. **训练工程**：AdamW、学习率 warmup 与 cosine 衰减、梯度裁剪、混合精度（bf16）、梯度累积。
4. **稳定性**：loss spike、初始化、权重衰减、监控哪些指标。
5. **分布式（概念为主）**：数据并行 → FSDP / ZeRO → 张量并行 → 流水线并行。为什么千亿参数的模型要这么切？
6. **评测**：验证集困惑度（perplexity）、下游基准，以及 base 模型"会续写不会对话"的特点。

## 你会写出
- 在 TinyStories 上从零预训练一个约 10–50M 参数的 GPT，能写出通顺的小故事
- 一张"参数量 vs 最终 loss"的小型 scaling 曲线

## 检查点
- 为什么 Chinchilla 认为当年的大模型"训练不足"？
- 混合精度为什么能省显存又基本不掉精度？
- FSDP 切的是什么？

## 资源
- Karpathy **nanochat**（从预训练到聊天的完整小流程）、nanoGPT、"Let's reproduce GPT-2"
- Hugging Face *The Ultra-Scale Playbook*（分布式训练）
- 论文：*Scaling Laws for Neural Language Models*、*Training Compute-Optimal LLMs*（Chinchilla）
- TinyStories 论文与数据集
