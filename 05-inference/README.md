# 阶段 5：推理与生成（大纲）

**目标**：理解模型"回答你"的每一步发生了什么，以及为什么推理优化是 LLM 工程的核心战场。
**预计**：2 周 · **硬件**：本机

## 路线
1. **自回归解码**：一次一个 token，prefill（读提示）与 decode（逐个生成）两个阶段的性能特点。
2. **采样策略**：greedy、temperature、top-k、top-p、重复惩罚；结构化输出（约束解码）。
3. **KV Cache**：为什么能省掉大量重复计算，以及它为什么吃显存（MQA / GQA / MLA 的动机）。
4. **算子与内存**：FlashAttention 的思路（IO 感知），内存带宽为何是 decode 阶段的瓶颈。
5. **投机解码**：用小模型猜、大模型验。
6. **提示层面**：上下文学习、思维链、提示工程。

## 你会写出
- 给阶段 2 的 GPT 加 KV Cache，测加速比
- 实现各种采样策略，对比生成效果
- 一个最小的投机解码 demo

## 检查点
- prefill 和 decode 分别受什么限制（算力还是带宽）？
- KV Cache 显存怎么估算？
- temperature → 0 和 → ∞ 分别会怎样？

## 资源
- 论文：FlashAttention、*Fast Inference from Transformers via Speculative Decoding*、GQA
- Lilian Weng 关于推理优化的博客
