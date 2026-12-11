# 阶段 4：后训练与对齐（大纲）

**目标**：把一个只会续写的基座模型变成会对话、守规矩、会推理的助手。
**预计**：3–4 周 · **硬件**：Kaggle / Colab 免费 GPU（T4 16GB），模型选 Qwen 0.5B–1.5B

## 路线
1. **SFT（监督微调）**：对话模板（chat template）、只对回答部分算 loss、数据格式。
2. **参数高效微调**：LoRA 与 QLoRA。为什么只训练低秩矩阵就够用？
3. **偏好对齐**：
   - RLHF：奖励模型 + PPO（理解原理，不一定亲手跑）
   - DPO：不需要奖励模型的直接偏好优化（亲手跑）
   - Constitutional AI / RLAIF：用 AI 反馈代替人工标注
4. **推理能力的强化学习**：RLVR（可验证奖励）与 GRPO。看着模型在数学题上的思维链越来越长。
5. **评测**：对齐前后的对比，以及奖励作弊（reward hacking）现象。

## 你会写出
- 对 Qwen 小模型做 SFT → DPO，前后效果对比
- 用 TRL 的 GRPO 训练模型解 GSM8K 数学题，画出奖励和回答长度曲线

## 检查点
- SFT 和预训练的 loss 有什么不同？
- DPO 的 loss 在直觉上做了什么？
- GRPO 和 PPO 的区别？为什么"组内相对"就能省掉价值网络？
- 什么是奖励作弊？举个例子。

## 资源
- 论文：InstructGPT、DPO、Constitutional AI、DeepSeekMath（GRPO）、DeepSeek-R1
- Hugging Face TRL 文档与示例
- Nathan Lambert *RLHF Book*
