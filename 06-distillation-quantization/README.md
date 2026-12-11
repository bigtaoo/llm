# 阶段 6：蒸馏与量化（大纲）

**目标**：把大模型的能力"装进"小模型，把模型"压"到能在笔记本上跑。
**预计**：2 周 · **硬件**：蒸馏用 Kaggle；量化后的推理在本机

## 路线
1. **知识蒸馏**：
   - 经典 logits 蒸馏（Hinton 2015）：soft label、温度、KL 散度
   - 序列级 / 数据蒸馏：大模型生成数据，小模型做 SFT（如 DeepSeek-R1-Distill 系列）
   - on-policy 蒸馏：学生自己生成，老师打分
2. **量化**：
   - 基础：浮点格式（fp32 / bf16 / fp8）、对称与非对称量化、per-channel / per-group
   - 训练后量化：GPTQ、AWQ；GGUF 格式与 llama.cpp 的 Q4_K_M 等档位
   - 量化感知训练（了解）
3. **剪枝与其他**：结构化剪枝、MoE 专家裁剪（了解）。

## 你会写出
- 手写一个 INT8 / INT4 量化与反量化，测误差
- 用 Qwen 7B 当老师蒸馏 0.5B 学生，在同一评测集上对比
- 把模型转成 GGUF，在本机用 llama.cpp 跑起来，对比不同量化档位的速度与质量

## 检查点
- 为什么 logits 蒸馏比只用硬标签信息更多？
- 4-bit 量化为什么能基本不掉点？哪些层最怕量化？
- 7B 模型 Q4 量化后大约占多少内存？

## 资源
- 论文：*Distilling the Knowledge in a Neural Network*、GPTQ、AWQ、DeepSeek-R1（蒸馏部分）
- llama.cpp 文档（量化与 GGUF）
