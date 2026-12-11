# 从零学神经网络与 LLM

一条从"一个会求导的数字"走到"部署一个自己训练的聊天模型"的路线。
原则：**每一阶段先懂原理，再从零写一个能跑的小版本。**

## 路线总览

| 阶段 | 目录 | 主题 | 你会亲手写出 | 在哪跑 | 状态 |
|---|---|---|---|---|---|
| 1 | [01-micrograd](01-micrograd/) | 神经网络基础 | 自动求导引擎 + 多层感知机 | 本机 CPU | 🟢 可开始 |
| 2 | [02-makemore-gpt](02-makemore-gpt/) | 语言模型与 Transformer | BPE 分词器 + 迷你 GPT | 本机 CPU | 大纲 |
| 3 | [03-pretraining](03-pretraining/) | 预训练 | 在 TinyStories 上从零训练小模型 | 本机 / Kaggle | 大纲 |
| 4 | [04-post-training](04-post-training/) | 后训练与对齐 | SFT + DPO / GRPO 微调 Qwen 小模型 | Kaggle | 大纲 |
| 5 | [05-inference](05-inference/) | 推理与生成 | KV Cache、采样策略、投机解码 | 本机 | 大纲 |
| 6 | [06-distillation-quantization](06-distillation-quantization/) | 蒸馏与量化 | 7B → 0.5B 蒸馏、INT4 量化 | Kaggle + 本机 | 大纲 |
| 7 | [07-deployment](07-deployment/) | 部署与应用 | vLLM 服务 + 压测、RAG、工具调用 | 本机 + 租 GPU | 大纲 |
| 8 | [08-frontier](08-frontier/) | 前沿 | 论文 / 技术报告精读笔记 | — | 大纲 |

"大纲"状态的阶段会在你学到那里时再细化成完整练习。

## 环境

本机配置：Core Ultra 7 165H、32 GB 内存、Intel Arc 核显（没有 CUDA）。

```powershell
# 第一次：创建虚拟环境并安装依赖（已帮你装好的话跳过）
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 以后每次打开终端先激活
.venv\Scripts\Activate.ps1
```

需要 GPU 的阶段（4、6、7）用 [Kaggle Notebooks](https://www.kaggle.com/code)（每周约 30 小时免费 T4/P100）或 Google Colab。

## 每一步怎么学

1. **读**该步骤的 README，先把原理和数学看懂。
2. **写**：只改标着 `TODO` 的地方。先自己想，卡住超过 20 分钟再看提示或问 Claude。
3. **测**：每个步骤都有对应测试，全绿才算过。
   ```powershell
   pytest 01-micrograd -k step1
   ```
4. **记**：在该阶段的 `NOTES.md` 里用自己的话回答思考题。
5. **讲**：不看资料，把核心概念讲给 Claude 听，让它挑毛病。

## 进度

- [ ] 阶段 1：神经网络基础
- [ ] 阶段 2：语言模型与 Transformer
- [ ] 阶段 3：预训练
- [ ] 阶段 4：后训练与对齐
- [ ] 阶段 5：推理与生成
- [ ] 阶段 6：蒸馏与量化
- [ ] 阶段 7：部署与应用
- [ ] 阶段 8：前沿
