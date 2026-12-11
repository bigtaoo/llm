# 阶段 2：语言模型与 Transformer（大纲）

**目标**：从"数一数哪个字母后面跟哪个字母"出发，一步步走到自己写出一个 GPT。
**预计**：3–4 周 · **硬件**：本机 CPU 足够（模型很小）

## 路线
1. **Bigram 语言模型**：统计计数版 → 神经网络版。理解"语言模型 = 预测下一个 token 的概率分布"，以及负对数似然（交叉熵）loss。
2. **MLP 语言模型**（Bengio 2003）：词嵌入、上下文窗口、train/val 划分、过拟合。
3. **训练的细节**：初始化、BatchNorm / LayerNorm、激活值和梯度的统计诊断。
4. **注意力机制**：用加权平均"偷看"前文 → 自注意力 → 因果掩码 → 多头。
5. **Transformer block**：注意力 + FFN + 残差 + LayerNorm，位置编码（绝对位置 → RoPE）。
6. **迷你 GPT**：在莎士比亚或中文小说上训练字符级 GPT，生成文本。
7. **分词器**：手写 BPE，理解为什么"strawberry 里有几个 r"对 LLM 很难。

## 你会写出
- `bigram.py`、`mlp_lm.py`、`gpt.py`（约 200 行的完整 GPT）、`bpe.py`

## 检查点
- 自注意力的 Q、K、V 各是什么？为什么要除以 √d？
- 因果掩码的作用？去掉它会发生什么？
- 残差连接和 LayerNorm 为什么让深层网络能训练？
- BPE 是怎么合并出词表的？

## 资源
- Karpathy *Zero to Hero*：makemore 系列（第 2–5 集）、"Let's build GPT"、"Let's build the GPT Tokenizer"
- 论文 *Attention Is All You Need*（2017）
- Jay Alammar *The Illustrated Transformer*
- 《动手学深度学习》第 9–11 章
