# 阶段 1：神经网络基础 —— 从零写一个自动求导引擎

**目标**：用约 150 行纯 Python 写出 micrograd，一个能自动求梯度的标量引擎，再用它搭建并训练一个多层感知机（MLP）。
写完之后你会真正明白：神经网络是什么、"训练"在做什么、反向传播为什么能工作。PyTorch 的 `loss.backward()` 本质上做的是同一件事，只是把标量换成了张量。

**预计时间**：2–3 周，每周 10 小时左右。

**推荐配套视频**：Karpathy《The spelled-out intro to neural networks and backpropagation: building micrograd》（YouTube，约 2.5 小时）。
建议**先看到他手动反向传播那段（约前 50 分钟）**，然后关掉视频自己写第 1–2 步，写完再看后半段对照。

---

## 文件

| 文件 | 作用 | 你要改吗 |
|---|---|---|
| `step0_derivatives.py` | 导数直觉练习，直接运行 | 填几个空 |
| `engine.py` | `Value` 类：自动求导核心 | ✏️ 主要工作 |
| `nn.py` | `Neuron` / `Layer` / `MLP` | ✏️ |
| `train.py` | 训练循环 + 数据集 + 画决策边界 | ✏️ 一小部分 |
| `viz.py` | 把计算图打印出来，调试用 | 不用改 |
| `tests/` | 分步测试 | 不用改（别偷看着写 😉） |
| `NOTES.md` | 你的思考题笔记 | ✏️ |

所有命令都在 `D:\llm` 下、激活虚拟环境后运行。

---

## 数学小抄（只用到这些）

**1. 导数 = 输入微微一动，输出跟着动多少**

$$f'(x) = \lim_{h\to 0}\frac{f(x+h)-f(x)}{h}$$

不用背公式。程序里取 `h = 1e-6` 直接算，叫"数值导数"。它是检验你求导对不对的万能工具。

常用的几个：$(x^n)' = n x^{n-1}$，$(e^x)' = e^x$，$(\tanh x)' = 1-\tanh^2 x$。

**2. 偏导数 = 多个输入时，只动其中一个**

$d = a \cdot b + c$：只动 $a$，$d$ 的变化率是 $b$，即 $\partial d/\partial a = b$；同理 $\partial d/\partial b = a$，$\partial d/\partial c = 1$。

**3. 链式法则 = 变化率沿路径相乘**（整个反向传播就靠这一条）

若 $L = d \cdot f$，而 $d = a\cdot b + c$，那么

$$\frac{\partial L}{\partial a} = \frac{\partial L}{\partial d}\cdot\frac{\partial d}{\partial a} = f \cdot b$$

直觉：$a$ 动一点 → $d$ 动 $b$ 倍 → $L$ 再动 $f$ 倍。

**4. 梯度下降 = 沿着让 loss 变小的方向挪一小步**

参数 $p$ 的梯度 $\partial L/\partial p > 0$ 说明增大 $p$ 会让 $L$ 变大，那就减小它：

$$p \leftarrow p - \text{lr}\cdot\frac{\partial L}{\partial p}$$

`lr`（学习率）是步长。神经网络的"训练"就是把这一步重复成千上万次。

---

## 步骤

### 第 0 步：导数的直觉
```powershell
python 01-micrograd/step0_derivatives.py
```
按文件里的提示，先在纸上算，再填空验证。没有测试，跑通、看懂就行。

### 第 1 步：前向计算与计算图 —— `engine.py`
实现 `__add__` 和 `__mul__` 的**前向部分**：算出结果，同时记住"我是由谁、通过什么运算得到的"（`_prev`、`_op`）。
这样每次计算都会悄悄搭出一张**计算图**。

```powershell
pytest 01-micrograd -k step1
```
可以用 `viz.py` 看看你搭出来的图：
```python
from engine import Value; from viz import print_graph
a = Value(2.0, label="a"); b = Value(-3.0, label="b"); c = Value(10.0, label="c")
d = a * b + c; d.label = "d"
print_graph(d)
```

**先做个纸上练习**：对 `L = (a*b + c) * f`，取 a=2、b=-3、c=10、f=-2，手算 L 对每个变量的偏导。第 2 步的测试用的就是这组数。

### 第 2 步：反向传播 —— `engine.py`
1. 给 `__add__`、`__mul__` 补上 `_backward`：已知 `out.grad`，把梯度传给输入。
2. 实现 `backward()`：拓扑排序 → 把自己的 grad 设为 1 → 逆序调用每个节点的 `_backward`。

```powershell
pytest 01-micrograd -k step2
```
⚠️ 经典坑：`b = a + a` 时，`a.grad` 应该是 2。想想 `_backward` 里该用 `=` 还是 `+=`。

### 第 3 步：更多运算 —— `engine.py`
实现 `**`（常数次幂）、`exp`、`tanh`、`relu`，它们各自需要 `_backward`。
然后用已有运算**一行组合**出 `-a`、`a - b`、`a / b`、`2 * a`、`1 - a` 等，这些不需要写 `_backward`。为什么？想清楚这一点很重要。

```powershell
pytest 01-micrograd -k step3
```
这一步的测试会和 PyTorch 的结果逐个对比梯度。

### 第 4 步：搭建神经网络 —— `nn.py`
- `Neuron`：$\tanh(\sum_i w_i x_i + b)$
- `Layer`：一排独立的神经元
- `MLP`：一层层串起来
- `parameters()`：收集所有可训练参数；`zero_grad()`：清零梯度

```powershell
pytest 01-micrograd -k step4
```

### 第 5 步：训练 —— `train.py`
实现 `mse_loss` 和训练循环：**前向 → 算 loss → 清零梯度 → 反向 → 更新参数**。这五行就是所有神经网络训练的骨架，到 GPT 也不会变。

```powershell
pytest 01-micrograd -k step5
python 01-micrograd/train.py      # 训练 moons 数据集，生成 moons.png 决策边界图
```

### 收尾
- 全部测试通过：`pytest 01-micrograd`
- 回答 `NOTES.md` 里的思考题
- 做 1–2 个"拓展实验"（见 NOTES.md 末尾）
- 把核心概念讲给 Claude 听

---

## 检查点：学完你应该能回答
- 计算图是什么？为什么前向时就要把它记下来？
- 反向传播为什么要逆拓扑序？
- 为什么梯度要累加（`+=`）？为什么每步训练前要清零？
- 学习率太大、太小分别会发生什么？
- 一个神经元、一层、一个 MLP，各自的数学形式是什么？
