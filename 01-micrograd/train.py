"""
第 5 步：训练。

    pytest 01-micrograd -k step5
    python 01-micrograd/train.py
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")  # Windows 下输出被重定向时也能打印中文

from engine import Value  # noqa: E402
from nn import MLP  # noqa: E402


# ----------------------------------------------------------------------
# 数据集（已写好）
# ----------------------------------------------------------------------
def tiny_dataset():
    """4 个样本，3 个特征，标签是 +1 / -1。"""
    X = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]
    y = [1.0, -1.0, -1.0, 1.0]
    return X, y


def make_moons(n=60, noise=0.1, seed=0):
    """两个交错的半月形，二维点，标签 +1 / -1。直线分不开，需要非线性模型。"""
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n):
        t = math.pi * rng.random()
        if i % 2 == 0:
            px, py, label = math.cos(t), math.sin(t), 1.0
        else:
            px, py, label = 1 - math.cos(t), 0.5 - math.sin(t), -1.0
        X.append([px + rng.gauss(0, noise), py + rng.gauss(0, noise)])
        y.append(label)
    return X, y


# ----------------------------------------------------------------------
# 你来实现
# ----------------------------------------------------------------------
def mse_loss(model, X, y):
    """均方误差：所有样本 (预测 - 标签)² 的**平均值**，返回一个 Value。"""
    # TODO(step5): 对每个样本 x 调用 model(x) 得到预测，与标签相减、平方，求平均
    raise NotImplementedError("step5: 实现 mse_loss")


def train(model, X, y, steps=100, lr=0.1, verbose=True):
    """梯度下降训练 steps 步，返回每一步的 loss 值（float 列表）。"""
    history = []
    for step in range(steps):
        # TODO(step5): 训练的五步
        #   1. 前向：loss = mse_loss(model, X, y)
        #   2. 清零梯度：model.zero_grad()      ← 想想为什么必须在 backward 之前
        #   3. 反向：loss.backward()
        #   4. 更新：对每个参数 p，p.data -= lr * p.grad
        #   5. 记录：history.append(loss.data)
        raise NotImplementedError("step5: 实现训练循环")
        if verbose and (step % 10 == 0 or step == steps - 1):
            print(f"  step {step:4d}  loss {history[-1]:.4f}")
    return history


# ----------------------------------------------------------------------
# 工具（已写好）
# ----------------------------------------------------------------------
def accuracy(model, X, y):
    correct = sum((model(x).data > 0) == (t > 0) for x, t in zip(X, y))
    return correct / len(X)


def plot_decision_boundary(model, X, y, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  （未安装 matplotlib/numpy，跳过画图）")
        return
    xs = np.linspace(-1.5, 2.5, 50)
    ys = np.linspace(-1.0, 1.5, 50)
    Z = np.array([[model([float(a), float(b)]).data for a in xs] for b in ys])
    plt.figure(figsize=(6, 4))
    plt.contourf(xs, ys, Z > 0, alpha=0.3, cmap="coolwarm")
    pts = np.array(X)
    plt.scatter(pts[:, 0], pts[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=25)
    plt.title("micrograd MLP decision boundary")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    print(f"  决策边界已保存到 {path}")


if __name__ == "__main__":
    random.seed(1337)

    print("== 小数据集：MLP(3, [4, 4, 1]) ==")
    model = MLP(3, [4, 4, 1])
    X, y = tiny_dataset()
    train(model, X, y, steps=100, lr=0.1)
    print("  预测：", [round(model(x).data, 3) for x in X], " 标签：", y)

    print("\n== moons：MLP(2, [8, 8, 1]) ==")
    model = MLP(2, [8, 8, 1])
    X, y = make_moons()
    train(model, X, y, steps=100, lr=0.2)  # 纯 Python 很慢，大约要跑 15 秒
    print(f"  准确率：{accuracy(model, X, y):.0%}")
    plot_decision_boundary(model, X, y, Path(__file__).parent / "moons.png")
