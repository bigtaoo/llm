"""nn.py 与 train.py 的测试。运行：pytest 01-micrograd -k step4（或 step5）"""
import math
import random

import pytest

from engine import Value
from nn import MLP, Layer, Neuron


# ----------------------------------------------------------------------
# 第 4 步：神经网络
# ----------------------------------------------------------------------
def test_step4_parameter_counts():
    assert len(Neuron(3).parameters()) == 4, "3 个权重 + 1 个偏置"
    assert len(Layer(3, 4).parameters()) == 16
    assert len(MLP(3, [4, 4, 1]).parameters()) == 41, "(3+1)·4 + (4+1)·4 + (4+1)·1"


def test_step4_parameters_are_values():
    assert all(isinstance(p, Value) for p in MLP(2, [3, 1]).parameters())


def test_step4_neuron_forward():
    n = Neuron(2)
    n.w[0].data, n.w[1].data, n.b.data = 0.5, -1.0, 0.1
    assert abs(n([1.0, 2.0]).data - math.tanh(-1.4)) < 1e-9
    lin = Neuron(2, nonlin=False)
    lin.w[0].data, lin.w[1].data, lin.b.data = 0.5, -1.0, 0.1
    assert abs(lin([1.0, 2.0]).data - (-1.4)) < 1e-9


def test_step4_output_shapes():
    out = Layer(3, 4)([1.0, 2.0, 3.0])
    assert isinstance(out, list) and len(out) == 4
    assert isinstance(MLP(3, [4, 1])([1.0, 2.0, 3.0]), Value), "单输出时返回 Value 本身"
    out2 = MLP(3, [4, 2])([1.0, 2.0, 3.0])
    assert isinstance(out2, list) and len(out2) == 2


def test_step4_zero_grad():
    model = MLP(2, [3, 1])
    for p in model.parameters():
        p.grad = 1.0
    model.zero_grad()
    assert all(p.grad == 0.0 for p in model.parameters())


def test_step4_matches_torch():
    torch = pytest.importorskip("torch")
    random.seed(0)
    model = MLP(2, [3, 1])
    x = [0.5, -1.5]
    out = model(x)
    (out * out).backward()

    l1, l2 = model.layers
    W1 = torch.tensor([[w.data for w in n.w] for n in l1.neurons], dtype=torch.float64, requires_grad=True)
    b1 = torch.tensor([n.b.data for n in l1.neurons], dtype=torch.float64, requires_grad=True)
    W2 = torch.tensor([[w.data for w in n.w] for n in l2.neurons], dtype=torch.float64, requires_grad=True)
    b2 = torch.tensor([n.b.data for n in l2.neurons], dtype=torch.float64, requires_grad=True)
    xt = torch.tensor(x, dtype=torch.float64)
    outt = (W2 @ torch.tanh(W1 @ xt + b1) + b2)[0]  # 最后一层是线性的
    (outt * outt).backward()

    assert abs(out.data - outt.item()) < 1e-9, "前向结果与 PyTorch 不一致"
    for i, n in enumerate(l1.neurons):
        for j, w in enumerate(n.w):
            assert abs(w.grad - W1.grad[i, j].item()) < 1e-9
        assert abs(n.b.grad - b1.grad[i].item()) < 1e-9
    for j, w in enumerate(l2.neurons[0].w):
        assert abs(w.grad - W2.grad[0, j].item()) < 1e-9
    assert abs(l2.neurons[0].b.grad - b2.grad[0].item()) < 1e-9


# ----------------------------------------------------------------------
# 第 5 步：训练
# ----------------------------------------------------------------------
def test_step5_mse_loss_value():
    from train import mse_loss, tiny_dataset

    random.seed(0)
    model = MLP(3, [4, 1])
    X, y = tiny_dataset()
    loss = mse_loss(model, X, y)
    assert isinstance(loss, Value)
    expected = sum((model(x).data - t) ** 2 for x, t in zip(X, y)) / len(X)
    assert abs(loss.data - expected) < 1e-9, "应该是平均值，不是总和"


def test_step5_training_reduces_loss():
    from train import tiny_dataset, train

    random.seed(0)
    model = MLP(3, [4, 4, 1])
    X, y = tiny_dataset()
    history = train(model, X, y, steps=100, lr=0.1, verbose=False)
    assert len(history) == 100
    assert all(isinstance(h, float) for h in history), "history 里存 loss.data（float），不是 Value"
    assert history[-1] < 0.05, f"100 步后 loss 应 < 0.05，实际 {history[-1]:.4f}"
    assert history[-1] < history[0]


def test_step5_learns_moons():
    from train import accuracy, make_moons, train

    random.seed(1337)
    model = MLP(2, [8, 1])  # 用小一点的网络和数据，让测试几秒内跑完
    X, y = make_moons(n=40)
    train(model, X, y, steps=100, lr=0.3, verbose=False)
    assert accuracy(model, X, y) >= 0.9
