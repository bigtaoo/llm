"""engine.py 的分步测试。运行：pytest 01-micrograd -k step1（或 step2、step3）"""
import math

import pytest

from engine import Value


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


# ----------------------------------------------------------------------
# 第 1 步：前向计算与计算图
# ----------------------------------------------------------------------
def test_step1_add_mul_values():
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    d = a * b + c
    assert isinstance(d, Value)
    assert close(d.data, 4.0)


def test_step1_records_graph():
    a, b = Value(2.0), Value(-3.0)
    e = a * b
    assert e._op == "*"
    assert e._prev == {a, b}, "_prev 应该恰好是参与运算的两个 Value"
    f = e + a
    assert f._op == "+"
    assert f._prev == {e, a}


def test_step1_with_plain_numbers():
    a = Value(3.0)
    assert close((a + 2).data, 5.0)
    assert close((a * 4).data, 12.0)


def test_step1_new_value_has_zero_grad():
    d = Value(1.0) * Value(2.0) + Value(3.0)
    assert d.grad == 0.0, "前向计算不应该改 grad"


# ----------------------------------------------------------------------
# 第 2 步：反向传播
# ----------------------------------------------------------------------
def test_step2_simple_expression():
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    d = a * b + c
    d.backward()
    assert close(d.grad, 1.0)
    assert close(a.grad, -3.0), "∂d/∂a = b"
    assert close(b.grad, 2.0), "∂d/∂b = a"
    assert close(c.grad, 1.0), "∂d/∂c = 1"


def test_step2_chain_rule():
    # README 纸上练习的那组数：L = (a*b + c) * f
    a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
    d = a * b + c
    L = d * f
    L.backward()
    assert close(L.data, -8.0)
    assert close(f.grad, 4.0), "∂L/∂f = d"
    assert close(d.grad, -2.0), "∂L/∂d = f"
    assert close(c.grad, -2.0), "∂L/∂c = ∂L/∂d · 1"
    assert close(a.grad, 6.0), "∂L/∂a = ∂L/∂d · b"
    assert close(b.grad, -4.0), "∂L/∂b = ∂L/∂d · a"


def test_step2_gradient_accumulates_add():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert close(a.grad, 2.0), "a 被用了两次，两条路径的梯度要相加（用 +=）"


def test_step2_gradient_accumulates_mul():
    a = Value(3.0)
    b = a * a
    b.backward()
    assert close(a.grad, 6.0), "∂(a·a)/∂a = 2a"


def test_step2_shared_node_deep():
    # e 在图中被两条路径使用；拓扑序不对的话 a 的梯度会算错
    a, b = Value(-2.0), Value(3.0)
    d = a * b
    e = a + b
    f = d * e
    f.backward()
    # f = (a·b)(a+b) → ∂f/∂a = b(a+b) + ab = 3·1 + (-6) = -3；∂f/∂b = a(a+b) + ab = -2 - 6 = -8
    assert close(a.grad, -3.0)
    assert close(b.grad, -8.0)


def test_step2_constant_operand():
    a = Value(4.0)
    y = a * 3 + 1
    y.backward()
    assert close(a.grad, 3.0)


# ----------------------------------------------------------------------
# 第 3 步：更多运算
# ----------------------------------------------------------------------
def grad_of(fn, x0):
    x = Value(x0)
    y = fn(x)
    y.backward()
    return y.data, x.grad


@pytest.mark.parametrize(
    "name, fn, x0, val, grad",
    [
        ("pow3", lambda x: x**3, 2.0, 8.0, 12.0),
        ("pow-1", lambda x: x**-1, 2.0, 0.5, -0.25),
        ("exp", lambda x: x.exp(), 1.0, math.e, math.e),
        ("tanh", lambda x: x.tanh(), 0.5, math.tanh(0.5), 1 - math.tanh(0.5) ** 2),
        ("relu+", lambda x: x.relu(), 2.0, 2.0, 1.0),
        ("relu-", lambda x: x.relu(), -2.0, 0.0, 0.0),
        ("neg", lambda x: -x, 2.0, -2.0, -1.0),
        ("sub", lambda x: x - 5, 2.0, -3.0, 1.0),
        ("rsub", lambda x: 1 - x, 2.0, -1.0, -1.0),
        ("radd", lambda x: 2 + x, 2.0, 4.0, 1.0),
        ("rmul", lambda x: 3 * x, 2.0, 6.0, 3.0),
        ("div", lambda x: x / 4, 2.0, 0.5, 0.25),
        ("rdiv", lambda x: 1 / x, 2.0, 0.5, -0.25),
    ],
)
def test_step3_single_op(name, fn, x0, val, grad):
    v, g = grad_of(fn, x0)
    assert close(v, val), f"{name}: 前向结果不对"
    assert close(g, grad), f"{name}: 梯度不对"


def test_step3_against_torch():
    torch = pytest.importorskip("torch")

    def build(a, b, tanh, exp, relu):
        c = a + b
        d = a * b + b**3
        c = c + c + 1
        c = c + 1 + c + (-a)
        d = d + d * 2 + relu(b + a)
        d = d + 3 * d + relu(b - a)
        e = c - d
        f = e**2
        g = f / 2.0
        g = g + 10.0 / f
        h = tanh(a / 10) + exp(b * 0.3) - 1 / (b + 0.5) + (1 - a)
        return g + h

    a, b = Value(-4.0), Value(2.0)
    out = build(a, b, Value.tanh, Value.exp, Value.relu)
    out.backward()

    at = torch.tensor(-4.0, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    outt = build(at, bt, torch.tanh, torch.exp, torch.relu)
    outt.backward()

    assert abs(out.data - outt.item()) < 1e-6, "前向结果与 PyTorch 不一致"
    assert abs(a.grad - at.grad.item()) < 1e-6, f"a.grad={a.grad}，PyTorch={at.grad.item()}"
    assert abs(b.grad - bt.grad.item()) < 1e-6, f"b.grad={b.grad}，PyTorch={bt.grad.item()}"
