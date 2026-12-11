"""
micrograd 的核心：一个能自动求导的标量 Value。

按 README 的步骤填写标着 TODO 的地方。每完成一步，运行对应测试，例如：
    pytest 01-micrograd -k step1
"""
import math


class Value:
    """包装一个标量，并记住它是怎么算出来的，以便反向求梯度。"""

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0                 # ∂L/∂self，由反向传播填充；初始为 0
        self._backward = lambda: None   # 把 out.grad 传回给输入的函数（第 2 步）
        self._prev = set(_children)     # 由哪些 Value 计算得到
        self._op = _op                  # 产生它的运算，调试和可视化用
        self.label = label

    def __repr__(self):
        name = f"{self.label}=" if self.label else ""
        return f"Value({name}data={self.data:.4f}, grad={self.grad:.4f})"

    # ------------------------------------------------------------------
    # 第 1 步：前向计算 —— 加法和乘法，同时记录计算图
    # 第 2 步：回到这里，给它们补上 _backward
    # ------------------------------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)  # 允许 a + 2
        # TODO(step1): 创建 out：data 是两者之和，_children 是 (self, other)，_op 是 "+"
        # TODO(step2): 定义 _backward 并挂到 out 上：out.grad 怎样传给 self 和 other？
        #   提示：∂(a+b)/∂a = 1。想想为什么要用 += 而不是 =。
        # 最后 return out
        raise NotImplementedError("step1: 实现 __add__")

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)  # 允许 a * 2
        # TODO(step1): 创建 out：data 是两者之积，_op 是 "*"
        # TODO(step2): 定义 _backward。提示：∂(a·b)/∂a = b
        raise NotImplementedError("step1: 实现 __mul__")

    # ------------------------------------------------------------------
    # 第 2 步：反向传播
    # ------------------------------------------------------------------
    def backward(self):
        """从当前节点（通常是 loss）出发，求出图中每个节点的 grad。"""
        # TODO(step2):
        #   1. 拓扑排序：构造列表 topo，保证每个节点都排在它所有输入的后面。
        #      提示：深度优先遍历 + visited 集合；先递归处理所有 _prev，再把自己 append 进去。
        #   2. self.grad = 1.0       （∂L/∂L = 1）
        #   3. 逆序遍历 topo，依次调用每个节点的 _backward()
        raise NotImplementedError("step2: 实现 backward")

    # ------------------------------------------------------------------
    # 第 3 步：更多基本运算（每个都需要自己的 _backward）
    # ------------------------------------------------------------------
    def __pow__(self, k):
        """self ** k，k 只能是普通的 int/float 常数。"""
        assert isinstance(k, (int, float)), "只支持常数次幂"
        # TODO(step3): out.data = self.data ** k，_op 用 f"**{k}"
        #   导数：∂(x^k)/∂x = k · x^(k-1)
        raise NotImplementedError("step3: 实现 __pow__")

    def exp(self):
        # TODO(step3): 导数 ∂(e^x)/∂x = e^x，正好是 out.data
        raise NotImplementedError("step3: 实现 exp")

    def tanh(self):
        # TODO(step3): 导数 ∂tanh(x)/∂x = 1 - tanh(x)²，同样可以用 out.data 算
        raise NotImplementedError("step3: 实现 tanh")

    def relu(self):
        # TODO(step3): relu(x) = max(0, x)；x > 0 时导数为 1，否则为 0
        raise NotImplementedError("step3: 实现 relu")

    # ------------------------------------------------------------------
    # 第 3 步（续）：组合运算 —— 每个都用上面已有的运算写一行即可，不需要 _backward
    # ------------------------------------------------------------------
    def __neg__(self):              # -self
        raise NotImplementedError("step3: 实现 __neg__")

    def __sub__(self, other):       # self - other
        raise NotImplementedError("step3: 实现 __sub__")

    def __rsub__(self, other):      # other - self，例如 1 - a
        raise NotImplementedError("step3: 实现 __rsub__")

    def __radd__(self, other):      # other + self，例如 2 + a
        raise NotImplementedError("step3: 实现 __radd__")

    def __rmul__(self, other):      # other * self，例如 2 * a
        raise NotImplementedError("step3: 实现 __rmul__")

    def __truediv__(self, other):   # self / other。提示：除以 x 等于乘以 x**-1
        raise NotImplementedError("step3: 实现 __truediv__")

    def __rtruediv__(self, other):  # other / self，例如 1 / a
        raise NotImplementedError("step3: 实现 __rtruediv__")
