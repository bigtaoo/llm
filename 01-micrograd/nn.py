"""
第 4 步：用 Value 搭神经网络。

结构（__init__）已经写好，你需要实现前向计算 __call__、parameters() 和 zero_grad()。
    pytest 01-micrograd -k step4
"""
import random

from engine import Value


class Module:
    """所有网络组件的基类。"""

    def zero_grad(self):
        # TODO(step4): 把 self.parameters() 里每个参数的 grad 置为 0
        raise NotImplementedError("step4: 实现 zero_grad")

    def parameters(self):
        return []


class Neuron(Module):
    """一个神经元：out = tanh(w·x + b)；nonlin=False 时不加 tanh（线性输出）。"""

    def __init__(self, nin, nonlin=True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        # x 是长度为 nin 的列表，元素可以是 float 或 Value
        # TODO(step4): act = Σ w_i * x_i + b；若 self.nonlin 则返回 act.tanh()，否则返回 act
        #   提示：Python 的 sum(iterable, start) 可以指定起始值
        raise NotImplementedError("step4: 实现 Neuron.__call__")

    def parameters(self):
        # TODO(step4): 返回所有 w 和 b 组成的列表
        raise NotImplementedError("step4: 实现 Neuron.parameters")

    def __repr__(self):
        return f"{'Tanh' if self.nonlin else 'Linear'}Neuron({len(self.w)})"


class Layer(Module):
    """一层：nout 个互相独立、输入相同的神经元。"""

    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        # TODO(step4): 返回列表：每个神经元对 x 的输出
        raise NotImplementedError("step4: 实现 Layer.__call__")

    def parameters(self):
        # TODO(step4): 所有神经元的参数拼成一个扁平列表
        raise NotImplementedError("step4: 实现 Layer.parameters")

    def __repr__(self):
        return f"Layer[{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    """多层感知机。例如 MLP(3, [4, 4, 1])：3 个输入 → 4 → 4 → 1 个输出。
    除最后一层外都用 tanh；最后一层是线性的。"""

    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        self.layers = [
            Layer(sizes[i], sizes[i + 1], nonlin=(i != len(nouts) - 1))
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        # TODO(step4): 让 x 依次通过每一层。
        #   最后如果输出只有 1 个元素，直接返回那个 Value；否则返回列表。
        raise NotImplementedError("step4: 实现 MLP.__call__")

    def parameters(self):
        # TODO(step4)
        raise NotImplementedError("step4: 实现 MLP.parameters")

    def __repr__(self):
        return f"MLP[{', '.join(str(layer) for layer in self.layers)}]"
