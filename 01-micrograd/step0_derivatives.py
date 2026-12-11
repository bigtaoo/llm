"""
第 0 步：导数的直觉。

运行：python 01-micrograd/step0_derivatives.py

每一段先在纸上算，把答案填进标着 TODO 的地方，再运行，看手算和数值导数是否一致。
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows 下输出被重定向时也能打印中文

h = 1e-6  # 一个很小的扰动


def show(name, numeric, analytic):
    if analytic is None:
        print(f"  {name:<12} 数值导数 = {numeric:10.4f}    手算 = (待填)")
    else:
        ok = "✓" if abs(numeric - analytic) < 1e-3 else "✗ 不一致，再想想"
        print(f"  {name:<12} 数值导数 = {numeric:10.4f}    手算 = {analytic:10.4f}  {ok}")


# ---------------------------------------------------------------
# 1. 单变量：f(x) = 3x² - 4x + 5
# ---------------------------------------------------------------
print("1. f(x) = 3x² - 4x + 5 的导数")


def f(x):
    return 3 * x**2 - 4 * x + 5


def f_prime(x):
    # TODO: 手算 f'(x)，写成关于 x 的表达式并 return。
    return None


for x in [-2.0, 0.0, 2 / 3, 3.0]:
    numeric = (f(x + h) - f(x)) / h
    show(f"x = {x:.3f}", numeric, f_prime(x))

print("  思考：x = 2/3 时导数为什么是 0？在函数图像上意味着什么？\n")


# ---------------------------------------------------------------
# 2. 多变量：d = a*b + c，分别对 a、b、c 求偏导
# ---------------------------------------------------------------
print("2. d = a*b + c 的偏导（a=2, b=-3, c=10）")
a, b, c = 2.0, -3.0, 10.0
d = a * b + c

# 每次只让一个变量动一点点
dd_da_num = ((a + h) * b + c - d) / h
dd_db_num = (a * (b + h) + c - d) / h
dd_dc_num = (a * b + (c + h) - d) / h

# TODO: 手算三个偏导，填数字（或用 a、b、c 写表达式）
dd_da = None
dd_db = None
dd_dc = None

show("∂d/∂a", dd_da_num, dd_da)
show("∂d/∂b", dd_db_num, dd_db)
show("∂d/∂c", dd_dc_num, dd_dc)
print()


# ---------------------------------------------------------------
# 3. 链式法则：L = d * f，其中 d = a*b + c
# ---------------------------------------------------------------
print("3. 链式法则：L = (a*b + c) * f（f=-2）")
f_ = -2.0


def L_of(a, b, c, f_):
    return (a * b + c) * f_


L = L_of(a, b, c, f_)
dL_da_num = (L_of(a + h, b, c, f_) - L) / h

# TODO: 用链式法则 ∂L/∂a = ∂L/∂d · ∂d/∂a 手算
dL_dd = None
dL_da = None if dL_dd is None or dd_da is None else dL_dd * dd_da

show("∂L/∂a", dL_da_num, dL_da)
print("\n  反向传播就是把第 3 段的做法自动化：从 L 出发，沿计算图往回，把局部导数一路乘下去。")
