"""把计算图以树的形式打印出来，调试用（不用改）。

    from viz import print_graph
    print_graph(loss)
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")  # 树形符号和中文在 Windows 重定向输出时也能显示


def print_graph(root, _indent="", _last=True, _seen=None):
    if _seen is None:
        _seen = set()
    branch = "" if not _indent and _last and not _seen else ("└─ " if _last else "├─ ")
    label = f"{root.label} " if root.label else ""
    op = f"[{root._op}] " if root._op else ""
    shared = "  (已在上面出现)" if id(root) in _seen else ""
    print(f"{_indent}{branch}{label}{op}data={root.data:.4f} grad={root.grad:.4f}{shared}")
    if shared:
        return
    _seen.add(id(root))
    children = list(root._prev)
    child_indent = _indent + ("   " if _last else "│  ") if branch else _indent
    for i, child in enumerate(children):
        print_graph(child, child_indent, i == len(children) - 1, _seen)
