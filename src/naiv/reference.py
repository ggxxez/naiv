"""The meaning of a naiv program: what Python itself answers.

The same source runs in CPython. The one change is that functions which call themselves remember their results, because
without that Python would take exponential time on programs that naiv runs in a moment.
"""
from __future__ import annotations

import ast
import functools
import sys
import threading


class _Remember(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == node.name for x in ast.walk(node)):
            node.decorator_list = [ast.Name("_remember", ast.Load())]
        else:
            node.decorator_list = []
        return node


def python(fast):
    """The plain Python version of a function made with `fast`."""
    tree = ast.fix_missing_locations(ast.Module([_Remember().visit(ast.parse(ast.unparse(fast.tree)).body[0])], []))
    space = {**fast.function.__globals__, "_remember": functools.lru_cache(maxsize=None)}
    if fast.function.__closure__:
        space |= dict(zip(fast.function.__code__.co_freevars, (c.cell_contents for c in fast.function.__closure__)))
    exec(compile(tree, "<naiv reference>", "exec"), space)
    inner = space[fast.tree.name]

    def call(*args):
        """In a thread with a deep stack, since these programs recurse deeply."""
        box = []

        def run():
            try:
                box.append((True, inner(*args)))
            except BaseException as e:  # noqa: BLE001  (handed on to the caller)
                box.append((False, e))
        before, size = sys.getrecursionlimit(), threading.stack_size(256 << 20)
        sys.setrecursionlimit(100_000)
        try:
            t = threading.Thread(target=run)
            t.start()
            t.join()
        finally:
            sys.setrecursionlimit(before)
            threading.stack_size(size)
        good, value = box[0]
        if good:
            return value
        raise value
    return call
