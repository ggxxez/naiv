"""The questions a person should answer about a program somebody else, or some AI, wrote.

naiv guarantees that the fast program does what the obvious one says. It cannot know whether the obvious one says what was meant. So
this module changes the program in small ways that are easy to get wrong (< or <=, i or i + 1, min or max), finds a tiny input on which
the change would show, and asks about that input. Whoever knows the problem can answer without reading the code.
"""
from __future__ import annotations

import ast
import copy
import itertools
import random

from .engine import Fast, written_type
from .reference import python

SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
OPPOSITE = {"min": "max", "max": "min", "any": "all", "all": "any"}


def variants(tree):
    """(what is different, the changed program) for every small change."""
    nodes = [n for n in ast.walk(tree) if hasattr(n, "lineno")]
    for k, n in enumerate(nodes):
        def changed(edit, k=k):
            other = copy.deepcopy(tree)
            edit([m for m in ast.walk(other) if hasattr(m, "lineno")][k])
            return ast.fix_missing_locations(other)
        if isinstance(n, ast.Compare):
            for at, op in enumerate(n.ops):
                if type(op) in SWAP:
                    yield f"{ast.unparse(n)}: equal values", changed(lambda m, at=at, op=op: m.ops.__setitem__(at, SWAP[type(op)]()))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            if n.func.id in OPPOSITE and not (n.func.id in ("min", "max") and len(n.args) > 1):
                yield f"{n.func.id} or {OPPOSITE[n.func.id]}", changed(lambda m: setattr(m.func, "id", OPPOSITE[m.func.id]))
            if n.func.id == "range":
                for at in range(len(n.args[:2])):
                    for by in (1, -1):
                        yield f"{ast.unparse(n)}: where it starts and ends", changed(lambda m, at=at, by=by: m.args.__setitem__(at, ast.BinOp(m.args[at], ast.Add(), ast.Constant(by))))
            for key in n.keywords:
                if key.arg == "default" and isinstance(key.value, ast.Constant) and isinstance(key.value.value, int):
                    def other(m):
                        given = next(x for x in m.keywords if x.arg == "default")
                        given.value = ast.Constant(given.value.value + 1)
                    yield "nothing to choose from", changed(other)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
            yield f"{ast.unparse(n)}: plus or minus", changed(lambda m: setattr(m, "op", ast.Sub() if isinstance(m.op, ast.Add) else ast.Add()))
        elif isinstance(n, ast.If) or isinstance(n, ast.IfExp):
            yield f"if {ast.unparse(n.test)}", changed(lambda m: setattr(m, "test", ast.UnaryOp(ast.Not(), m.test)))


def small(note, r, size):
    """A tiny argument that a person can take in."""
    depth, text = written_type(ast.unparse(note))
    text = "list[" * depth + text + "]" * depth
    number = {"int": lambda: r.randrange(1, 7), "float": lambda: r.randrange(1, 13) / 2, "str": lambda: r.choice("abc"), "bool": lambda: r.random() < 0.5}
    if text == "str":
        return "".join(r.choice("abc") for _ in range(size))
    if text in number:
        return number[text]()
    inner = text.removeprefix("list[").removesuffix("]")
    if inner in number:
        return [number[inner]() for _ in range(size)]
    return [[number[inner.removeprefix("list[").removesuffix("]")]() for _ in range(2)] for _ in range(size)]


def outcome(f, args):
    """What a program answers, or the error it stops with."""
    try:
        return f(*args)
    except Exception as e:  # noqa: BLE001
        return e


def questions(f: Fast, most=5, tries=400, seed=1):
    """The few small inputs that tell the program from most of its variants: ([(arguments, answer, what it settles)], how many variants these
    rule out, how many there are, how many of the inputs tried had an answer)."""
    right = python(f)
    others = []
    for what, tree in variants(f.tree):
        g = Fast.__new__(Fast)
        g.__dict__.update(f.__dict__)
        g.tree = tree
        others.append((what, python(g)))
    r = random.Random(seed)
    tables, answered = {}, 0
    for k in range(tries):
        size = [1, 2, 2, 3, 3, 3, 4, 4][k % 8]
        args = [small(a.annotation, r, size) for a in f.tree.args.args]
        answer = outcome(right, args)
        if isinstance(answer, Exception):  # the program does not say what should happen
            continue
        answered += 1
        shows = frozenset(i for i, (_, g) in enumerate(others) if isinstance(other := outcome(g, args), Exception) or other != answer)
        weight = sum(len(a) if isinstance(a, (list, str)) else 1 for a in args) + sum(len(set(map(str, a))) for a in args if isinstance(a, list)) / 10
        if shows:
            tables[repr(args)] = (args, answer, shows, weight)
    left, asked = set().union(*(t[2] for t in tables.values())) if tables else set(), []
    whole = len(left)
    while left and len(asked) < most:
        args, answer, shows, _ = max(tables.values(), key=lambda t: (len(t[2] & left) / (3 + t[3]), -t[3]))
        asked.append((args, answer, list(dict.fromkeys(others[i][0] for i in sorted(shows & left)))))
        left -= shows
    return asked, whole - len(left), len(others), answered


def spoken(f, args):
    names = [a.arg for a in f.tree.args.args]
    return ", ".join(f"{n} = {a!r}" for n, a in itertools.zip_longest(names, args))
