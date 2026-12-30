"""Programs for which an earlier version gave a wrong answer, stopped, or hung. Each must agree with Python now; the last few may be refused."""
import ast
import inspect
import math
import random
import time

import pytest
from fuzz import same

from naiv import NaivError, fast
from naiv.engine import Fast, load

INF, NAN = float("inf"), float("nan")
BIG = 2**63 - 1

AGREE = {
    # values that compare the two sides
    "equal_or_not": ("def f(a, b): return sum(5 if x == y else 9 for x in a for y in b)", ([1, 2], [1, 2, 3])),
    "points": ("def f(a, b): return sum(2 * (x > y) + (x == y) for x in a for y in b)", ([1, 4, 4], [0, 1, 4, 9])),
    "by_flag": ("def f(a, p): return [sum(a[j] if p[j] else i for j in range(len(a))) for i in range(len(a))]", ([10, 20], [True, False])),
    "unlike": ("def f(a): return [sum(a[j] if j != i else 0 for j in range(len(a))) for i in range(len(a))]", ([3, 4, 5],)),
    # leaving a step or a loop
    "break_first": ("def f(a):\n c = 0\n for x in a:\n  if x < 0:\n   break\n  c += 1\n return c", ([1, 2, -1, 3],)),
    "break_after": ("def f(a):\n c = 0\n for x in a:\n  c += x\n  if x < 0:\n   break\n return c", ([1, 2, -1, 3],)),
    "break_down": ("def f(a):\n c = 0\n for i in range(len(a) - 1, -1, -1):\n  if a[i] < 0:\n   break\n  c += a[i]\n return c", ([1, 2, -1, 3, 4],)),
    "break_inner": ("def f(a):\n c = 0\n for i in range(len(a)):\n  for j in range(i, len(a)):\n   if a[j] < 0:\n    break\n   c += 1\n return c", ([1, 2, -1, 3, 4],)),
    "return_or_break": ("def f(a):\n for x in a:\n  if x == 3:\n   return True\n  if x < 0:\n   break\n return False", ([1, -1, 3],)),
    "break_guards_index": ("def f(a):\n c = 0\n for i in range(100):\n  if i >= len(a) or a[i] == 0:\n   break\n  c += a[i]\n return c", ([5, 6],), ([5, 0, 6],)),
    "elif_continue": ("def f(a):\n c = 0\n for x in a:\n  if x < 0:\n   continue\n  elif x > 5:\n   continue\n  c += 1\n return c", ([1, -1, 7, 3],)),
    "nested_continue": ("def f(a):\n c = 0\n for x in a:\n  if x > 0:\n   if x > 5:\n    continue\n  c += 1\n return c", ([1, -1, 7, 3],)),
    "both_branches": ("def f(a):\n c = 0\n for x in a:\n  if x > 2:\n   v = 1\n  else:\n   v = 10\n  c += v\n return c", ([1, 2, 3, 4],)),
    "flag_in_inner_loop": ("def f(a):\n ok = True\n for x in a:\n  for y in a:\n   word = 1\n   ok = False\n return ok", ([1, 2],), ([],)),
    "flag_and_break": ("def f(a):\n ok = True\n c = 0\n for x in a:\n  if x > 3:\n   ok = False\n   break\n  c += 1\n return ok, c", ([1, 2, 5, 1],)),
    "all_different": ("def f(a):\n n = len(a)\n c = 0\n for i in range(n):\n  for j in range(i, n):\n   ok = True\n   for p in range(i, j):\n    if a[p] == a[p + 1]:\n     ok = False\n   if ok:\n    c += 1\n return c", ([1, 1, 2, 3, 3],)),
    # and, or
    "or_one": ("def f(a): return sum(a) / (len(a) or 1)", ([1, 2, 3],), ([],)),
    "or_else": ("def f(a, k): return max(a, default=0) or k", ([], 7), ([4], 7)),
    "and_value": ("def f(a): return len(a) and sum(a) / len(a)", ([1, 2],), ([],)),
    # positions
    "enumerate_from": ("def f(a): return sum(m * x for m, x in enumerate(a, start=1))", ([3, 1, 7],)),
    "enumerate_steps": ("def f(a): return sum(w * a[s] for w, s in enumerate(range(0, len(a), 7)))", ([1] * 15,)),
    "enumerate_reversed": ("def f(a): return sum(i * x for i, x in enumerate(reversed(a)))", ([3, 1, 7],)),
    "zip_reversed": ("def f(a, b): return sum(x * y for x, y in zip(reversed(a), b))", ([3, 1, 7], [1, 2, 3]), ([3, 1, 7], [1, 2])),
    "zip_steps": ("def f(a): return sum(i * x for i, x in zip(range(9, 0, -2), a))", ([3, 1, 7],), ([1] * 20,)),
    "palindrome": ("def f(a): return all(x == y for x, y in zip(a, reversed(a)))", ([1, 2, 1],), ([1, 2],)),
    # text
    "labels": ("def f(a): return ['late' if x > 3 else 'ok' for x in a]", ([5, 1],)),
    "first_name": ("def f(w): return sorted(w)[0], w", (["bob", "ann"],)),
    "one_word": ("def f(w, s): return sum(1 for x in w if x == s), s", (["bob", "ann", "bob"], "bob")),
    "letters": ("def f(s): return s.count('a'), 'b' in s, s[::-1], sum(1 for i in range(len(s)) if s[i] == s[0])", ("banana",)),
    # names
    "names": ("def f(t1, t2, long, double): return t1 * t2 + long - double", (2, 3, 4, 5)),
    "inner_names": ("def f(n):\n def pow(i):\n  return 1 if i == 0 else 2 * pow(i - 1)\n def free(i):\n  return 0 if i == 0 else free(i - 1) + i\n return pow(n) + free(n)", (5,)),
    "own_name": ("t = 100\ndef f(a):\n c = 0\n for x in a:\n  if x > 2:\n   t = 1\n  else:\n   t = 2\n  c += t\n return c", ([1, 5],)),
    "helper_scope": ("RATE = 10\ndef fee(x): return x * RATE\ndef f(RATE): return fee(2) + RATE", (3,)),
    "seen_by_helper": ("def f(k):\n rate = 1\n def fee(x): return x * rate\n if k > 2:\n  rate = 5\n return fee(3)", (1,), (9,)),
    "seen_by_recursion": ("def f(n):\n base = 1\n def s(i): return base if i == 0 else s(i - 1) + 1\n x = s(n)\n base = 100\n return x, s(n)", (3,)),
    "module_list": ("RATES = [0.5, 0.25]\ndef f(k): return RATES[k] + sum(RATES)", (0,), (1,)),
    # tables
    "zigzag": ("def f(a):\n n = len(a)\n up = [1] * n\n down = [1] * n\n for i in range(n):\n  for j in range(i):\n   if a[j] < a[i]:\n    up[i] = max(up[i], down[j] + 1)\n   if a[j] > a[i]:\n    down[i] = max(down[i], up[j] + 1)\n return max(up, default=0), down", ([1, 7, 4, 9, 2, 5],)),
    "trade": ("def f(p):\n n = len(p)\n cash = [0] * n\n hold = [0] * n\n if n == 0:\n  return 0\n hold[0] = -p[0]\n for i in range(1, n):\n  cash[i] = max(cash[i - 1], hold[i - 1] + p[i])\n  hold[i] = max(hold[i - 1], cash[i - 1] - p[i])\n return cash[n - 1]", ([7, 1, 5, 3, 6, 4],), ([],)),
    "best_so_far": ("def f(a):\n n = len(a)\n t = [1] * n\n best = 0\n for i in range(n):\n  for j in range(i):\n   if a[j] < a[i]:\n    t[i] = max(t[i], t[j] + 1)\n  best = max(best, t[i])\n return best", ([3, 1, 2, 5, 4],)),
    "running": ("def f(a):\n s = [0]\n for x in a:\n  s.append(s[-1] + x)\n return s", ([3, 1, 2],), ([],)),
    "floor_at_zero": ("def f(a):\n t = [0] * len(a)\n for i in range(1, len(a)):\n  t[i] = t[i - 1] + a[i]\n  t[i] = max(t[i], 0)\n return t", ([5, -9, 4, -1, 7],)),
    "short_ranges": ("def f(a, k):\n out = []\n for i in range(len(a) - k + 1):\n  out.append(max(a[i:i + k]))\n return out, [i for i in range(k - 9)]", ([1, 2, 3], 2), ([1], 2), ([], 5)),
    "filtered": ("def f(a, k):\n out = []\n for i, x in enumerate(a):\n  if x > k:\n   out.append(x * i)\n early = []\n for x in a:\n  if x < 0:\n   break\n  early.append(x)\n return out, early, [x for x in a for y in a if x < y], sorted([x for x in a if x % 2])", ([3, 1, 4, -1, 5], 2), ([], 1)),
    "argument_back": ("def f(a, b): return a, len(b), b", ([1, 2], [1.5])),
    # numbers
    "float_counts": ("def f(a, b): return sum(1 for x in a for y in b if not y <= x), sum(1 for x in a for y in b if y <= x)", ([3.0, -3.0, 6.75], [3.0, -6.0, 1.5])),
    "two_ranges": ("def f(a, b): return sum(1 for i in range(len(a)) for j in range(len(a)) if a[i] < a[j] and b[i] < b[j])", ([2**62, -2**62], [2**62, -2**62]), ([6.75, -6.0], [-6.0, 6.75])),
    "limits": ("def f(a, b): return [sum(1 for x in a if x < y) for y in b], [sum(1 for x in a if x >= y) for y in b]", ([5, 6, 7], [BIG, -BIG - 1, 6]), ([BIG, 0], [BIG, BIG, 1]), ([-BIG - 1] * 2, [BIG, 0])),
    "infinite": ("def f(a, k): return [sum(a[max(0, i - k):i + 1]) for i in range(len(a))]", ([1.0, INF, 2.0, 3.0, 4.0], 1), ([1.0, NAN, 2.0, 3.0], 1), ([1e308, 1e308, 1.0, 2.0, 3.0], 1), ([1e16, 1.0, 1e-9, 1e-9], 1)),
    "nan_first": ("def f(a):\n best = 1e9\n for x in a:\n  if x < best:\n   best = x\n return best, min(a), max(a)", ([NAN, 3.0, 2.0],), ([3.0, NAN, 2.0],)),
    "minus_infinity": ("def f(a):\n best = float('-inf')\n for x in a:\n  best = max(best, x)\n return best", ([],), ([-5.0],)),
    "outer_float": ("def f(p): return [sum(p[i] for j in range(len(p)) if p[j] < p[i]) for i in range(len(p))]", ([0.5, 2.5, 1.5],)),
    "as_written": ("def f(t): return [(t[i] - t[i - 1]) * 1000 for i in range(1, len(t))]", ([1_700_000_000_000_000_000, 1_700_000_000_000_001_000],)),
    "average": ("def f(a): return sum(a) / len(a)", ([1_700_000_000_123_456_789, 1_700_000_000_123_456_788, 1_700_000_000_123_456_788],)),
    "cube": ("def f(a): return [x ** 3 for x in a], [x ** 0.5 for x in a], [2.0 ** k for k in range(3)]", ([1.17, 9.31, 0.07],)),
    "remainder": ("def f(a, b): return a % b", (-2**63, -1)),
    "jumps": ("def f(n):\n def s(i): return 0 if i == 0 else s(i // 2) + 1\n return s(n)", (10**12,)),
    "whole_floats": ("def f(p, d):\n best = 0.0\n for x in p:\n  best = max(best, x)\n return best, max(p, default=0.0) + d", ([3.0, 4.0], 1.0)),
}

MAY_REFUSE = {
    "account": ("def f(a, x):\n t = [0] * 3\n for i in range(len(a)):\n  t[a[i]] += x[i]\n  t[a[i]] = max(t[a[i]], 0)\n return t", ([0, 0, 1], [-5, 3, 2])),
    "substring": ("def f(s): return 'rent' in s, s.count('rent')", ("rent and rent",)),
    "after_the_loop": ("def f(a):\n x = 7\n for x in a:\n  pass\n return x", ([1, 2],), ([],)),
    "second_name": ("def f(n):\n t = [0] * n\n u = t\n t[0] = 5\n for i in range(n):\n  u[i] += 1\n return t", (3,)),
    "given_list": ("def f(a):\n a[0] = 5\n return a", ([1, 2],)),
    "wraps_round": ("def f(a):\n t = [1] * len(a)\n for i in range(len(a)):\n  t[i] = t[i - 1] + a[i]\n return t", ([5],), ([5, 6, 7],)),
    "nan_search": ("def f(a): return a[0] in a, len(set(a)), sorted(a)", ([NAN, 1.0, NAN],)),
    "too_large": ("def f(a): return [x < 10**19 for x in a]", ([1, 2],)),
    "exact": ("def f(a, b): return sum(1 for x in a for y in b if x == y)", ([2**53 + 1], [2.0**53])),
}


def made(source):
    """A naiv function from text, as `naiv check` makes them."""
    space = {}
    exec(source, space)
    for s in ast.parse(source).body:
        if isinstance(s, ast.FunctionDef):
            space[s.name]._naiv_tree = s
    f = Fast.__new__(Fast)
    f.function, f.naive, f.programs, f.tree, f.signature = space["f"], False, {}, space["f"]._naiv_tree, inspect.signature(space["f"])
    return f


@pytest.mark.parametrize("name", AGREE)
def test_agrees(name):
    source, *inputs = AGREE[name]
    f = made(source)
    for args in inputs:
        try:
            want = f.function(*args)
        except (IndexError, ValueError):
            continue
        assert same(f(*args), want), args


@pytest.mark.parametrize("name", MAY_REFUSE)
def test_agrees_or_refuses(name):
    source, *inputs = MAY_REFUSE[name]
    f = made(source)
    for args in inputs:
        want = f.function(*[list(a) if isinstance(a, list) else a for a in args])
        try:
            got = f(*args)
        except (NaivError, OverflowError):
            continue
        assert same(got, want), args


@fast
def rows(units: list[list[int]], price: list[float]) -> float:
    total = 0.0
    for size, rooms in units:
        total += size * rooms
    return total + max(price, default=0.0)


def test_annotations_decide_what_an_empty_list_holds():
    assert rows([], []) == 0.0
    assert rows([[2, 3]], [1]) == 7.0
    assert rows([[2, 3], [4, 5]], [1.5, 2]) == 28.0


FACTOR = 3


@fast
def scaled(a: list[int]) -> int:
    return sum(x * FACTOR for x in a)


def test_module_constants_may_change():
    global FACTOR
    assert scaled([1, 2]) == 9
    FACTOR = 5
    assert scaled([1, 2]) == 15
    FACTOR = 3


@fast
def grid_paths(n: int, m: int) -> int:
    def paths(i, j):
        if i == 0 or j == 0:
            return 1
        return paths(i - 1, j) + paths(i, j - 1)
    return paths(n, m)


@fast
def tiers(x: int) -> int:
    fee = 0
    if x > 10:
        fee += 1
    if x > 20:
        fee += x
    if x > 30:
        fee += 2 * fee
    if x > 40:
        fee += 3
    if x > 50:
        fee += fee
    if x > 60:
        fee -= 5
    if x > 70:
        fee += x * x
    if x > 80:
        fee += 1
    if x > 90:
        fee = fee * 2 + fee
    if x > 100:
        fee += 1
    if x > 110:
        fee += fee + 1
    if x > 120:
        fee += 1
    if x > 130:
        fee += 1
    if x > 140:
        fee += 1
    return fee


@fast
def same_price(a: list[float]) -> int:
    return sum(1 for i in range(len(a)) for j in range(i) if a[i] == a[j])


@fast
def products(a: list[int], b: list[int], k: int) -> int:
    n = len(a)
    return sum(a[i] for i in range(n) for j in range(i + 1, n) for q in range(i) if a[j] * b[j] == i and a[q] + a[j] == k)


def test_nothing_hangs():
    start = time.perf_counter()
    assert grid_paths(16, 16) == math.comb(32, 16)
    for x in (5, 45, 95, 200):
        assert tiers(x) == tiers.function(x)
    r = random.Random(1)
    same_price([r.randrange(4_000_000) / 4 for _ in range(300_000)])
    for _ in range(20):
        a, b = [r.randrange(-10**6, 10**6) for _ in range(9)], [r.randrange(-10**6, 10**6) for _ in range(9)]
        assert products(a, b, 1) == products.function(a, b, 1)
    assert time.perf_counter() - start < 30


def test_loading_files(tmp_path):
    file = tmp_path / "p.py"
    file.write_bytes("# -*- coding: latin-1 -*-\n# caf\xe9\nLOW = -5\nFAR = 10**15\nRATES = [1, 2]\ndef least(a: list[int], none: int = FAR):\n    return min(a, default=none) + LOW + RATES[1]\n".encode("latin-1"))
    f, = load(file)
    assert f([4, 3]) == 0 and f([]) == 10**15 - 3
    file.write_text("X = open('x')\ndef f(a: list[int]):\n    return a[X]\n")
    with pytest.raises(NaivError, match=r"the value of X \(line 1\)"):
        load(file)[0]([1])
