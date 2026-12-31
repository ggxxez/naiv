"""naiv may not work for nothing: where Python stops early, or never gets to something, it must not take much longer than Python does.

Every program here once made naiv compute something large that nobody had asked for."""
import random
import time

import pytest
from test_reports import made

from naiv.engine import build

R = random.Random(1)
P9, P15 = 10**9 + 7, 10**15 + 37
SMALL = [R.randrange(10**6) for _ in range(20_000)]
COSTLY = [R.randrange(10**7, 10**8) for _ in range(300)]
MIXED = [i * 7919 % 1000 for i in range(40_000)]
PRIME = "def prime(x): return all(x % d != 0 for d in range(2, x))\n"
PAIRS = "def pairs(a):\n c = 0\n for x in a:\n  for y in a:\n   if x * y % 7 == 3:\n    c += 1\n return c\n"
SPREAD = "def spread(b):\n n = len(b)\n low = min(b[i] * b[j] % 1009 for i in range(n) for j in range(i))\n high = max(b[i] * b[j] % 1013 for i in range(n) for j in range(i))\n return high - low\n"

PROGRAMS = {  # name: (program, the arguments of each call)
    # a costly test that a cheap one guards
    "equal_and_prime": (PRIME + "def f(a): return sum(1 for i in range(len(a)) for j in range(i) if a[j] == a[i] and prime(a[i]))", ([P9, 5, P9 + 2, 7],), ([P15, 5, 7],), (COSTLY,)),
    "for_each_equal_and_prime": (PRIME + "def f(a): return [sum(1 for j in range(i) if a[j] == a[i] and prime(a[i])) for i in range(len(a))]", ([P15, 5, 7],), (COSTLY,)),
    "equal_and_other_prime": (PRIME + "def f(a): return [sum(1 for j in range(i) if a[j] == a[i] and prime(a[j])) for i in range(len(a))]", ([P15, 5, 7],), ([12, 12, *COSTLY],)),
    "none_to_combine": (PRIME + "def f(a, b, k):\n c = 0\n for x in a:\n  if x > k:\n   for y in b:\n    if prime(y):\n     c += 1\n return c", ([1, 2, 3], [P15, 5], 10), ([], [P15], 0)),
    "nobody_gets_so_far": ("def f(a, m): return sum(1 for x in a if x > 100 for r in range(m) if r * r <= x < (r + 1) * (r + 1))", ([7, 8, 9], 10**9), ([], 10**12)),
    # results of a function that calls itself, and that nobody asks for
    "from_here_on": ("def f(w, k):\n def t(i): return 0 if i >= len(w) else sum(1 for d in range(1, w[i] + 1) if w[i] % d == 0) + t(i + 1)\n return t(k)", ([10**12] * 200 + [12] * 200, 200)),
    "halving": ("def f(a, k):\n def t(i): return 0 if i == 0 else t(i // 2) + sum(1 for j in range(i) if a[j] < a[i]) + sum(1 for j in range(i) if a[j] * i % 7 == 3)\n"
                " return sum(t(k - i) for i in range(6))", (SMALL, 19_999)),
    "by_halves": ("def f(a):\n def top(lo, hi):\n  if hi - lo == 1:\n   return a[lo]\n  m = (lo + hi) // 2\n  return max(top(lo, m), top(m, hi))\n return top(0, len(a))",
                  (MIXED,)),
    "sums_by_halves": ("def f(a):\n def g(lo, hi):\n  if hi - lo < 2:\n   return 0\n  m = (lo + hi) // 2\n  return g(lo, m) + g(m, hi) + sum(a[lo:m]) * sum(a[m:hi])\n return g(0, len(a))", (MIXED,)),
    # a loop that ends long before its range does
    "first_step": ("def f(a, k):\n def bits(i): return 0 if i <= 0 else bits(i // 2) + 1\n for t in range(10**12):\n  if bits(a[t % len(a)]) > k:\n   return t\n return -1",
                     ([3, 1, 4, 1, 5, 9, 2, 6], 3)),
    "first_far_step": ("def f(x, k):\n for t in range(10**12):\n  if min((t - y) ** 2 for y in x) > k:\n   return t\n return -1", ([3, 1, 4, 1, 5, 9, 2, 6], 1000)),
    "returns_from_a_table": ("def f(a, k):\n t = [0] * len(a)\n for i in range(len(a)):\n  t[i] = sum(1 for x in a if x * a[i] % 7 == 3)\n  if t[i] > k:\n   return i\n return -1", (MIXED, 5)),
    "returns_from_a_count": ("def f(a, k):\n t = [0] * len(a)\n for i in range(len(a)):\n  for x in a:\n   if x * a[i] % 7 == 3:\n    t[i] += 1\n  if t[i] > k:\n   return i\n return -1", (MIXED, 5)),
    # short questions about long lists
    "short_queries": ("def f(a, b): return [sum(y - x for i, x in enumerate(a[:q]) for y in a[:i] if y > x) for q in b]", (SMALL, [R.randrange(2, 6) for _ in SMALL])),
    "few_letters": ("def f(s, k): return max((len(set(s[i:i + k])) for i in range(len(s) - k + 1)), default=0)", ("ab" * 10_000, 1000)),
    "one_letter": ("def f(s):\n n = len(s)\n return max((j - i for i in range(n) for j in range(i + 1, n + 1) if len(set(s[i:j])) == 1), default=0)", ("ab" * 300,)),
    "found_at_once": ("def f(a, k): return sum(1 for i in range(k, len(a)) if any(a[j] % 2 == a[i] % 2 for j in range(i - k, i)))", (SMALL, 5000)),
    # names that belong to a branch that is never taken, or that a loop needs only once
    "helper_under_a_test": (PAIRS + "def f(a, k):\n t = 0\n for x in a:\n  if x > k:\n   t += pairs(a)\n return t", (MIXED, 1000)),
    "helper_in_a_list": (PAIRS + "def f(a, k): return [pairs(a) if x > k else 0 for x in a]", (MIXED, 1000)),
    "helper_with_names": (SPREAD + "def f(a, b): return [x * spread(b) if x > 100 else x for x in a]", ([1, 2, 3], SMALL), ([], SMALL)),
    "name_before_a_loop": ("def f(a):\n c = 0\n for x in a:\n  d = 0\n  for k in range(1, 366):\n   if x % k == 0:\n    d += 1\n  for y in a:\n   if y % x > d:\n    c += 1\n return c",
                     (list(range(1, 1000)),)),
    "name_in_a_recursion": ("def f(a):\n def g(n):\n  if n < 2:\n   return 0\n  top = max(a[:n])\n  return g(n // 2) + sum(1 for x in a[:n] if 2 * x > top)\n return g(len(a))",
                     (list(range(100_000)),)),
    "name_with_an_infinity": ("def f(x):\n c = 0\n for v in x:\n  rank = sum(1 for y in x if y < v)\n  for z in x:\n   if z > rank:\n    c += 1\n return c",
                     ([float("inf")] + [i * 7919 % 1000 / 4 for i in range(1000)],)),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_effort(name):
    source, *calls = PROGRAMS[name]
    f = made(source)
    for args in calls:
        start = time.perf_counter()
        want = f.function(*args)
        python = time.perf_counter() - start
        program = f.program(*args)
        if program.library is None:  # compiling does not count
            library, program.lock = build(program.source)
            program.library = library
        start = time.perf_counter()
        assert f(*args) == want
        assert time.perf_counter() - start < 4 * python + 0.2, f"Python takes {python:.4f} s"


def test_an_error_at_once():
    """Python stops at the first step here. The loops that run where the faster way fails must test things in the same order, or they go on for hours."""
    f = made("def f(a, b, m):\n n = len(a)\n return sum(a[p] for p in range(m, n) for q in range(p + 1, n) if a[q] < a[p] < b[q] for r in range(max(0, p - m), p))")
    with pytest.raises(IndexError):
        f([1, 2, 3], [2, 3, 4], -10**6)
