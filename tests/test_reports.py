"""Programs for which an earlier version gave a wrong answer, stopped, or hung. Each must agree with Python now; the last few may be refused."""
import ast
import functools
import inspect
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor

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
    # the second review: several loops
    "never_negative": ("def f(a): return sum(1 for i in range(len(a)) for j in range(i, len(a)) if all(sum(a[i:k]) >= 0 for k in range(i, j)))", ([1, -1, 2],), ([],), ([3, -4, 2, 5, -9, 1],)),
    "nested_window": ("def f(a): return [sum(max(sum(a[u:m]) for u in range(m + 1)) for m in range(i)) for i in range(len(a))]", ([1, 2, 3],), ([4, -2, 3, -7],)),
    "end_is_a_search": ("def f(a):\n n = len(a)\n return sum(1 for i in range(n) for j in range(n) for k in range(min((q for q in range(i) if sum(a[:q]) > 9), default=i)) if k != j)", ([4, 4, 4],), ([9, 1, -3, 7],)),
    "own_bounds": ("def f(x, k): return [sum(max(0, max(0, x[j]) if k[j] < 0 else min(9, x[j])) for j in range(i)) for i in range(len(x))]", ([-3, 1, 12], [0, 0, -1])),
    "own_index": ("def f(g, d): return [g[i][max(0, i - 1) if d[i] < 0 else min(2, i - 1)] for i in range(len(g))]", ([[1, 2, 3], [4, 5, 6]], [0, 0])),
    "count_and_sum": ("def f(a, b):\n n = len(a)\n count = sum(1 for i in range(n) for j in range(n) if a[j] < a[i] and b[j] < b[i])\n where = sum(j for i in range(n) for j in range(n) if a[j] < a[i] and b[j] < b[i])\n return count, where", ([2, 1, 3], [2, 1, 3]), ([i * 7 % 18 for i in range(50)], [i * 7 % 18 for i in range(50)])),
    "three_offers": ("def f(x, y, fee):\n n = len(x)\n return [min(fee[k] + min(((x[i] - x[j]) ** 2 for j in range(i)), default=0) + min(((y[i] - y[j]) ** 2 for j in range(i)), default=0) for k in range(2)) for i in range(n)]", ([i * 7919 % 9973 for i in range(1500)], [i * 7919 % 9973 // 5 * 5 for i in range(1500)], [5, 3])),
    "left_out": ("def f(a, b, k):\n ok = True\n for i in range(len(a)):\n  for j in range(i + 1):\n   if a[j + 1] <= a[i] and a[j] * b[j] == a[i]:\n    ok = False\n    break\n return ok", ([1, 2, 1], [1, 2, 3], 1), ([1, 0], [1, 2], 1)),
    # tables
    "sorted_truths": ("def f(a):\n t = [x > 3 for x in a]\n t.sort()\n return sorted([x > 2 for x in a]), t", ([6, 0, 9, 1],)),
    "two_lengths": ("def f(n):\n t = [0] * n\n u = [0] * (n + 1)\n for i in range(1, n):\n  t[i] = u[i - 1] + 2\n  u[i] = t[i - 1] + 1\n return t, u, len(u)", (3,), (0,)),
    "halves": ("def f(n):\n out = []\n for i in range(n):\n  out.append(1.0 if i == 0 else out[i - 1] / 2)\n return out", (4,), (0,)),
    "same_name_in_helper": ("def middle(k):\n t = [0] * 3\n for i in range(3):\n  t[i] += k\n return t[1]\ndef f(n):\n t = [1.0] * n\n for i in range(1, n):\n  y = middle(2)\n  t[i] = t[i - 1] / y\n return t", (4,)),
    # names and functions
    "changed_loop_variable": ("def f(a):\n c = 0\n for x in a:\n  for j in range(3):\n   x += j\n  c += 1\n return c", ([5],)),
    "range_with_a_name": ("def f(n):\n k = 1\n def g():\n  return k\n r = range(g())\n k = 5\n return len(r), sum(r)", (0,)),
    "range_in_recursion": ("def f(n):\n def h(m):\n  r = range(m)\n  def g(k):\n   return 0 if k == 0 else g(k - 1) + len(r)\n  return g(3)\n return h(1), h(5)", (0,)),
    "zip_reversed_steps": ("def f(n): return [i for x, i in zip(range(n), reversed(range(0, 10, 4)))], [i for x, i in zip(range(n), reversed(range(9, 0, -5)))]", (3,), (0,)),
    "two_rates": ("def table(RATES):\n def rate(i): return RATES[i]\n return rate\nold, new = table([1, 2, 3]), table([7, 8, 9])\nRATES = [5, 6]\ndef f(i): return RATES[i]", (1,)),
    "two_recursions": ("def f(n):\n def h(k): return 0 if k <= 0 else h(k - 1) + 1\n def g(k): return 0.5 if k <= 0 else g(k - 1) + h(k)\n return g(n)", (3,)),
    "recursion_for_each": ("def f(n):\n def h(m):\n  def g(k): return m if k <= 0 else g(k - 1) + m\n  return g(3)\n return sum(h(i) for i in range(n))", (3,)),
    "truth_from_recursion": ("def f(n):\n def even(k): return True if k == 0 else not even(k - 1)\n return even(n), [even(i) for i in range(4)]", (8,), (3,)),
    "largest_truth": ("def f(a, p): return max(x > 3 for x in a), min(p), p[0], p, max(a[0] > 1, p[0])", ([5, 1], [True, False]), ([1], [False])),
    "text_from_recursion": ("def f(n):\n def g(k): return 'a' if k == 0 else 'b' if k == 1 else g(k - 2)\n return g(n)", (8,), (7,)),
    # lists and flags under an if, and leaving early
    "sort_if": ("def f(a, k):\n b = list(a)\n if k:\n  b.sort()\n return b", ([3, 1, 2], 1), ([3, 1, 2], 0)),
    "set_if": ("def f(k):\n t = [0] * 3\n if k > 2:\n  t[0] = 1\n else:\n  for i in range(3):\n   t[i] += i\n t[1] = 7\n return t[0], t", (3,), (1,)),
    "flag_twice": ("def f(a, b):\n bad = False\n for x in a:\n  if x < 0:\n   bad = True\n for y in b:\n  if y < 0:\n   bad = True\n return bad", ([1], [2]), ([1], [-2]), ([-1], [2])),
    "nothing_first": ("def f(a):\n if not a:\n  return []\n m = max(a)\n return [m - x for x in a]", ([],), ([4, 1],)),
    "first_pair": ("def f(a, t):\n for i in range(len(a)):\n  for j in range(i + 1, len(a)):\n   if a[i] + a[j] == t:\n    return i, j\n return -1, -1", ([5, 2, 7, 1, 4], 9), ([1], 2)),
    "first_repeat": ("def f(a):\n for i in range(len(a) - 1, -1, -1):\n  if a[i] in a[:i]:\n   return a[i]\n  if a[i] < 0:\n   return i\n return 0", ([3, 5, 3, 1],), ([3, -5, 2],), ([1],)),
    "members": ("def f(a, s): return sum(x in (1, 2, 7) for x in a), sum(1 for c in s if c in 'aeiou'), max([a[0], 3]), bool(a and a[0] > 1)", ([1, 5, 7], "banana")),
    # numbers
    "float_total": ("def f(a): return sum(a), sum(a[1:3]), sum(x for x in a) >= 0", ([1e9, 0.1, 0.1, -1e9],), ([0.1] * 10 + [-1.0],)),
    "float_steps": ("def f(a):\n t = 0.1\n for x in a:\n  t += x\n return t", ([1e9, 0.1, 0.1, -1e9],)),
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
    "helper_changes_list": ("def smallest(t):\n t.sort()\n return t[0]\ndef f(a):\n b = list(a)\n x = smallest(b)\n return b[0], x", ([3, 1, 2],)),
    "inner_changes_list": ("def f(a):\n b = list(a)\n def put(v):\n  b[0] = v\n  return v\n x = put(5)\n return b[0], x", ([3, 1, 2],)),
    "inner_appends": ("def f(a):\n out = []\n def add(m):\n  for x in a:\n   out.append(x * m)\n  return len(out)\n p = add(1)\n return p, out", ([4, 5],)),
    "read_while_adding": ("def f(n):\n t = [0] * n\n c = 0\n for i in range(n):\n  for j in range(3):\n   t[i] += 1\n   c += t[i]\n return c", (1,), (4,)),
    "read_other_while_adding": ("def f(n):\n u = [0] * n\n w = [0] * n\n for i in range(n):\n  for j in range(i):\n   u[i] += w[j] + 1\n   w[i] += u[i]\n return w", (3,)),
    "list_changes_under_loop": ("def f(a):\n t = list(a)\n s = 0\n for x in t:\n  t[-1] += 1\n  s += x\n return s", ([0, 0],)),
    "from_below_zero": ("def f(n):\n t = [0] * n\n for i in range(-n, 0):\n  t[i] = i\n return t", (3,)),
    "twice_the_last": ("def f(n):\n t = [0] * n\n c = 0\n for i in range(-1, n):\n  t[i] += 1\n  c += t[i]\n return c", (1,)),
    "maybe_below_zero": ("def f(k, n):\n t = [1] * n\n m = k - 2\n for i in range(m, n):\n  t[i] = t[i - 1] + 1\n return t", (3, 4), (0, 4)),
    "third": ("def third(v):\n t = [0] * 3\n for i in range(1, 3):\n  t[i] = t[i - 1] + v\n return t[2]\ndef f(a):\n t = [7] * len(a)\n for i in range(1, len(a)):\n  t[i] = third(t[0]) + a[i]\n return t", ([0, 2],)),
    "overwritten": ("def ones(n):\n d = 0\n for y in range(n):\n  d += 1\n return d\ndef f(a):\n w = 5\n c = 0\n for x in a:\n  for y in a:\n   w = y\n  c += ones(3)\n return w", ([1],)),
    "loop_variable_grows": ("def f(a):\n x = 0\n for x in a:\n  for j in range(3):\n   x += j\n return x", ([5],)),
    "uneven_rows": ("def f(n): return [[i + j for j in range(i, n)] for i in range(n)]", (3,)),
    "own_max": ("def max(a, b): return a if abs(a) > abs(b) else b\ndef f(a):\n best = 0\n for x in a:\n  best = max(best, x)\n return best", ([-5, 3],)),
    "own_sorted": ("def sorted(a): return a[0]\ndef f(a):\n b = sorted(a)\n return b", ([4, 2],)),
    "imported_max": ("from operator import sub as max\ndef f(a): return max(a[0], a[1])", ([5, 3],)),
    "table_in_a_list": ("def f(n):\n t = [2] * n\n for i in range(1, n):\n  t[i] = sorted([t[0], 5])[0]\n return t", (2,)),
    "unknown_function_in_index": ("def f(a, k):\n def g(i): return 0 if i <= 0 else g(i - 1) + round(i / 2)\n x = a[g(k) % 2]\n return x", ([4, 5], 1)),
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


@pytest.fixture(params=["patient", "eager"])
def way(request, monkeypatch):
    """Run a test twice: as it is, and with every faster way started at once."""
    if request.param == "eager":
        monkeypatch.setenv("NAIV_OPT", "-O0 -DEAGER")


@pytest.mark.parametrize("name", AGREE)
def test_agrees(name, way):
    source, *inputs = AGREE[name]
    f = made(source)
    for args in inputs:
        try:
            want = f.function(*args)
        except (IndexError, ValueError):
            continue
        assert same(f(*args), want), args


@pytest.mark.parametrize("name", MAY_REFUSE)
def test_agrees_or_refuses(name, way):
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


def plain_fact(n):
    return 1 if n == 0 else n * plain_fact(n - 1)


@fast
def fact(n: int) -> int:
    return 1 if n == 0 else n * fact(n - 1)


@fast
def sum_of_facts(n: int) -> int:
    return sum(plain_fact(i) + fact(i) for i in range(n))


def even_steps(n):
    return True if n == 0 else odd_steps(n - 1)


def odd_steps(n):
    return False if n == 0 else even_steps(n - 1)


@fast
def even(n: int) -> bool:
    return even_steps(n)


@functools.lru_cache
@fast
def twice(n: int) -> int:
    return 2 * n


@fast
def twice_and_one(n: int) -> int:
    return twice(n) + 1


def test_functions_of_a_module_that_call_themselves():
    assert fact(10) == plain_fact(10)
    assert sum_of_facts(6) == 2 * sum(plain_fact(i) for i in range(6))
    assert twice_and_one(3) == 7
    with pytest.raises(NaivError, match="call each other") as e:
        even(4)
    assert e.value.line == odd_steps.__code__.co_firstlineno + 1


def test_what_fast_takes():
    with pytest.raises(NaivError, match="def"):
        fast(lambda a: sum(a))

    @functools.wraps(plain_fact)
    def louder(n):
        return plain_fact(n) + 1
    with pytest.raises(NaivError):
        fast(louder)


@fast
def ways(n: int, k: int) -> int:
    def c(n, k):
        return 1 if k == 0 or k == n else c(n - 1, k - 1) + c(n - 1, k)
    return c(n, k)


@fast
def divisor(a: int, b: int) -> int:
    def g(x, y):
        return x if y == 0 else g(y, x % y)
    return g(a, b)


@fast
def pairs(n: int) -> int:
    def g(i):
        return 0 if i == 0 else g(i - 2) + 1
    return g(n)


@fast
def endless(a: list[int]) -> list[int]:
    def g(i):
        return 0 if i == 1 else g(i - 2) + 1
    return [g(2 * x) for x in a]


@fast
def guarded(a: list[int], k: int) -> int:
    if k > 1000:
        return -1
    t = [0] * k
    x = sum(1 for i in range(k) for j in range(k) for q in range(k) if (i * j + q) % 7 == j % 3)
    return len(t) + x


@fast
def roots(area: list[int], top: int) -> list[int]:
    out = []
    for x in area:
        side = 0
        for r in range(1, top):
            if r * r > x:
                break
            side += 1
        out.append(side)
    return out


def test_only_what_python_computes():
    """None of these may take longer because naiv computes more than it is asked for."""
    for f, args in ((ways, (2, 1)), (divisor, (2, 1)), (pairs, (2,)), (guarded, ([1], 5)), (roots, ([5], 5))):
        f.program(*args)
        f(*args)
    start = time.perf_counter()
    assert ways(12, 6) == 924 and ways(40, 20) == math.comb(40, 20)
    assert divisor(7680, 4320) == 480
    assert pairs(600) == 300
    assert guarded([1], 10**12) == -1
    assert roots([49, 1024], 30_000_000) == [7, 32]
    assert time.perf_counter() - start < 1
    with pytest.raises(RecursionError):
        endless(list(range(1, 200)))
    assert time.perf_counter() - start < 10


@fast
def early_out(a: list[int], b: list[int]) -> int:
    n = len(a)
    return sum(1 for i in range(n) if any(sum(1 for q in range(k) if a[q] < a[k]) * b[i] % 7 == 0 for k in range(n)))


@fast
def cold(t: list[float]) -> int:
    n = len(t)
    return sum(1 for i in range(n) for j in range(n) if t[j] < 2.5 and t[j] < t[i])


@fast
def below_next(a: list[int]) -> int:
    n = len(a)
    return sum(1 for i in range(n) if i + 1 < n for j in range(i + 2) if a[j] < a[i])


@fast
def lower(x: list[float], w: list[float]) -> list[float]:
    return [sum(w[j] for j in range(len(x)) if x[j] < x[i]) for i in range(len(x))]


def test_the_fast_way_holds():
    """Data that made an earlier version go back to the loops, or keep memory that it did not need."""
    n = 20_000
    assert early_out(list(range(n)), list(range(n))) == n
    for f, args in ((cold, ([(-20.0, 20.0)[i % 2] for i in range(n)],)), (below_next, ([i * 7919 % 10007 for i in range(n)],)), (lower, ([float(i * 7919 % 10007) for i in range(n)], [0.5] * (n - 1) + [1e-17]))):
        f(*args)
        assert f.program(*args).fallbacks == 0


@fast
def smaller_before(a: list[int], k: int) -> list[int]:
    return [sum(1 for j in range(i) if a[j] < a[i]) for i in range(len(a))]


def test_threads():
    """A program may be called, and compiled, by several threads at once. k > 0 and k < 0 are two programs with the same C."""
    r = random.Random(1)
    inputs = [([r.randrange(1000) for _ in range(200)], k) for k in (1, -1) for _ in range(150)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda args: smaller_before(*args), inputs))
    assert got == [smaller_before.function(*args) for args in inputs]


def test_many_cases():
    """Many rules, or many alternatives, must not take exponential time to compile."""
    start = time.perf_counter()
    rules = "".join(f" if w > {i}:\n  if k > {i}:\n   return {i}\n" for i in range(40, 0, -1))
    f = made(f"def f(w, k):\n{rules} return 0")
    assert [f(w, k) for w, k in ((50, 3), (7, 60), (0, 9))] == [2, 6, 0]
    near = " or ".join(f"(a[j] == a[i] + {q} and b[j] == b[i] + {q})" for q in range(40))
    g = made(f"def f(a, b): return [sum(1 for j in range(len(a)) if {near}) for i in range(len(a))]")
    assert g([1, 2, 3], [1, 2, 9]) == g.function([1, 2, 3], [1, 2, 9])
    assert time.perf_counter() - start < 20


def test_numpy():
    np = pytest.importorskip("numpy")
    assert smaller_before(np.array([3, 1, 2]), np.int64(1)) == [0, 0, 1]
    with pytest.raises(NaivError, match="k is a dict"):
        smaller_before([1], {})


def test_loading_files(tmp_path):
    file = tmp_path / "p.py"
    file.write_bytes("# -*- coding: latin-1 -*-\n# caf\xe9\nLOW = -5\nFAR = 10**15\nRATES = [1, 2]\ndef least(a: list[int], none: int = FAR):\n    return min(a, default=none) + LOW + RATES[1]\n".encode("latin-1"))
    f, = load(file)
    assert f([4, 3]) == 0 and f([]) == 10**15 - 3
    file.write_text("X = open('x')\ndef f(a: list[int]):\n    return a[X]\n")
    with pytest.raises(NaivError, match=r"the value of X \(line 1\)"):
        load(file)[0]([1])
    file.write_text("RATES = [3, 5]\nBASE = RATES[0] + max(RATES)\nRATES.append(4)\ndef f(a: list[int]):\n    return a[0] * BASE\ndef g(a: list[int]):\n    return a[0] in RATES\n")
    f, g = load(file)
    assert f([2]) == 16
    with pytest.raises(NaivError, match=r"the value of RATES \(line 3\)"):
        g([4])
