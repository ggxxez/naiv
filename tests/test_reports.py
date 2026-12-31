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

from naiv import NaivError, engine, fast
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
    # the third review: leaving loops
    "letters_of_part": ("def f(s): return list(s[1:]), s[1:], list(s[::-1])", ("abc",), ("",)),
    "two_exits": ("def f(a):\n for x in a:\n  if 6 // x > 5:\n   return True\n  if x == 3:\n   return True\n return False", ([3, 0],), ([1],), ([2],)),
    "two_flags": ("def f(a, k):\n stopped = False\n for i in range(9):\n  if i == len(a):\n   stopped = True\n   break\n  if a[i] == k:\n   stopped = True\n   break\n return stopped", ([1, 2], 5), ([5], 5)),
    "never_ends": ("def f(n, k):\n for i in range(10**12):\n  if i >= n:\n   return True\n  if i * k > n:\n   return True\n return False", (9, 0),),
    "return_before_break": ("def f(a):\n for x in a:\n  for y in a:\n   if x == y:\n    return 1\n  if 6 // x:\n   break\n return 0", ([0],)),
    "guarded_inner_range": ("def f(a, k):\n for x in a:\n  if x != 0:\n   for j in range(12 // x):\n    if j == k:\n     return x, j\n return -1, 0", ([0, 3], 9), ([0, 3], 2)),
    "guarded_inner_break": ("def f(a, k):\n for x in a:\n  if x < 0:\n   break\n  if x != 0:\n   for j in range(12 // x):\n    if j == k:\n     return True\n return False", ([0, 3], 9), ([0, 3, -1], 2)),
    "guarded_entry": ("def f(a):\n t = [0] * len(a)\n for i in range(len(a)):\n  t[i] = 1\n  if a[i] != 0:\n   for j in range(12 // a[i]):\n    t[i] += j\n return t", ([0, 3],)),
    "guard_moves_along": ("def f(a): return [sum(1 for y in a if y != x for q in range(12 // (y - x))) for x in a[1:]], [sum(1 for j in range(len(a)) if a[j] != i for q in range(6 // (a[j] - i))) for i in range(1, 3)]", ([1, 1],), ([1, 4, 2],)),
    "guard_reads_table": ("def f(a):\n t = [0] * len(a)\n c = 0\n for i in range(1, len(a)):\n  t[i] = a[i]\n  if t[i] != 0:\n   for j in range(12 // t[i]):\n    c += 1\n return c", ([1, 0],), ([1, 0, 5],)),
    "return_an_entry": ("def f(a, k):\n t = [0] * len(a)\n for i in range(len(a)):\n  t[i] = a[i]\n  if t[i] > k:\n   return i, t[i]\n return -1, 0", ([1, 5], 3), ([1], 3)),
    "returns_at_two_depths": ("def f(a, k):\n for i in range(len(a)):\n  if a[i] < 0:\n   return i, -1\n  for j in range(i):\n   if a[i] + a[j] == k:\n    return i, j\n  if a[i] == k:\n   return -1, i\n return -1, -1", ([1, 5, 2], 7), ([1, 7, 6], 7), ([1, -7, 6], 7), ([], 0)),
    # functions that call themselves
    "keeps_own_result": ("def f(a, n):\n def g(i):\n  if i == 0:\n   return a[0]\n  first = g(0)\n  return first + i\n return g(n)", ([5], 3), ([7], 3), ([9], 3), ([4], 0)),
    "asks_itself": ("def f(n):\n def g(i): return 0 if i < 0 else g(i - 1) + 1\n return g(g(n)), sum(g(i) for i in range(g(n)))", (0,), (10,), (30,), (50,), (90,)),
    "asked_with_a_later_list": ("def f(a):\n def g(i): return 0 if i <= 0 else g(i - 1) + 1\n x = g(1)\n b = [y for y in a]\n c = [g(b[0] + i) for i in range(3)]\n return x + g(b[0])", ([7] * 5,), ([9] * 50,), ([7] * 5,)),
    "one_in_the_other": ("def f(a):\n def run(m):\n  def g(i):\n   def best(j): return 0 if j < 0 else max(best(j - 1), g(j))\n   return m + best(i - 1)\n  return g(3)\n return [run(x) for x in a]", ([3, 5],)),
    "float_default": ("def f(x):\n def best(i): return x[i] + max((best(j) for j in range(i)), default=0.0)\n return best(len(x) - 1)", ([1.5, 2.5],)),
    # many rules, and lists that are chosen
    "swaps": ("def f(l, r):\n" + " l, r = r, (l + r * r + r) % 97\n" * 30 + " return l", (2, 5)),
    "rules": ("def price(x):\n fee = 0\n" + "".join(f" if x > {i}:\n  fee += {i}\n" for i in range(30)) + " return fee\ndef f(a): return sum(price(x) for x in a), price(a[0])", ([5, 45, 20],)),
    "chosen_list": ("def total(b): return sum(b)\ndef f(a, k):\n b = [x + k for x in a] if k > 0 else []\n return total([x + 1 for x in a]), b, total(b) if a else 0", ([1, 2], 1), ([1, 2], 0), ([], 3)),
    "part_of_a_name": ("def f(name, k):\n if len(name) <= k:\n  return name\n return name[:k]", ("Smith", 3), ("Al", 3)),
    "rows_in_part": ("def f(g): return g[1:], g[::-1], [sum(r) for r in g[1:]]", ([[1, 2], [3, 4]],), ([[1, 2]],)),
    "empty_rows": ("def f(p, k): return p, [[x for j in range(k)] for x in range(20)]", ([[]] * 20, 0)),
    "tuples": ("def f(a): return a, a[1:], list(a), sorted(a)", ((2, 1, 3),), ([2, 1, 3],)),
    "rows_of_tuples": ("def f(p): return p, p[0], [x for x, y in p]", ([(1, 2), (3, 4)],), (((1, 2), (3, 4)),)),
    # structures
    "sums_with_a_choice": ("def f(a, k): return [max(sum(a[q] for q in range(max(0, u - len(a) // k) if k else 0, u)) for u in range(i + 1)) for i in range(len(a))]", ([3, 1, 4], 0), ([3, 1, 4, 1, 5], 2)),
    "amounts_that_cancel": ("def f(t, x, k): return [sum(x[j] for j in range(len(t)) if abs(t[j] - t[i]) <= k) for i in range(len(t))], [sum(x[j] for j in range(len(t)) if t[j] != t[i]) for i in range(len(t))]", ([1, 2, 3], [1e9, 0.1, -1e9], 1), ([1, 1, 2], [1e16, 1.0, -1e16], 1)),
    "own_float_results": ("def f(a, n):\n def t(i): return a[i] if i < 3 else sum(t(j) for j in range(i))\n return t(n)", ([1e16, 1.0, -1e16], 16), ([1e16, 1.0, -1e16], 20)),
    "grows_to_infinity": ("def f(w, d): return sum(d for i in range(len(w)) for j in range(0, len(w), 2) if w[i] == w[j]), [sum(d for j in range(i)) for i in range(len(w))]", (["bee", "b", "ant"], 1e308), (["b"], 1e308)),
    "nan_on_the_way": ("def f(a, w): return [min((w[j] * (float('inf') if a[j] > 9 else 1.0) for j in range(len(a)) if a[j] > y), default=0.0) for y in a]", ([1.0, 10.0, 2.0], [5.0, 0.0, 3.0])),
    "many_exceptions": ("def f(a): return sum(1 for x in a for y in a if x + y not in (" + ", ".join(map(str, range(25))) + "))", ([1, 30],)),
    "powers": ("def f(x): return x ** 2, x ** 0.5, x ** -1", (29.644859928700818,), (46.983701261441425,), (6.531690533727197,)),
    "whole_floats": ("def f(p, d):\n best = 0.0\n for x in p:\n  best = max(best, x)\n return best, max(p, default=0.0) + d", ([3.0, 4.0], 1.0)),
    # what is only half made when something else needs it
    "asked_before_its_size": ("import functools\ndef f(a, b):\n @functools.cache\n def ways(i): return 1 if i <= 0 else (i + sum(ways(j) for j in range(i))) % 1000\n top = max(b)\n return ways(1), ways(top), [ways(x) for x in a]", ([200], [4])),
    "asked_before_its_end": ("import functools\ndef f(a, b, c):\n @functools.cache\n def rise(i): return 1 + max((rise(j) for j in range(i) if a[j] < a[i]), default=0)\n last = max(c)\n return rise(0), rise(last), [rise(i) for i in b]",
                             ([i * 7919 % 1000 for i in range(300)], [290, 200, 250], [3, 5])),
    "fed_with_its_results": ("import functools\ndef f(a, k):\n @functools.cache\n def step(i): return 1 if i <= 0 else (i + sum(step(j) for j in range(i))) % 100\n once = [step(x) for x in a if x > k]\n twice = [step(x) for x in once]\n"
                             " return twice, [step(x) for x in twice]", ([5, 9, 150], 3), ([5, 150], 0), ([5], 9)),
    "fed_with_all_its_results": ("import functools\ndef f(a):\n @functools.cache\n def step(i): return 1 if i <= 0 else (i + sum(step(j) for j in range(i))) % 200\n once = [step(x) for x in a]\n twice = [step(x) for x in once]\n"
                                 " return twice, [step(x) for x in twice]", ([7, 90, 20] * 70,), ([99, 3] * 50,), ([],)),
    "length_so_far": ("import functools\ndef f(a, b):\n @functools.cache\n def g(i):\n  if i < 0:\n   return 0\n  return (g(i - 1) + max((b[j] for j in range(i)), default=0)) % 10\n once = [g(q) for q in a if q > 2]\n"
                      " return once, g(len(once)), [max((b[j] for j in range(i)), default=0) for i in range(len(once) + 1)]", ([80, 5, 90], [i * 7 % 11 for i in range(100)])),
    "half_an_item": ("def f(a, c): return [sum(a[i] + 10 // c[j] for j in range(i + 1, len(a)) if a[j] < a[i]) for i in range(len(a))]", ([1, 2, 3, 4, 5, 6], [1, 0, 1, 1, 1, 1])),
    "half_an_item_outside": ("def f(a, p): return [sum(a[i] - a[p[j]] for j in range(i + 1, len(a)) if a[j] < a[i]) for i in range(len(a))]", ([1, 2, 3, 4, 5, 6], [1, 9, 1, 1, 1, 1])),
    "made_on_the_way": ("import functools\ndef f(a, p):\n n = len(a)\n @functools.cache\n def whole(i):\n  @functools.cache\n  def best(j): return 0 if j < 0 else (best(j - 1) + whole(p[j])) % 10\n  @functools.cache\n"
                        "  def area(j): return 0 if j <= 0 else (area(j - 1) + max(sum(best(q) for q in range(u)) - a[u] for u in range(j))) % 1000\n"
                        "  return (a[i] + max((sum(best(q) for q in range(u)) - a[u] for u in range(i)), default=0) + area(i)) % 1000\n return whole(n - 1)", *(([i * 7 % 11 for i in range(n)], list(range(n))) for n in (9, 15, 21))),
    "tested_before_a_range": ("def f(a, x, k):\n n = len(a)\n low = x[-1]\n c = 0\n for i in range(n):\n  if a[i] > 3:\n   break\n  low -= 1.5\n  c = c + a[i + k]\n"
                              " return sum(low for q in range(n) if c == a[0 - n] for day in range(1, n) if c >= n)", ([3, 1, 1], [1.5], 0), ([3], [1.5], 0), ([4], [1.5], 3)),
    "tested_before_its_loop": ("def f(a, x, k):\n m = 0\n low = 0.0\n for z in a:\n  m += z % 2\n  low += x[-1]\n c = 0\n for y in x[-1:]:\n  for z in a[-2:]:\n   if m == 0:\n    c += max((k for v in x if low == 4.0 or 2.0 > k), default=0)\n return c, low",
                               ([2, 4], [-0.5, 2.0], 3), ([2, 3], [-0.5, 2.0], 3), ([], [1.0], 1)),
    # a flag that is set in two places
    "flag_in_two_places": ("def f(a):\n found = False\n for i in range(1000):\n  if i == len(a):\n   found = True\n   break\n  if a[i] == 5:\n   found = True\n return found", ([1, 2],), ([],), ([5],)),
    "flag_in_two_places_ahead": ("def f(a):\n found = False\n for i in range(len(a)):\n  if a[i] == 0:\n   found = True\n   break\n  if a[i + 1] == 5:\n   found = True\n return found", ([0, 1],), ([1, 0],), ([4, 5, 0],)),
    # a nan that the program makes itself
    "smallest_step": ("def f(x):\n best = 5.0\n for i in range(1, len(x)):\n  best = min(best, x[i] - x[i - 1])\n return best", ([INF, INF, 3.0, 4.0],), ([INF, INF],)),
    "largest_step": ("def f(x):\n best = 0.0\n for i in range(1, len(x)):\n  d = x[i] - x[i - 1]\n  if d > best:\n   best = d\n return best", ([INF, INF, 3.0, 4.0],), ([1.0, 3.0],)),
    "largest_step_so_far": ("def f(x):\n t = [0.0] * len(x)\n for i in range(len(x)):\n  for j in range(i):\n   t[i] = max(t[i], x[i] - x[j])\n return t", ([INF, INF, 3.0, INF],)),
    "too_large_a_product": ("def f(x):\n best = 0.0\n for v in x:\n  best = max(best, v * 1e300 * 1e300 - v * 1e300 * 1e300)\n  best = max(best, v)\n return best", ([1.0, 2.0],)),
    "missing_values": ("import math\nMISSING = math.nan\ndef f(x):\n y = [MISSING if v < 0 else v for v in x]\n best = 100.0\n for v in y:\n  if v < best:\n   best = v\n return best", ([-1.0, 7.0, 3.0],), ([-1.0],)),
    # different letters in a slice
    "letters_in_slices": ("def f(s): return [[len(set(s[i:j])) for j in range(len(s) + 1)] for i in range(len(s) + 1)]", ("abcab",), ("aab",)),
    "numbers_in_slices": ("def f(a, k): return [len(set(a[i - k:i + 1])) for i in range(len(a))]", ([1, 2, 1, 3, 3], 2), ([1, 2, 1, 3, 3], -1), ([1, 2, 1], 5)),
    "floats_in_slices": ("def f(x, k): return [len(set(x[i:i + k])) for i in range(len(x))]", ([1.0, 2.5, 1.0, 0.0, -0.0], 3)),
    # the fifth review: names that are tested in a loop which does not run
    "name_before_no_loop": ("def f(a: list[int], b: list[int]):\n top = max(a)\n return sum(x * y % 5 for x in a for y in b if top > 2)", ([3], []), ([3], [2, 4]), ([1], [2])),
    "name_before_a_short_loop": ("def f(a):\n n = len(a)\n top = max(a)\n c = 0\n for i in range(n):\n  for j in range(1, n):\n   if a[i] == top and a[j] < top:\n    c += 1\n return c", ([5],), ([5, 5, 3],)),
    "helper_before_no_loop": ("def average(t):\n m = sum(t) // len(t)\n return m\ndef f(a, b): return sum(1 for x in a for y in b if x > average(b))", ([1, 2, 3], []), ([1, 2, 3], [2, 2])),
    # what a sum has found beside its main part
    "cancels_but_for_a_little": ("def f(a, v):\n n = len(a)\n return sum(v[j] for i in range(n) if max(v) > i for j in range(n) if a[j] == a[i])", ([1] * 12, [1e16, 1.0, -1e16] * 4)),
    # tables that loops change here and there
    "both_of_a_pair": ("def f(a, k):\n n = len(a)\n won = [0] * n\n for i in range(n):\n  for j in range(i + 1, min(n, i + k + 1)):\n   if a[i] > a[j]:\n    won[i] += 1\n   elif a[j] > a[i]:\n    won[j] += 1\n return won",
                       ([3, 1, 2, 2, 5], 2), ([], 1), ([1], 4)),
    "place_that_is_not_asked_for": ("def f(a, b):\n t = [0] * 3\n for i in range(len(a)):\n  for y in b:\n   if y > a[i]:\n    t[10 // a[i]] += y\n return t", ([5, 0, 9], []), ([5, 9, 6], [7, 8]), ([5, 0], [-1])),
    "largest_in_a_place": ("def f(a, x):\n t = [0.5] * 4\n u = [9] * 4\n for i in range(len(a)):\n  for j in range(len(a)):\n   if a[i] != a[j]:\n    t[a[i] % 4] = max(t[a[i] % 4], x[j])\n    u[a[j] - a[i]] = min(u[a[j] - a[i]], i)\n return t, u",
                           ([1, 2, 3, 2], [2.5, -1.0, INF, 0.25]), ([], []), ([7], [1.5])),
    "default_in_a_place": ("def f(a, b, k):\n t = [2] * 3\n u = [-2] * 3\n for j in range(k):\n  t[k % 3] = min(t[k % 3], min((y for y in b if y < a[j]), default=0))\n  for i in range(len(a)):\n   u[a[i] % 3] = max(u[a[i] % 3], max((y for y in b if y > a[i]), default=0))\n return t, u",
                           ([1, 4, 6], [], 2), ([1, 4, 6], [5, 3], 3)),
    "beyond_and_back": ("def f(a, b):\n t = [0] * 2\n for x in a:\n  for y in b:\n   t[y % 2] += x * y\n return t", ([2**31, 2**31], [2**31, 2**31, -(2**31), -(2**31)]), ([1, 2], [3, 4])),
    "wraps_round_in_a_pair": ("def f(a):\n t = [0] * 5\n for i in range(len(a)):\n  for j in range(len(a)):\n   t[i - j] += a[j]\n return t", ([1, 2, 3],), ([],), ([1, 2, 3, 4, 5],)),
    "read_after_two_loops": ("def f(a):\n t = [0] * 9\n u = [1] * 9\n for x in a:\n  t[x] += 1\n for x in range(9):\n  for y in range(x + 1, 9):\n   if t[y] > t[x]:\n    u[x + y - 9] += t[x] - t[y]\n return t, u", ([1, 1, 4],)),
    # how many different ones
    "different_boxes": ("def f(a): return [len(set(x // k for x in a)) for k in range(1, 9)], [len({x * k % 7 for x in a if x % k != 1}) for k in range(1, 9)]", ([5, 17, 80, 81, 5, 0, -3] * 9,), ([],)),
    "different_floats": ("def f(x): return len(set(x)), len({v * 0.5 for v in x}), len({v / 3 for v in x[1:]})", ([INF, 1.0, -0.0, 0.0, 1.0, -INF] * 5,), ([2.5, 2.5],), ([-1.0, 1.0],)),
    "different_ones_so_far": ("def f(a): return sum(a[i] for i in range(len(a)) if not any(a[j] == a[i] for j in range(i))), [sum(1 for i in range(q) if not any(a[j] * i == a[i] * i for j in range(i))) for q in range(len(a))]", ([2, 3, 2, 0, 3, 7],)),
    "different_ranks": ("def f(a): return [len(set(sum(1 for z in a if z < y) % m for y in a)) for m in range(1, 5)]", ([5, 3, 9, 3, 1, 7],)),
    # loops that take larger steps, or one step only
    "steps_of_a_range": ("def f(a, b): return [x for x in range(a, b, 7)], [x for x in range(b, a, -7)], [i * x for i, x in enumerate(range(a, b, 5))], sum(x * y for x in range(a, b, 3) for y in range(x, b, 4)), [x for x in reversed(range(b, a, -9))]", (3, 50), (-20, 9), (9, 3), (0, 1)),
    "steps_near_the_end": ("def f(a, b): return [x for x in range(a, b, 7)], [x for x in range(b, a, -7)], [x for x in reversed(range(a, b, 7))]", (2**63 - 60, 2**63 - 9), (9 - 2**63, 60 - 2**63)),
    "one_value": ("def f(a, n): return [sum(j * 2 for j in range(n) if j == x) for x in a], [x in range(2, n, 3) for x in a], [sum(1 for j in range(1, n) if 6 // j > 1 and j == x) for x in a], [any(j == 10 // x for j in range(n, 0, -2)) for x in a if x]",
                  ([-1, 0, 2, 5, 9, 11], 10), ([3], 0), ([8], 9)),
}

MAY_REFUSE = {
    "a_nan_before_the_loop": ("def f(x):\n gap = max(x) - min(x)\n best = 0.0\n for v in x:\n  best = max(gap, best)\n return best", ([INF, INF],), ([1.0, 3.0],)),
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
    "second_name_in_a_branch": ("def f(a, k):\n b = list(a)\n c = []\n if k:\n  c = b\n b.sort()\n return c", ([3, 1, 2], 1)),
    "name_with_two_uses": ("def f(a):\n last = 0\n for x in a:\n  last += x\n  for y in a:\n   last = y\n return last", ([1, 2],)),
    "loop_variable_after_its_loop": ("def f(a):\n j = 0\n for x in a:\n  for j in range(3):\n   pass\n  for q in range(2):\n   j += q\n return j", ([1, 2],)),
    "whole_number_in_a_float": ("def f(x, y): return x + 1 == y, [x * x]", (2.0**53, 2**53), (94906267, 1.5)),
    "own_nan": ("def f(x): return sorted([v * 10 - v * 10 for v in x])", ([1.0, 1e308],)),
    "own_nan_in_list": ("def f(x):\n b = [v * 10 - v * 10 for v in x]\n return b[1] in b, b.count(b[1])", ([1.0, 1e308],)),
    "too_large": ("def f(a): return [x < 10**19 for x in a]", ([1, 2],)),
    "exact": ("def f(a, b): return sum(1 for x in a for y in b if x == y)", ([2**53 + 1], [2.0**53])),
    "whole_numbers_for_floats": ("def f(x: list[float]):\n t = 0\n for v in x:\n  t += v\n return t", ([2**53 - 1, 4, 1 - 2**53],), ([2**53, 1],), ([1, 2],)),
    "whole_numbers_for_floats_by_recursion": ("def f(x: list[float]):\n def g(i): return 0 if i < 0 else g(i - 1) + x[i]\n return g(len(x) - 1)", ([2**53, 1, 1, -2**53],), ([4, 5],)),
    "new_value_first": ("def f(x):\n best = 5.0\n for i in range(1, len(x)):\n  best = min(x[i] - x[i - 1], best)\n return best", ([INF, INF],), ([INF, INF, 3.0],), ([1.0, 3.0],)),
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


@pytest.fixture(params=["patient", "eager", "nervous"])
def way(request, monkeypatch):
    """Run a test three times: as it is, with every faster way started at once, and with each of them given up after a few steps."""
    if request.param != "patient":
        monkeypatch.setenv("NAIV_OPT", "-O0 -DPATIENCE=0" + (" -DALLOWANCE=0.005" if request.param == "nervous" else ""))


@pytest.mark.parametrize("name", AGREE)
def test_agrees(name, way):
    source, *inputs = AGREE[name]
    f = made(source)
    for args in inputs:
        try:
            want = f.function(*args)
        except (IndexError, ValueError):
            continue
        got = f(*args)
        assert same(got, want), args
        assert kinds(got) == kinds(want), args


def kinds(x):
    """list or tuple, all the way down."""
    return (type(x), *(kinds(y) for y in x if isinstance(y, (list, tuple)))) if isinstance(x, (list, tuple)) else None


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


@fast
def for_none(a: list[int], k: int) -> int:
    return sum(1 for x in a if any(k % d == 0 for d in range(2, k)))


@fast
def behind_a_test(a: list[int], n: int) -> list[int]:
    return [sum(1 for u in range(n) for v in range(n) if u * v % 7 == 3) if x > 1000 else 0 for x in a]


@fast
def chain(n: int) -> int:
    def longest(m):
        return 1 + max((longest(d) for d in range(1, m) if m % d == 0), default=0)
    return longest(n)


@fast
def halving(n: int) -> int:
    def g(i):
        return 0 if i == 0 else g(i // 2) + sum(j * i % 7 for j in range(i))
    return g(n)


@fast
def days(a: list[int], n: int) -> list[int]:
    return [sum(1 for d in range(n) if sum(t % 7 for t in range(d * 86400, d * 86400 + 5)) == x) for x in a]


@fast
def first_is_enough(a: list[int]) -> bool:
    n = len(a)
    return any(sum(1 for q in range(n) if a[q] * a[j] % 7 == 3) >= i for i in range(n) for j in range(n))


@fast
def squares(h: list[int], w: list[int]) -> list[int]:
    def fewest(h, w):
        if h == w:
            return 1
        return min(min((fewest(k, w) + fewest(h - k, w) for k in range(1, h)), default=h * w), min((fewest(h, k) + fewest(h, w - k) for k in range(1, w)), default=h * w))
    high = [x + 1 for x in h]
    wide = [x + 1 for x in w]
    return [fewest(high[i], wide[i]) for i in range(len(h))]


def test_only_what_python_computes():
    """None of these may take longer because naiv computes more than it is asked for."""
    quick = (ways, (2, 1)), (divisor, (2, 1)), (pairs, (2,)), (guarded, ([1], 5)), (roots, ([5], 5)), (for_none, ([], 5)), (behind_a_test, ([1], 5)), (chain, (9,)), (halving, (9,)), (days, ([10], 5)), \
        (first_is_enough, ([1],)), (squares, ([1], [1]))
    for f, args in quick:
        f.program(*args)
        f(*args)
    start = time.perf_counter()
    assert ways(12, 6) == 924 and ways(40, 20) == math.comb(40, 20)
    assert divisor(7680, 4320) == 480
    assert pairs(600) == 300
    assert guarded([1], 10**12) == -1
    assert roots([49, 1024], 30_000_000) == [7, 32]
    assert for_none([], 10**9 + 7) == 0
    assert behind_a_test([1, 2], 10**6) == [0, 0]
    assert chain(110_880) == 11
    assert halving(131_072) == halving.function(131_072)
    assert days([10], 10_000) == days.function([10], 10_000)
    assert first_is_enough([i % 7 for i in range(40_000)])
    assert squares([4, 2, 5], [5, 4, 3]) == [5, 4, 3]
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
    pairs = "".join(f"  if x == {i} and y > {i % 7}:\n   continue\n  if x > {i * 3} and y < {i}:\n   c += {i}\n" for i in range(24))
    h = made(f"def f(a, b):\n c = 0\n for x, y in zip(a, b):\n{pairs} return c")
    assert h([1, 9], [2, 3]) == h.function([1, 9], [2, 3])
    exits = made("def f(a, b, k):\n for i in range(len(a)):\n  if a[i] == k:\n   break\n  for j in range(i):\n   if a[j] + b[i] == k:\n    return j\n   if a[j] == b[i]:\n    break\n   if a[j] > b[i]:\n    return i\n return 0")
    assert [exits([3, 1, 4, 1, 5], [2, 7, 1, 8, 2], k) for k in (60, 5, 4)] == [exits.function([3, 1, 4, 1, 5], [2, 7, 1, 8, 2], k) for k in (60, 5, 4)]
    assert time.perf_counter() - start < 30


RATE_LIST = [1]
NAN_LIST = [1.0, NAN, 0.5]


@fast
def first_rate(k: int):
    return RATE_LIST[0] + k


@fast
def sorted_constants():
    return sorted(NAN_LIST)


def test_constants_that_change_their_type_or_hold_a_nan():
    assert first_rate(1) == 2
    RATE_LIST[0] = 1.0
    assert first_rate(1) == 2.0
    RATE_LIST[0] = 1
    with pytest.raises(NaivError, match="nan"):
        sorted_constants()


def test_too_large_a_program(monkeypatch):
    """If the faster way takes too much C, the loops stay as they are written."""
    monkeypatch.setattr(engine, "LARGEST", 1)
    f = made("def f(a): return [sum(1 for y in a[:i] if y < x) for i, x in enumerate(a)]")
    assert f([3, 1, 2, 5]) == [0, 0, 1, 3] and f.program([3, 1]).report()["runs_in"] == "n^2"


def test_too_large_a_list(monkeypatch, tmp_path):
    f = made("def f(m):\n t = [[j for j in range(m)] for i in range(4)]\n return t[0][0]")
    assert f(5) == 0
    with pytest.raises(MemoryError):
        f(2**60)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NAIV_CACHE", ".")
    assert made("def f(a): return sum(a) + 12345")([1.5]) == 12346.5


CHANGED = {
    "changes_its_list": "K = [1]\ndef put(t): t[0] = 5\nput(K)\ndef f(x: int) -> int: return x * K[0]\n",
    "global": "K = 1\ndef put():\n    global K\n    K = 5\nput()\ndef f(x: int) -> int: return x * K\n",
    "second_name": "A = [1, 2]\nB = A\nB.append(5)\ndef f(x: int) -> int: return x * sum(A)\n",
    "defined_under_if": "def g(x: int) -> int: return x\nif True:\n    def g(x: int) -> int: return x + 1\ndef f(x: int) -> int: return g(x)\n",
    "decorated": "def twice(g): return lambda x: 2 * g(x)\n@twice\ndef g(x: int) -> int: return x\ndef f(x: int) -> int: return g(x)\n",
    "not_main": "K = 1\nif __name__ != '__main__': K = 7\ndef f(x: int) -> int: return x * K\n",
    "over_its_rows": "GRID = [[1, 2], [3, 4]]\nfor row in GRID:\n    row[0] *= 10\ndef f(i: int) -> int: return GRID[i % 2][0]\n",
    "over_its_numbered_rows": "GRID = [[1, 2], [3, 4]]\nfor i, row in enumerate(GRID): row[0] = i\ndef f(i: int) -> int: return GRID[i % 2][0]\n",
    "over_two_lists": "A = [3, 1]\nB = [5, 2]\nfor t in (A, B):\n    t.sort()\ndef f(i: int) -> int: return A[i % 2] + B[i % 2]\n",
    "name_in_a_function": "K = [1, 2]\ndef setup():\n    t = K\n    t.append(5)\nsetup()\ndef f(x: int) -> int: return x + sum(K)\n",
    "returned_list": "K = [1, 2]\ndef get(): return K\nget().append(4)\ndef f(x: int) -> int: return x + sum(K)\n",
    "mapped": "K = [1, 2]\ndef put(t): t += [5]\nlist(map(put, [K]))\ndef f(x: int) -> int: return x + sum(K)\n",
    "second_name_of_a_function": "K = [1, 2]\ndef put(t): t[0] = 9\ng = put\ng(K)\ndef f(x: int) -> int: return x + sum(K)\n",
    "changed_twice": "K = [1, 2]\nK.append(3)\nK[0] = 5\ndef f(x: int) -> int: return x + sum(K)\n",
    "by_name": "K = [1, 2]\ndef put(*, t): t.append(5)\nput(t=K)\ndef f(x: int) -> int: return x + sum(K)\n",
    "method_of_list": "K = [1, 2]\nlist.append(K, 7)\ndef f(x: int) -> int: return x + sum(K)\n",
    "lambda": "K = [1, 2]\n(lambda t: t.append(3))(K)\ndef f(x: int) -> int: return x + sum(K)\n",
    "in_a_class": "K = [1, 2]\nclass C:\n    k = K\nC.k.append(3)\ndef f(x: int) -> int: return x + sum(K)\n",
    "inside_a_list": "K = [1, 2]\ndef put():\n    t = [K]\n    t[0] += [5]\nput()\ndef f(x: int) -> int: return x + sum(K)\n",
    "default": "RATE = 1\nRATE += 4\ndef f(x: int, rate: int = RATE) -> int: return x * rate\n",
    "default_list": "K = [1]\ndef f(x: int, k: list[int] = K) -> int: return x * sum(k)\nK.append(4)\n",
    "by_its_own_name": "K = [1, 2]\ndef setup():\n    K.append(5)\nsetup()\ndef f(x: int) -> int: return x + sum(K)\n",
    "one_by_one": "PRIME = [True] * 30\ndef sieve():\n    for i in range(2, 30):\n        for j in range(2 * i, 30, i):\n            PRIME[j] = False\nsieve()\ndef f(x: int) -> int: return sum(1 for i in range(2, x) if PRIME[i])\n",
    "two_of_a_name": "K = [1, 2]\ndef setup(t):\n    t.append(5)\nsetup(K)\ndef setup(n: int) -> int: return n + sum(K)\n",
    "inner_of_the_same_name": "K = [1, 2]\ndef put(t): t.append(5)\ndef other(x: int) -> int:\n    def put(y): return y\n    return put(x)\nput(K)\ndef f(x: int) -> int: return x + sum(K)\n",
    "index": "LAST = 0\nK = [1, 2]\nLAST += 1\nK[LAST] = 5\ndef f(x: int) -> int: return x * K[0]\n",
}


@pytest.mark.parametrize("name", CHANGED)
def test_files_that_change_their_constants(name, tmp_path):
    file = tmp_path / "p.py"
    file.write_text(CHANGED[name])
    with pytest.raises(NaivError):
        load(file)[-1](10)


def test_numpy():
    np = pytest.importorskip("numpy")
    f = made("import numpy\nRATE, MANY = numpy.float64(0.5), numpy.int64(3)\ndef f(x): return x * RATE + MANY")
    assert f(3) == 4.5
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
    # What a function makes for itself it may change, and a number stays what it was.
    file.write_text("K = [1, 2]\nN = 3\ndef squares(n: int) -> list[int]:\n    out = [0] * n\n    for i in range(n):\n        out[i] += i * i\n    return out\n"
                    "print(squares(N), K)\nK2 = K\nK2.append(N)\ndef f(x: int, n: int = N) -> int: return x * N + n\nN2 = N + 1\ndef g(x: int) -> int: return x * N2\n")
    assert load(file)[1](10) == 33 and load(file)[2](10) == 40 and load(file)[0](3) == [0, 1, 4]
    file.write_text("K = [1, 2]\ndef squares(n: int) -> list[int]:\n    out = [0] * n\n    for i in range(n):\n        out[i] += i * i\n    return out\nprint(squares(3), K)\ndef f(x: int) -> int: return x * sum(K)\n")
    assert load(file)[1](10) == 30
    file.write_text("RATES = [3, 5]\nBASE = RATES[0] + max(RATES)\nRATES.append(4)\ndef f(a: list[int]):\n    return a[0] * BASE\ndef g(a: list[int]):\n    return a[0] in RATES\n")
    f, g = load(file)
    with pytest.raises(NaivError, match=r"the value of RATES \(line 3\)"):
        g([4])
