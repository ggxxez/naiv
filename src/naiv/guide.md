# Writing for naiv

naiv runs plain Python functions with better algorithms than they are written with. Write the version that is obviously right.
Do not optimise: no sorting, hashing, prefix sums, heaps or two pointers. A loop over all pairs is fine, and easier to check.

```python
def warmer_before(t: list[float]) -> list[int]:
    """For each day: how many earlier days were warmer?"""
    return [sum(1 for j in range(i) if t[j] > t[i]) for i in range(len(t))]
```

**Types.** Annotate every parameter: `int`, `float`, `bool`, `str`, `list[int]`, `list[float]`, `list[str]`, `list[list[int]]` (rows of equal length).

**You can use**
- numbers, `+ - * / // % **`, comparisons, `and or not`, `x if c else y`, `abs min max len int float`
- `sum`, `min(..., default=)`, `max(..., default=)`, `any`, `all`, `len(set(...))`, `a.count(x)`, `x in a`
- comprehensions over `range`, lists, slices, `enumerate`, `zip`, `combinations(a, 2)`, with conditions inside `sum`, `min`, `max`, `any`, `all`
- lists as `[expression for i in range(n)]`, `[0] * n`, `sorted(a)`
- `for` loops that only collect: `count += x`, `best = max(best, x)`, `if x > best: best = x`, `found = True`, `table[i] += x`, `out.append(x)` once per step,
  `return True` or `return False`
- tables filled in order: `best[i] = max(best[i], best[j] + 1)` for `j < i`
- functions, and functions that call themselves with whole numbers. Their results are remembered, so plain recursion is fine:

```python
def fewest_coins(coin: list[int], amount: int) -> int:
    def fewest(k):
        return 0 if k == 0 else min((fewest(k - c) + 1 for c in coin if c <= k), default=10**15)
    return fewest(amount)
```

**You cannot use** `while`, classes, dictionaries, sets other than `len(set(...))`, `break` after counting, changing a list you were given, printing or files.
There is no infinity for whole numbers: use a large number such as `10**15` as the default.

**What becomes fast.** Conditions and values should be sums and products of things about `i` and things about `j`, compared with `< <= > >= == !=`, `abs`, `%` or
`and`/`or`: `a[j] < a[i]`, `a[i] + a[j] == t`, `abs(a[i] - a[j]) <= d`, `i - j <= k`, `best(j) + (x[i] - x[j]) ** 2`.

**Check your work**
- `naiv check file.py` compares every function with Python itself on random inputs and reports how its cost grows. `--json` gives the same for programs.
- A line `why_not` says which condition kept a loop slow.
- Whenever Python gives an answer, naiv gives the same one. The exceptions: a whole number beyond 64 bits is an error, and a sum of floats can differ in the last digits.
