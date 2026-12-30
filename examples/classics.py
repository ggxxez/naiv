"""Well-known problems, each solved in the most obvious way. Plain Python: naiv is not mentioned here at all."""


def inversions(a: list[int]) -> int:
    """How many pairs are out of order?"""
    count = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i] > a[j]:
                count += 1
    return count


def longest_rise(a: list[int]) -> int:
    """The longest selection, in order, in which every number is larger than the one before."""
    n = len(a)
    if n == 0:
        return 0
    best = [1] * n
    for i in range(1, n):
        for j in range(i):
            if a[j] < a[i]:
                best[i] = max(best[i], best[j] + 1)
    return max(best)


def cheapest_trip(x: list[int], fee: int) -> int:
    """Travel along stops x. Each leg costs its length squared plus a fee. What is the cheapest way to the last stop?"""
    def cost(i):
        return 0 if i == 0 else min(cost(j) + (x[i] - x[j]) ** 2 + fee for j in range(i))
    return cost(len(x) - 1)


def best_streak(a: list[int]) -> int:
    """The largest sum of neighbouring numbers."""
    best = a[0]
    for i in range(len(a)):
        for j in range(i, len(a)):
            best = max(best, sum(a[i:j + 1]))
    return best


def rising_triples(a: list[int]) -> int:
    """In how many ways can one pick three numbers, in order, that rise?"""
    n = len(a)
    return sum(1 for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n) if a[i] < a[j] < a[k])


def multiply(a: list[int], b: list[int]) -> list[int]:
    """The product of two polynomials."""
    c = [0] * (len(a) + len(b) - 1)
    for i in range(len(a)):
        for j in range(len(b)):
            c[i + j] += a[i] * b[j]
    return c


def pair_sum(a: list[int], target: int) -> bool:
    """Do two of the numbers add up to the target?"""
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i] + a[j] == target:
                return True
    return False


def one_trade(price: list[int]) -> int:
    """The most one can make by buying once and selling later."""
    return max((price[j] - price[i] for i in range(len(price)) for j in range(i + 1, len(price))), default=0)


def moving_top(a: list[int], width: int) -> list[int]:
    """The largest of the last `width` numbers, at every place."""
    return [max(a[max(0, i - width + 1):i + 1]) for i in range(len(a))]


def close_pairs(a: list[int], gap: int) -> int:
    """How many pairs of numbers differ by at most `gap`?"""
    return sum(1 for i in range(len(a)) for j in range(i) if abs(a[i] - a[j]) <= gap)


def beaten_twice(speed: list[int], price: list[int]) -> list[int]:
    """For each product: how many others are both faster and cheaper?"""
    n = len(speed)
    return [sum(1 for j in range(n) if speed[j] > speed[i] and price[j] < price[i]) for i in range(n)]


def total_distance(x: list[int]) -> int:
    """The sum of the distances between all pairs."""
    return sum(abs(p - q) for p in x for q in x)


def divisible_pairs(a: list[int]) -> int:
    """How many pairs have a sum divisible by 60?"""
    return sum(1 for i in range(len(a)) for j in range(i) if (a[i] + a[j]) % 60 == 0)


def different(a: list[int]) -> int:
    """How many different numbers are there?"""
    return sum(1 for i in range(len(a)) if not any(a[j] == a[i] for j in range(i)))


def warmer_before(t: list[float]) -> list[int]:
    """For each day: how many earlier days were warmer?"""
    return [sum(1 for j in range(i) if t[j] > t[i]) for i in range(len(t))]


def stairs(n: int) -> int:
    """In how many ways can one climb n stairs, one or two at a time?"""
    def ways(k):
        return 1 if k < 2 else ways(k - 1) + ways(k - 2)
    return ways(n)


def common(s: str, t: str) -> int:
    """The length of the longest common subsequence of two texts."""
    def best(i, j):
        if i < 0 or j < 0:
            return 0
        if s[i] == t[j]:
            return best(i - 1, j - 1) + 1
        return max(best(i - 1, j), best(i, j - 1))
    return best(len(s) - 1, len(t) - 1)
