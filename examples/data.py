"""Random inputs of a given size for the programs in classics.py."""
import random


def numbers(n, top=10**9, seed=1, low=0):
    r = random.Random(seed)
    return [r.randrange(low, top) for _ in range(n)]


def road(n, seed=2):
    r, at, out = random.Random(seed), 0, []
    for _ in range(n):
        at += r.randrange(1, 100)
        out.append(at)
    return out


def orders(n, seed=7):
    """n orders: which customer, how much, and in which minute."""
    r = random.Random(seed)
    return [r.randrange(n // 10 + 1) for _ in range(n)], [r.randrange(20) for _ in range(n)], [i // 100 for i in range(n)]


INPUTS = {
    "charged_twice": lambda n: orders(n),
    "inversions": lambda n: (numbers(n),),
    "longest_rise": lambda n: (numbers(n),),
    "cheapest_trip": lambda n: (road(n), 1_000_000),
    "best_streak": lambda n: (numbers(n, 1000, low=-1000),),
    "rising_triples": lambda n: (numbers(n),),
    "multiply": lambda n: (numbers(n, 1000), numbers(n, 1000, 3)),
    "pair_sum": lambda n: ([2 * x for x in numbers(n)], 1_000_001),  # there is no such pair
    "one_trade": lambda n: (numbers(n),),
    "moving_top": lambda n: (numbers(n), max(1, n // 10)),
    "close_pairs": lambda n: (numbers(n), 1000),
    "beaten_twice": lambda n: (numbers(n), numbers(n, seed=5)),
    "total_distance": lambda n: (numbers(n, 1_000_000),),
    "divisible_pairs": lambda n: (numbers(n),),
    "different": lambda n: (numbers(n, max(2, n)),),
    "warmer_before": lambda n: ([x / 7 for x in numbers(n)],),
    "stairs": lambda n: (min(n, 90),),
    "common": lambda n: ("".join("acgt"[x % 4] for x in numbers(min(n, 3000))), "".join("acgt"[x % 4] for x in numbers(min(n, 3000), seed=4))),
}
