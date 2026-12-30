"""Twenty-four small problems in plain words, each with the obvious solution, and inputs of any size.

The solutions here are the reference that every answer in the study is compared with.
"""
import random


def overlaps(start: list[int], end: list[int]) -> list[int]:
    """Meeting i runs from start[i] to end[i] (end is later than start). For every meeting, count the OTHER meetings that share some time with it. Meetings that only touch (one ends exactly when the other starts) do not count."""
    n = len(start)
    return [sum(1 for j in range(n) if j != i and start[j] < end[i] and start[i] < end[j]) for i in range(n)]


def bigger_before(customer: list[int], amount: list[int]) -> list[int]:
    """Orders arrive one after another. For every order, count the EARLIER orders of the same customer with a strictly larger amount."""
    return [sum(1 for j in range(i) if customer[j] == customer[i] and amount[j] > amount[i]) for i in range(len(amount))]


def songs(length: list[int], minutes: int) -> int:
    """Count the pairs of songs (i < j) whose lengths, in seconds, add up to a multiple of `minutes` * 60. `minutes` is at least 1."""
    m = minutes * 60
    return sum(1 for i in range(len(length)) for j in range(i) if (length[i] + length[j]) % m == 0)


def steady_climb(reading: list[int], step: int) -> int:
    """Pick readings from left to right (not necessarily neighbours) so that each picked reading is at least `step` higher than the one picked before it. `step` is at least 1. What is the largest number of readings one can pick? 0 for an empty list."""
    def best(i):
        return 1 + max((best(j) for j in range(i) if reading[j] + step <= reading[i]), default=0)
    return max((best(i) for i in range(len(reading))), default=0)


def bus_trip(stop: list[int], toll: list[int]) -> int:
    """Stops lie along a road at increasing positions stop[0] < stop[1] < ... You start at stop 0 and must end at the last stop. A ride from stop j directly to a later stop i costs (stop[i] - stop[j]) squared plus toll[i]. What is the cheapest total? 0 if there is only one stop. There is at least one stop."""
    def cost(i):
        return 0 if i == 0 else min(cost(j) + (stop[i] - stop[j]) ** 2 + toll[i] for j in range(i))
    return cost(len(stop) - 1)


def hold(price: list[int], days: int) -> int:
    """Buy on one day and sell at least `days` days later (day j with j - i >= days, `days` at least 1). What is the best possible price[j] - price[i]? 0 if no trade makes money or no trade is possible."""
    n = len(price)
    return max((price[j] - price[i] for i in range(n) for j in range(i + days, n)), default=0) if any(price[j] > price[i] for i in range(n) for j in range(i + days, n)) else 0


def near_twins(a: list[int], value_gap: int, place_gap: int) -> int:
    """Count the pairs i < j with j - i <= place_gap and |a[i] - a[j]| <= value_gap."""
    return sum(1 for j in range(len(a)) for i in range(max(0, j - place_gap), j) if abs(a[i] - a[j]) <= value_gap)


def cooler_by(temp: list[int], k: int) -> list[int]:
    """For every day i: the highest temperature among days i-k ... i (as far as they exist, day i included) minus the temperature of day i."""
    return [max(temp[j] for j in range(max(0, i - k), i + 1)) - temp[i] for i in range(len(temp))]


def peaks(a: list[int]) -> int:
    """Count the triples i < j < k in which the middle one is strictly larger than both others: a[i] < a[j] and a[k] < a[j]."""
    n = len(a)
    return sum(1 for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n) if a[i] < a[j] and a[k] < a[j])


def weighted_distance(x: list[int], w: list[int]) -> int:
    """The sum over all pairs i < j of w[i] * w[j] * |x[i] - x[j]|. The result fits in 64 bits."""
    return sum(w[i] * w[j] * abs(x[i] - x[j]) for i in range(len(x)) for j in range(i))


def runs_with_sum(a: list[int], total: int) -> int:
    """Count the non-empty runs of neighbouring numbers a[i..j] whose sum is exactly `total`. Numbers may be negative."""
    n = len(a)
    return sum(1 for i in range(n) for j in range(i, n) if sum(a[i:j + 1]) == total)


def longest_within(a: list[int], budget: int) -> int:
    """The length of the longest run of neighbouring numbers whose sum is at most `budget`. Numbers may be negative. 0 if there is none."""
    n = len(a)
    return max((j - i + 1 for i in range(n) for j in range(i, n) if sum(a[i:j + 1]) <= budget), default=0)


def bargains(price: list[int], quality: list[int]) -> int:
    """A product is pointless if some other product costs at most as much and has strictly higher quality. Count the products that are NOT pointless."""
    n = len(price)
    return sum(1 for i in range(n) if not any(price[j] <= price[i] and quality[j] > quality[i] for j in range(n)))


def doubled(a: list[int]) -> int:
    """Count the pairs i < j with a[j] > 2 * a[i]. Numbers may be negative."""
    return sum(1 for j in range(len(a)) for i in range(j) if a[j] > 2 * a[i])


def echo(sound: list[int], room: list[int]) -> list[int]:
    """A sound played in a room: out[k] is the sum of sound[k - d] * room[d] over all delays d for which both exist. out has the same length as sound."""
    return [sum(sound[k - d] * room[d] for d in range(len(room)) if d <= k) for k in range(len(sound))]


def last_bigger(a: list[int]) -> list[int]:
    """For every i: the largest index j < i with a[j] > a[i], or -1 if there is none."""
    return [max((j for j in range(i) if a[j] > a[i]), default=-1) for i in range(len(a))]


def loudest(power: list[int]) -> list[int]:
    """Speakers stand in a row, one at each position. A speaker at position j is heard at position i with loudness power[j] - |i - j|. For every position: the loudest one hears."""
    n = len(power)
    return [max(power[j] - abs(i - j) for j in range(n)) for i in range(n)]


def mixed_pairs(size: list[int], colour: list[int]) -> int:
    """Count the pairs i < j with the same size and different colours."""
    return sum(1 for i in range(len(size)) for j in range(i) if size[i] == size[j] and colour[i] != colour[j])


def job_chain(start: list[int], end: list[int], pay: list[int]) -> int:
    """Jobs are listed in the order in which they may be done; job i runs from start[i] to end[i] and pays pay[i] > 0. Choose jobs, keeping the listed order, so that each chosen job starts no earlier than the previously chosen one ends. What is the largest total pay? 0 without jobs."""
    def best(i):
        return pay[i] + max((best(j) for j in range(i) if end[j] <= start[i]), default=0)
    return max((best(i) for i in range(len(pay))), default=0)


def cheaper_total(price: list[int]) -> list[int]:
    """For every item: the sum of the prices of the EARLIER items that are strictly cheaper than it."""
    return [sum(price[j] for j in range(i) if price[j] < price[i]) for i in range(len(price))]


def repeated(a: list[int]) -> int:
    """How many different numbers occur at least twice in the list?"""
    n = len(a)
    return sum(1 for i in range(n) if not any(a[j] == a[i] for j in range(i)) and any(a[j] == a[i] for j in range(i + 1, n)))


def cut_costs(a: list[int], fee: int) -> int:
    """Cut the list into consecutive groups. A group costs `fee` plus the square of the sum of its numbers. All numbers are at least 0. What is the smallest total cost? 0 for an empty list."""
    def cost(i):
        return 0 if i == 0 else min(cost(j) + fee + sum(a[j:i]) ** 2 for j in range(i))
    return cost(len(a))


def in_range(reading: list[int], low: list[int], high: list[int]) -> list[int]:
    """For every question q: how many readings r satisfy low[q] <= r <= high[q]? The lists low and high have the same length; readings may have another length. low[q] may be above high[q], then the answer is 0."""
    return [sum(1 for r in reading if low[q] <= r <= high[q]) for q in range(len(low))]


def two_windows(a: list[int], k: int) -> int:
    """Choose two windows of exactly k neighbouring numbers that do not overlap. What is the largest possible sum of all the numbers in both? k is at least 1 and the list has at least 2 * k numbers."""
    n = len(a)
    return max(sum(a[i:i + k]) + sum(a[j:j + k]) for i in range(n - k + 1) for j in range(i + k, n - k + 1))


TASKS = [overlaps, bigger_before, songs, steady_climb, bus_trip, hold, near_twins, cooler_by, peaks, weighted_distance, runs_with_sum, longest_within, bargains, doubled, echo,
         last_bigger, loudest, mixed_pairs, job_chain, cheaper_total, repeated, cut_costs, in_range, two_windows]


def inputs(name, n, seed=0, top=None):
    """One random input with about n items. Small `top` makes ties and hits likely."""
    r = random.Random(f"{name} {seed} {n}")
    top = top or 10**6
    low = -top if name in ("steady_climb", "near_twins", "cooler_by", "peaks", "weighted_distance", "runs_with_sum", "longest_within", "doubled", "last_bigger", "loudest", "in_range", "two_windows", "echo") else 0

    def some(m=n, a=low, b=top):
        return [r.randrange(a, b + 1) for _ in range(m)]

    def spans():
        s = some(a=0)
        return s, [x + r.randrange(1, max(2, top // 3 + 2)) for x in s]
    if name == "overlaps":
        return spans()
    if name == "bigger_before":
        return some(b=max(1, n // 10)), some()
    if name == "songs":
        return some(), r.randrange(1, 4)
    if name == "steady_climb":
        return some(), r.randrange(1, max(2, top // 50 + 2))
    if name == "bus_trip":
        at, stop = 0, []
        for _ in range(max(1, n)):
            stop.append(at)
            at += r.randrange(1, 100)
        return stop, some(max(1, n), 0, 10**5)
    if name == "hold":
        return some(), r.randrange(1, max(2, n // 4 + 2))
    if name == "near_twins":
        return some(), r.randrange(0, top // 100 + 3), r.randrange(1, max(2, n // 5 + 2))
    if name == "cooler_by":
        return some(), r.randrange(0, max(1, n // 5) + 1)
    if name == "weighted_distance":
        return some(a=-1000, b=1000), some(a=0, b=20)
    if name in ("runs_with_sum", "longest_within"):
        return some(a=-min(top, 1000), b=min(top, 1000)), r.randrange(-3, min(top, 1000) + 1)
    if name == "bargains":
        return some(), some()
    if name == "echo":
        return some(a=-1000, b=1000), some(max(1, n // 2) if n else 0, -1000, 1000)
    if name == "mixed_pairs":
        return some(b=max(1, n // 20)), some(b=5)
    if name == "job_chain":
        return (*spans(), some(a=1, b=1000))
    if name == "cut_costs":
        return some(a=0, b=100), r.randrange(0, 10**5)
    if name == "in_range":
        return some(), some(max(0, n - n // 3)), some(max(0, n - n // 3))
    if name == "two_windows":
        k = r.randrange(1, max(2, n // 4 + 1))
        return some(max(2 * k, n), -1000, 1000), k
    return (some(),)
