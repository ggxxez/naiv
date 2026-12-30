"""Everyday questions, asked the obvious way. Try `naiv check examples/orders.py` and `naiv ask examples/orders.py`."""


def charged_twice(customer: list[int], amount: list[int], minute: list[int]) -> int:
    """How many pairs of orders look like the same order placed twice: same customer, same amount, at most five minutes apart?"""
    n = len(customer)
    return sum(1 for i in range(n) for j in range(i) if customer[i] == customer[j] and amount[i] == amount[j] and abs(minute[i] - minute[j]) <= 5)


def busiest(start: list[int], end: list[int]) -> int:
    """What is the largest number of meetings that run at the same moment?"""
    return max((sum(1 for j in range(len(start)) if start[j] <= t < end[j]) for t in start), default=0)


def days_until_cheaper(price: list[int]) -> list[int]:
    """For each day: after how many days is the price lower? 0 if never."""
    n = len(price)
    return [min((j - i for j in range(i + 1, n) if price[j] < price[i]), default=0) for i in range(n)]


def nearest_shop(home: list[int], shop: list[int]) -> list[int]:
    """How far is it from each home to the nearest shop along the road?"""
    return [min((abs(h - s) for s in shop), default=0) for h in home]
