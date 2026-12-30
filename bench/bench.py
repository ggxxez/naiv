"""How long the same obvious program takes in Python, in C, and with naiv.

    python bench/bench.py            about a minute; needs gcc

Python and C run on as many items as they manage in a few seconds; larger times are scaled up by n^2 or n^3 and marked with ~.
"""
import pathlib
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "examples"), str(HERE.parent / "src")]

import classics  # noqa: E402
import orders  # noqa: E402
from data import INPUTS  # noqa: E402

from naiv import fast  # noqa: E402
from naiv.reference import python  # noqa: E402

#           power of n, items for Python, items for C
PROGRAMS = {"charged_twice": (2, 3000, 100_000), "inversions": (2, 3000, 200_000), "longest_rise": (2, 3000, 100_000), "cheapest_trip": (2, 2000, 100_000), "rising_triples": (3, 200, 4000)}


def spoken(s):
    for unit, size in (("years", 31_557_600), ("days", 86_400), ("hours", 3600), ("minutes", 60)):
        if s >= size * (2 if unit != "years" else 1):
            return f"{s / size:,.0f} {unit}"
    return f"{s:.2f} s"


def timed(f, args, times=1):
    best = None
    for _ in range(times):
        start = time.perf_counter()
        f(*args)
        best = min(best or 1e99, time.perf_counter() - start)
    return best


def main():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["gcc", "-O3", "-march=native", "-mprefer-vector-width=512", "-fopenmp", str(HERE / "slow.c"), "-o", f"{d}/slow"], check=True)

        def c(name, n, threads=1):
            """The best of three runs."""
            return min(float(subprocess.run([f"{d}/slow", name, str(n), str(threads)], capture_output=True, text=True, check=True).stdout.split()[0]) for _ in range(3))
        print(f"{'':16}{'items':>12}{'Python':>16}{'C, 1 thread':>16}{'C, 4 threads':>16}{'naiv':>10}{'C / naiv':>12}")
        for name, (power, few, some) in PROGRAMS.items():
            program = getattr(orders if name == "charged_twice" else classics, name)
            plain = timed(python(fast(program)), INPUTS[name](few))
            one, four = c(name, some), c(name, some, 4) if name not in ("longest_rise", "cheapest_trip") else None
            f = fast(program)
            f(*INPUTS[name](10))
            for n in (100_000, 1_000_000, 10_000_000):
                if power == 3 and n > 1_000_000:
                    continue  # the answer no longer fits in 64 bits
                args = INPUTS[name](n)
                ours = timed(f, args, 3 if n <= 1_000_000 else 1)
                grow = (n / some) ** power
                mark = "" if n == some else "~"
                slow = "~" + spoken(plain * (n / few) ** power), mark + spoken(one * grow), mark + spoken(four * grow) if four else "-"
                print(f"{name:16}{n:12,}" + "".join(f"{x:>16}" for x in slow) + f"{ours:9.2f}s{one * grow / ours:12,.0f}", flush=True)
                del args


if __name__ == "__main__":
    main()
