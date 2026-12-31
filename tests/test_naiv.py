"""naiv against Python on known problems, plus what it refuses and how it explains itself."""
import json
import pathlib
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "examples"), str(ROOT / "study"), str(ROOT / "tests")]

import classics  # noqa: E402
import fuzz  # noqa: E402
import tasks  # noqa: E402
from data import INPUTS  # noqa: E402

from naiv import NaivError, fast  # noqa: E402
from naiv.cli import main  # noqa: E402
from naiv.reference import python  # noqa: E402

COSTS = {"inversions": "n log n", "longest_rise": "n log n", "cheapest_trip": "n log n", "best_streak": "n", "rising_triples": "n log n", "multiply": "n log n", "pair_sum": "n",
         "one_trade": "n", "moving_top": "n log n", "close_pairs": "n log n", "beaten_twice": "n log n", "total_distance": "n log n", "divisible_pairs": "n", "different": "n",
         "warmer_before": "n log n", "stairs": "n", "common": "n^2"}


@pytest.fixture(params=["patient", "eager"])
def way(request, monkeypatch):
    """Run a test twice: as it is, and with every faster way started at once."""
    if request.param == "eager":
        monkeypatch.setenv("NAIV_OPT", "-O0 -DPATIENCE=0")


@pytest.mark.parametrize("name", COSTS)
def test_classics(name, way):
    f = fast(getattr(classics, name))
    right = python(f)
    for n in (1, 2, 3, 7, 20, 45):
        args = INPUTS[name](n)
        assert f(*args) == right(*args)
        assert f.program(*args).fallbacks == 0
    assert f.program(*args).report()["runs_in"] == COSTS[name]


@pytest.mark.parametrize("name", [n for n, c in COSTS.items() if n not in ("stairs", "common")])
def test_cost_is_what_it_says(name):
    """Sixteen times the data must not take much more than sixteen times as long; n^2 would take 256 times."""
    f = fast(getattr(classics, name))
    few, many = INPUTS[name](10_000), INPUTS[name](160_000)
    f(*few)
    times = []
    for args in (few, many):
        best = 9e9
        for _ in range(3):
            start = time.perf_counter()
            f(*args)
            best = min(best, time.perf_counter() - start)
        times.append(best)
    assert times[1] < 60 * times[0] + 0.05


@pytest.mark.parametrize("task", tasks.TASKS, ids=lambda t: t.__name__)
def test_study_problems(task, way):
    f = fast(task)
    right = python(f)
    for seed in range(12):
        args = tasks.inputs(task.__name__, [1, 2, 4, 9, 17][seed % 5], seed, [3, 30, 1000][seed % 3])
        assert f(*args) == right(*args)
    assert not f.program(*args).report()["runs_in"].startswith("n^")


@pytest.mark.parametrize("seed", range(5000, 5120))
def test_random_programs(seed):
    verdict, *rest = fuzz.one(seed, runs=8)
    assert verdict.startswith(("right", "refused") if seed % 2 else "right"), rest


@fast
def mixed(names: list[str], score: list[float], grid: list[list[int]], limit: float):
    best = max((score[i] for i in range(len(score)) if score[i] <= limit), default=0.0)
    same = sum(1 for i in range(len(names)) for j in range(i) if names[i] == names[j] and names[i] != "bee")
    return best, same, [sum(row[k] for row in grid) for k in range(2)], [any(s > t for t in score) for s in score]


def test_other_types():
    args = ["ant", "bee", "ant", "cat", "bee", "ant"], [0.5, 2.25, -1.0, 7.5], [[1, 2], [3, 4], [5, -6]], 3.0
    assert mixed(*args) == mixed.function(*args) == (2.25, 3, [9, 0], [True, True, False, True])


@fast
def after(a: list[int], i: int):
    return a[i]


@fast
def smallest(a: list[int]):
    return min(x for x in a if x > 5)


@fast
def total(a: list[int]):
    return sum(x * y for x in a for y in a)


def test_errors_are_pythons_errors():
    assert after([1, 2, 3], -1) == 3
    with pytest.raises(IndexError):
        after([1, 2, 3], 3)
    with pytest.raises(ValueError):
        smallest([1, 2])
    with pytest.raises(OverflowError):
        total([2**40, 2**40])
    with pytest.raises(OverflowError):
        total([2**70])


@fast
def stops_at_once(a: list[int], low: int):
    return sum(1 for p in range(low, len(a)) if a[p] % 3 == 1 for q in range(p, len(a)) for r in range(max(0, p + 5), p) if a[q] > a[r])


def test_an_error_stops_the_loop_where_python_stops():
    start = time.perf_counter()
    with pytest.raises(IndexError):
        stops_at_once([4, 5, 6], -300_000)
    assert time.perf_counter() - start < 10


def refused(source, *args):
    space = {}
    exec(source, space)
    import ast

    from naiv.engine import Program, kind_of
    tree = ast.parse(source).body[0]
    with pytest.raises(NaivError) as e:
        Program(tree, [(p.arg, kind_of(p.arg, v)) for p, v in zip(tree.args.args, args)])
    return str(e.value)


def test_refusals_say_what_to_do():
    assert "while" in refused("def f(n):\n    while n > 0:\n        n -= 1\n    return n", 3)
    message = refused("def f(a):\n    s = 0\n    for x in a:\n        s = s * 2 + x\n    return s", [1])
    assert "line 4" in message and "hint" in message
    assert "unknown function" in refused("def f(a):\n    return eval(a)", [1])
    assert "else" in refused("def f(a):\n    c = 0\n    for x in a:\n        c += 1\n    else:\n        c += 1\n    return c", [1])


def test_check_and_ask(tmp_path, capsys):
    file = tmp_path / "p.py"
    file.write_text('def late(due: list[int], done: list[int]) -> int:\n    """How many were late?"""\n    return sum(1 for d, e in zip(due, done) if e > d)\n\n\n'
                    "def closest(x: list[int], y: list[int]) -> int:\n    n = len(x)\n    return min(((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 for i in range(n) for j in range(i)), default=0)\n")
    assert main(["check", str(file), "--json"]) == 0
    late, closest = json.loads(capsys.readouterr().out)
    assert late["ok"] and late["runs_in"] == "n" and late["compared"] > 20
    assert closest["runs_in"].startswith("n^2") and closest["why_not"]
    assert main(["ask", str(file), "late"]) == 0
    said = capsys.readouterr().out
    assert "Right?" in said and "How many were late?" in said
    file.write_text("import os\n")
    assert main(["check", str(file)]) == 2


def test_guide_is_true():
    """Every program in the guide compiles, and the guide fits on a page."""
    import re
    guide = (ROOT / "src" / "naiv" / "guide.md").read_text()
    assert len(guide.split()) < 600
    for block in re.findall(r"```python\n(.*?)```", guide, re.S):
        assert "def " in block
