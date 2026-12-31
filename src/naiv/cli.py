"""Command line: naiv check | ask | c | guide."""
from __future__ import annotations

import argparse
import ast
import json
import math
import random
import sys
from importlib.resources import files

from .ask import questions, spoken
from .core import NaivError
from .engine import load, written_type
from .front import Unread
from .reference import python


def sample(note, r, size):
    """A random argument for an annotation."""
    depth, inside = written_type(ast.unparse(note)) if note else (0, "")
    text = "list[" * depth + inside + "]" * depth
    top = r.choice([3, 10, 100, 10**6])
    one = {"int": lambda: r.randrange(-top, top), "float": lambda: r.choice([r.uniform(-top, top), float(r.randrange(-top, top))]), "bool": lambda: r.random() < 0.5,
           "str": lambda: "".join(r.choice("abc") for _ in range(size))}
    if text == "int":
        return r.randrange(0, r.choice([2, 5, 20]))
    if text in one:
        return one[text]()
    inner = text.removeprefix("list[").removesuffix("]") if text.startswith("list[") else None
    if inner in one:
        return [one[inner]() if inner != "str" else r.choice(["ant", "bee", "cat", "dog"]) for _ in range(size)]
    if inner in ("list[int]", "list[float]"):
        width = r.randrange(1, 4)
        return [[one[inner[5:-1]]() for _ in range(width)] for _ in range(size)]
    return None


def equal(x, y):
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(map(equal, x, y))
    if isinstance(x, float) or isinstance(y, float):
        return x == y or math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9) or x != x and y != y
    return x == y


def examine(f, cases=60, seed=0):
    """Compile one function, compare it with Python, and describe it."""
    out = {"function": f.tree.name, "line": f.tree.lineno}
    if problem := unusual(f):
        return out | {"ok": False, "problem": problem, "hint": "write the value out as numbers, texts and lists" if "only known" in problem else "annotate every parameter, for example a: list[int]"}
    r, right, compared, program = random.Random(seed), python(f), 0, None
    try:
        for k in range(cases):
            args = [sample(a.annotation, r, [0, 1, 2, 3, 5, 9, 14][k % 7]) for a in f.tree.args.args]
            try:
                want = right(*args)
            except Exception as e:  # noqa: BLE001  (the program's own error on a random input)
                want = e
            if isinstance(want, Exception):
                if k >= 14 or any(isinstance(a, list) and a for a in args):
                    program = program or f.program(*args)
                continue
            try:
                got = f(*args)
            except OverflowError:
                continue
            program = f.program(*args) if any(isinstance(a, list) and a for a in args) or program is None else program
            compared += 1
            if not equal(got, want):
                return out | {"ok": False, "problem": "naiv and Python disagree: please report this", "inputs": args, "naiv": got, "python": want}
    except NaivError as e:
        return out | {"ok": False, "problem": e.message, "line": e.line or out["line"], "hint": e.hint}
    except (IndexError, ValueError, ZeroDivisionError, RecursionError, MemoryError) as e:
        return out | {"ok": False, "problem": f"naiv stops with {type(e).__name__} where Python has an answer: please report this"}
    except AssertionError as e:
        return out | {"ok": False, "problem": f"naiv stops with an internal error, please report this: {str(e).splitlines()[0] if str(e) else 'no message'}"}
    return out | {"ok": True, "compared": compared} | (program.report() if program else {})


def unusual(f):
    """Why random arguments cannot be made up for a function, or None."""
    if f.tree.args.kwonlyargs or f.tree.args.vararg or f.tree.args.kwarg or f.tree.args.posonlyargs:
        return "only plain parameters are supported"
    if getattr(f.tree, "strange", False):
        return "a decorator that naiv does not know; only fast, cache and lru_cache can be above a function"
    for n in ast.walk(f.tree):
        value = f.function.__globals__.get(n.id) if isinstance(n, ast.Name) else None
        if isinstance(value, Unread):
            return f"the value of {n.id} (line {value.line}) is only known when the file runs, and naiv does not run it"
    missing = [a.arg for a in f.tree.args.args if sample(a.annotation, random.Random(0), 2) is None]
    return f"parameter {missing[0]} has no type that naiv knows" if missing else None


def check(args):
    found = [examine(f, args.cases) for f in load(args.file)]
    if args.json:
        print(json.dumps(found, indent=1))
    else:
        for x in found:
            if not x["ok"]:
                print(f"{x['function']} (line {x['line']}): {x['problem']}" + (f"\n    hint: {x['hint']}" if x.get("hint") else ""))
                continue
            print(f"{x['function']}: {x['as_written']} -> {x['runs_in']}" + ("" if x["compared"] else "   (no random input gave an answer to compare)"))
            for s in x["steps"]:
                print(f"    {s}")
            for w in x["why_not"]:
                print(f"    stays a loop: {w}")
        same = sum(x.get("compared", 0) for x in found)
        print(f"\n{sum(x['ok'] for x in found)} of {len(found)} functions compiled; {same:,} answers compared with Python, {sum('disagree' in x.get('problem', '') for x in found)} different")
    return 0 if all(x["ok"] for x in found) else 1


def ask(args):
    out = []
    for f in load(args.file):
        if args.function not in (None, f.tree.name):
            continue
        if problem := unusual(f):
            print(f"{f.tree.name}: {problem}", file=sys.stderr)
            return 1
        asked, settled, tried, answered = questions(f, args.most)
        out.append({"function": f.tree.name, "means": ast.get_docstring(f.tree) or "", "questions": [{"inputs": a, "answer": b, "settles": c} for a, b, c in asked],
                    "variants": tried, "told_apart": settled})
        if not args.json:
            print(f"{f.tree.name}" + (f": {out[-1]['means'].splitlines()[0]}" if out[-1]["means"] else ""))
            for a, b, _ in asked:
                print(f"    {spoken(f, a)}\n        the answer is {b!r}. Right?")
            if asked:
                rest = "" if settled == tried else " The others gave the same answers on every small input tried."
                print(f"    If so, {settled} of {tried} programs that differ in one small thing are ruled out.{rest}\n")
            elif not answered:
                print("    No question found: the program stopped with an error on every small input tried.\n")
            else:
                print("    No question found: no small input shows a difference between this program and similar ones.\n")
    if args.function and not out:
        print(f"naiv: no function called {args.function}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out, indent=1))
    return 0


def show_c(args):
    for f in load(args.file):
        if f.tree.name == args.function:
            if problem := unusual(f):
                print(f"{f.tree.name}: {problem}", file=sys.stderr)
                return 1
            r = random.Random(1)
            print(f.program(*[sample(a.annotation, r, 5) for a in f.tree.args.args]).source)
            return 0
    print(f"naiv: no function called {args.function}", file=sys.stderr)
    return 2


def count(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main(argv=None):
    p = argparse.ArgumentParser(prog="naiv", description="Write the obvious program. naiv runs a faster algorithm.")
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("check", help="compile the functions of a file, compare them with Python, and say how their cost grows")
    c.add_argument("file")
    c.add_argument("--json", action="store_true", help="for programs and AI agents")
    c.add_argument("--cases", type=count, default=60, help="random inputs per function (default 60)")
    c.set_defaults(do=check)
    q = sub.add_parser("ask", help="ask a few small questions that show whether a program says what was meant")
    q.add_argument("file")
    q.add_argument("function", nargs="?")
    q.add_argument("--most", type=count, default=5, help="questions per function (default 5)")
    q.add_argument("--json", action="store_true", help="for programs and AI agents")
    q.set_defaults(do=ask)
    s = sub.add_parser("c", help="print the C that one function becomes")
    s.add_argument("file")
    s.add_argument("function")
    s.set_defaults(do=show_c)
    g = sub.add_parser("guide", help="print the one-page guide for people and AI agents who write naiv programs")
    g.set_defaults(do=lambda _: print(files(__package__).joinpath("guide.md").read_text()) or 0)
    args = p.parse_args(argv)
    try:
        return args.do(args)
    except NaivError as e:
        print(f"naiv: {e}", file=sys.stderr)
        return 2
    except BrokenPipeError:  # the reader has seen enough
        sys.stderr.close()
        return 0
    except (OSError, SyntaxError, UnicodeDecodeError) as e:
        print(f"naiv: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
