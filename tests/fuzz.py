"""Random naive programs, each run by naiv and by Python on random data.

    python tests/fuzz.py [seconds] [seed]

Programs are made of the pieces naiv takes apart: ranges that depend on outer variables, equalities, inequalities, windows, abs, min,
max, products, recursive functions in both directions, and for loops that count, compare, collect and fill tables. Whenever Python has an answer, naiv must have the same one.
"""
import ast
import collections
import copy
import faulthandler
import inspect
import multiprocessing
import os
import queue
import random
import sys
import time

OPTIONS = os.environ.setdefault("NAIV_OPT", "-O0")

from wild import Wild, data  # noqa: E402

from naiv.core import NaivError  # noqa: E402
from naiv.engine import Fast  # noqa: E402
from naiv.reference import python  # noqa: E402

STEP = 1_000_003  # odd, so that both kinds of programs take turns


class Maker:
    def __init__(self, r):
        self.r = r

    def pick(self, *options):
        return self.r.choice(options)

    def index(self, v):
        return self.pick(v, v, v, v, f"{v}-1", f"{v}+1", f"n-1-{v}")

    def term(self, names):
        """Something about one variable or about the parameters."""
        v = self.r.choice(names)
        return self.pick(f"a[{v}]", f"a[{v}]", f"b[{v}]", v, f"a[{v}]*b[{v}]", f"a[{v}]+b[{v}]", f"a[{v}]-{v}", f"a[{self.index(v)}]", "k", "2", f"a[{v}]%3", f"b[{v}]//2")

    def condition(self, v, outer):
        """A condition that usually ties the inner variable v to an outer one."""
        o = self.r.choice(outer) if outer else v
        x, y = self.term([v]), self.term([o])
        op = self.pick("<", "<=", ">", ">=", "==", "==", "!=")
        return self.pick(
            f"{x} {op} {y}", f"{x} {op} {y}", f"{x} {op} {y}", f"{y} {op} {x}", f"abs({x} - {y}) {self.pick('<=', '<', '>', '==')} k", f"{x} + {y} {op} k",
            f"({x} + {y}) % 3 == {self.pick('0', '1')}", f"{v} != {o}", f"{y} - k <= {x} < {y}", f"({x} < {y} or {self.term([v])} == k)", f"not {x} < {y}",
            f"max({x}, {y}) {op} k", f"2*{x} {op} {y}", f"{x} {op} k", f"a[{v}] < a[{o}] < b[{v}]", f"{v} - {o} {op} k")

    def ranges(self, v, outer):
        o = self.r.choice(outer) if outer else None
        options = ["range(n)", "range(n)", "range(len(a))", "range(1, n)", "range(k, n)", "range(n-1, -1, -1)", "range(0, n, 2)"]
        if o:
            options += [f"range({o})"] * 4 + [f"range({o}+1, n)"] * 3 + [f"range(max(0, {o}-k), {o})", f"range(max(0, {o}-k), {o}+1)", f"range({o}, min(n, {o}+k))", f"range({o}+1)"]
        return self.r.choice(options)

    def value(self, v, outer):
        o = self.r.choice(outer) if outer else v
        x, y = self.term([v]), self.term([o])
        return self.pick("1", "1", x, x, f"{x} + {y}", f"{x} - {y}", f"{x} * {y}", f"abs({x} - {y})", f"max({x}, {y})", f"min({x}, {y})", f"({x} - {y})**2", f"{x} * {y} + {self.term([v])}",
                         f"({x} if {self.term([v])} < {y} else {y})", f"a[{o}-{v}]" if outer else x, f"b[{v}]*a[{o}-{v}]" if outer else x)

    def reduction(self, outer, depth=0, call=None):
        kind = self.pick("sum", "sum", "sum", "min", "max", "any", "all")
        loops, names, tests = [], [], []
        many = 1 if depth or call else self.pick(1, 1, 1, 2, 2, 3) if outer else self.pick(2, 2, 3)
        for v in ["p", "q", "r"][:many] if not depth else ["s"]:
            loops.append(f"for {v} in {self.ranges(v, outer + names)}")
            before = outer + names
            names.append(v)
            for _ in range(self.pick(0, 1, 1, 2, 2, 3) if many < 3 else self.pick(0, 1, 1)):
                tests.append((len(loops) - 1, self.condition(v, before)))
        v = names[-1]
        body = self.value(v, outer + names[:-1])
        if call:
            body = self.pick(f"{call}({v})", f"{call}({v}) + {body}", f"{call}({v}) + {self.term([v])}", f"{call}({v}) + (a[{outer[0]}] - b[{v}])**2", f"{call}({v}) + k*({outer[0]} - {v})")
        elif not depth and self.r.random() < 0.15:
            body = self.reduction([v, *outer][:2], 1)
        if kind in ("any", "all"):
            body = self.condition(v, outer + names[:-1])
        text = ""
        for i, l in enumerate(loops):
            text += " " + l + "".join(f" if {t}" for j, t in tests if j == i)
        if kind in ("min", "max"):
            return f"{kind}(({body}{text}), default={self.pick('0', '-1', '7')})"
        return f"{kind}({body}{text})"

    def statements(self):
        """A program made of for loops that count, compare, collect and fill tables."""
        tab, out, r = "    ", [], self.r
        shape = self.pick("pairs", "pairs", "each", "table", "histogram", "find", "triple", "steps")
        i, j = self.ranges("i", []), self.ranges("j", ["i"])
        test, more = self.condition("j", ["i"]), self.condition("j", ["i"])
        guard = self.pick("", f"if {self.condition('i', [])}:", f"if {self.condition('i', [])}: continue")
        if shape == "pairs":
            start = self.pick("0", "0", "a[0] if n else 0", "k")
            step = self.pick(f"x += {self.value('j', ['i'])}", f"x -= {self.value('j', ['i'])}", f"x = max(x, {self.value('j', ['i'])})", f"x = min({self.value('j', ['i'])}, x)",
                             f"v = {self.value('j', ['i'])}\n@if v > x:\n@    x = v", "x = x + 1")
            out = [f"x = {start}", f"for i in {i}:"]
            deep = 2
            if guard:
                out.append(tab + guard)
                deep += guard.endswith(":")
            pad = tab * (deep - 1)
            out += [f"{pad}for j in {j}:", f"{pad}    if {test}:"]
            if r.random() < 0.3:
                out += [f"{pad}        continue", f"{pad}    if {more}:"]
            out += [f"{pad}        " + step.replace("@", f"{pad}        ".replace("    ", "    ")), "return x"]
            out = [line for o in out for line in o.split("\n")]
        elif shape == "each":
            out = ["out = []", f"for i in {self.pick('range(n)', 'range(n-1, -1, -1)', 'range(1, n)')}:", "    c = 0", f"    for j in {j}:", f"        if {test}:", f"            c {self.pick('+= 1', '+= a[j]', '= max(c, b[j])')}",
                   f"    out.append({self.pick('c', 'c + a[i]', 'c - i')})", self.pick("return out", "return sum(out)", "return max(out, default=0)")]
        elif shape == "table":
            j = self.pick("range(i)", "range(i)", "range(max(0, i-k), i)", "range(i-1, -1, -1)")
            step = self.pick("t[i] = max(t[i], t[j] + 1)", "t[i] = max(t[i], t[j] + b[j])", "t[i] = min(t[i], t[j] + (a[i] - b[j])**2)", "t[i] += t[j]", "t[i] = max(t[i], t[j] + a[i]*b[j])")
            first = self.pick("t = [1] * n", "t = [a[x] for x in range(n)]", "t = [k] * n", "t = [0] * (n + 1)\nt[0] = k")
            if self.r.random() < 0.3:
                out = [*first.split("\n"), f"for i in range({self.pick('1', '0')}, n):", f"    t[i] = {self.pick('min', 'max')}((t[j] + {self.value('j', ['i'])} for j in {j} if {test}), default=b[i])", "return t"]
            else:
                out = [*first.split("\n"), f"for i in range({self.pick('1', '0')}, n):", f"    for j in {j}:", f"        if {test}:", f"            {step}", self.pick("return t", "return sum(t)", "return max(t, default=0)")]
        elif shape == "histogram":
            out = ["h = [0] * (2 * n + 3)", f"for i in {i}:", f"    for j in {j}:", f"        if {test}:", f"            h[{self.pick('i + j', 'abs(a[i] - a[j]) % (n + 1)', 'j', '(i + j) % 5', 'a[j] % 3')}] += {self.pick('1', 'a[i]*b[j]', 'b[j]')}", "return h"]
        elif shape == "find":
            value = self.pick("True", "False")
            other = "False" if value == "True" else "True"
            if self.r.random() < 0.5:
                out = [f"for i in {i}:", f"    for j in {j}:", f"        if {test}:", f"            return {value}", f"return {other}"]
            else:
                out = [f"ok = {other}", f"for i in {i}:", f"    for j in {j}:", f"        if {test} and {more}:", f"            ok = {value}", "            break", "return ok"]
        elif shape == "triple":
            out = ["x = 0", "for i in range(n):", f"    for j in {self.pick('range(i)', 'range(i+1, n)')}:", f"        for q in {self.pick('range(j)', 'range(j+1, n)', 'range(i)')}:",
                   f"            if {test} and {self.condition('q', ['j'])}:", f"                x += {self.pick('1', 'a[i]', 'a[i]*b[q]', 'b[j]')}", "return x"]
        else:
            out = ["x = 0", "y = 0", f"for i in {i}:", f"    s = sum(a[{self.pick('i', '0', 'max(0, i-k)')}:{self.pick('i+1', 'n', 'i+k')}])", f"    x = max(x, s)", f"    y += {self.pick('s', 's*b[i]', '1')}", "return x, y"]
        return "def f(a, b, k):\n    n = len(a)\n" + "".join(f"    {line}\n" for line in out)

    def program(self):
        if self.r.random() < 0.35:
            return self.statements()
        head = "def f(a, b, k):\n    n = len(a)\n"
        if self.r.random() < 0.15:  # leave early, and then compute something that would have failed
            early = self.pick("if n == 0:", "if not any(x > 0 for x in a):", "if k == 0:", "if n < 3:")
            made = self.pick("m = max(a)", "m = sum(a) // k", "m = min(x for x in b if x != a[0])", "m = a[2]", "m = [n // k for x in range(n // k)][0]", "m = sum(x for x in a if x > 0)")
            return head + f"    {early}\n        return -1\n    {made}\n    return m + {self.reduction([]).replace('k', self.pick('m', 'k', 'k'))}\n"
        shape = self.pick("list", "list", "whole", "whole", "up", "up", "down", "table", "special")
        if shape == "special":
            inside = self.pick("0 <= i-p < n", "p <= i if i-p < n", "0 <= p-i", "p+i < n", "i-p >= 0 if i-p < len(b)", "0 <= i-p < n if a[p] > k", "0 <= i-p < n if b[i-p] != k")
            other = "b[p-i]" if "p-i" in inside else "b[p+i]" if "p+i" in inside else "b[i-p]"
            line = f"{self.pick('min', 'max')}(({self.pick('a[p]*b[i]', 'p*a[i]', '(a[p]-b[i])**2', '(p-i)**2*k')} + {self.pick('b[p]', 'p', 'a[p]*b[p]', '0')} for p in {self.ranges('p', ['i'])}), default=5)"
            back = self.pick("range(n)", "range(n-1, -1, -1)", "reversed(range(n))", "range(2*n-1)")
            if "2*n" in back:
                return head + f"    return [sum({self.pick('a[p]', 'a[p]*k', 'a[p]*p')}*{other} for p in range(n) if {inside}) for i in {back}]\n"
            return head + f"    return [{self.pick(line, f'sum(a[p]*{other} for p in range(n) if {inside})')} for i in {back}]\n"
        if shape == "list":
            return head + f"    return [{self.reduction(['i'])} for i in range(n)]\n"
        if shape == "whole":
            return head + f"    return {self.reduction([])}\n"
        if shape == "table":
            inner = f"g(x-1, y) + g(x, y-1) + {self.term(['x', 'y'])}" if self.r.random() < 0.5 else f"max((g(x-1, q) + {self.value('q', ['y'])} for q in range(y)), default=0)"
            return head + f"    def g(x, y):\n        if x <= 0 or y <= 0:\n            return {self.pick('0', 'x', 'y+1')}\n        return {inner}\n    return [g(n-1, i) for i in range(n)]\n"
        extra = self.pick("", " + a[x]", " + b[x]*k", " + 1")
        if shape == "up":
            r = self.reduction(["x"], 0, "g").replace(f"range({'x'}+1, n)", "range(x)").replace("range(n-1, -1, -1)", "range(x)").replace("range(n)", "range(x)").replace("range(len(a))", "range(x)")
            r = r.replace("range(1, n)", "range(1, x)").replace("range(k, n)", "range(k, x)").replace("range(0, n, 2)", "range(0, x, 2)").replace("range(x+1)", "range(x)").replace("range(max(0, x-k), x+1)", "range(max(0, x-k), x)").replace("range(x, min(n, x+k))", "range(x)")
        else:
            r = self.reduction(["x"], 0, "g")
            for old in ("range(n-1, -1, -1)", "range(n)", "range(len(a))", "range(1, n)", "range(k, n)", "range(0, n, 2)", "range(x+1)", "range(x)", "range(max(0, x-k), x+1)", "range(max(0, x-k), x)"):
                r = r.replace(old, "range(x+1, n)")
            r = r.replace("range(x, min(n, x+k))", "range(x+1, min(n, x+k))")
        if r.startswith(("any", "all")):
            r = f"(1 if {r} else 0)"
        return head + f"    def g(x):\n        return {r}{extra}\n    return [g(i) for i in range(n)]\n"


def source_of(seed):
    return (Wild if seed % 2 else Maker)(random.Random(seed)).program()


def same(got, want):
    if isinstance(want, (list, tuple)):
        return isinstance(got, (list, tuple)) and len(got) == len(want) and all(map(same, got, want))
    if isinstance(got, float) or isinstance(want, float):
        if isinstance(got, str) or isinstance(want, str):
            return False
        return got == want or got != got and want != want or abs(got - want) <= 1e-9 * max(abs(got), abs(want), 1e-3)
    return got == want and isinstance(got, str) == isinstance(want, str)


def truths(got, want):
    """Do True and False come back as such, and not as 1 and 0? They may not where a program mixes them with numbers."""
    if isinstance(want, (list, tuple)):
        return all(map(truths, got, want))
    return isinstance(got, bool) == isinstance(want, bool)


WHO = ["naiv", "naiv, after an error", "Python"]
ERRORS = IndexError, ValueError, ZeroDivisionError, RecursionError, OverflowError


def one(seed, runs=12, mark=lambda who: None, wild=None):
    """(verdict, how, program, inputs, naiv's answer, Python's answer). Odd seeds make programs of the wild kind."""
    # On small data naiv would hardly ever start its faster ways, nor give up on one. Most programs are told to start at once, or soon, and many
    # to give up after a few steps.
    os.environ["NAIV_OPT"] = f"{OPTIONS} -DPATIENCE={(0, 0, 0.3, 1)[seed // 2 % 4]} -DALLOWANCE={(1, 0.01, 0.003, 0.05)[seed // 8 % 4]}"
    try:
        return compared(seed, runs, mark, wild)
    finally:
        os.environ["NAIV_OPT"] = OPTIONS


def compared(seed, runs, mark, wild):
    r = random.Random(seed)
    wild = seed % 2 == 1 if wild is None else wild
    text = Wild(r).program() if wild else Maker(r).program()
    space = {}
    exec(text, space)
    tree = next(s for s in ast.parse(text).body if isinstance(s, ast.FunctionDef) and s.name == "f")
    for s in ast.parse(text).body:
        if isinstance(s, ast.FunctionDef):
            space[s.name]._naiv_tree = s
    f = Fast.__new__(Fast)
    f.function, f.naive, f.programs, f.tree, f.signature = space["f"], False, {}, tree, inspect.signature(space["f"])
    right = python(f)
    slow, lenient, refused, blurred = 0, False, None, False
    how = set()
    for _ in range(runs):
        if wild:
            args = data(r)
        else:
            n, top = r.choice([0, 1, 2, 3, 5, 8, 12]), r.choice([2, 4, 10, 10, 10**6])
            args = [r.randrange(-top, top) for _ in range(n)], [r.randrange(-top, top) for _ in range(n)], r.randrange(0, 5)
        mark("Python")
        try:
            want = right(*copy.deepcopy(args))
        except (*ERRORS, NameError, TypeError) as e:
            want = type(e)
        mark("naiv, after an error" if isinstance(want, type) else "naiv")
        try:
            got = f(*args)
        except NaivError as e:  # a program may be refused for some inputs only, such as a nan
            refused = str(e).replace("\n", " ")[:110]
            continue
        except OverflowError:
            continue
        except ERRORS as e:
            got = type(e)
        except AssertionError as e:
            return "broken", str(e)[:1500], text, args, None, None
        p = f.program(*args)
        slow += getattr(p, "fallbacks", 0) > 0 and not isinstance(want, type)
        how |= {x["how"].split(" ")[0] + (" " + x["how"].split(" ")[1] if " " in x["how"] else "") for x in p.notes}
        if isinstance(want, type) and not isinstance(got, type):
            lenient = True  # Python stops with an error in a condition that naiv never had to look at
            continue
        if isinstance(want, type) and isinstance(got, type):
            continue
        if isinstance(got, type) or not same(got, want):
            return "WRONG", "; ".join(sorted(how)), text, args, got, want
        blurred |= not truths(got, want)
    if refused and not how:
        return "refused", refused, text, None, None, None
    return "right" + (" (fell back)" if slow else "") + (" (no error)" if lenient else "") + (" (True as 1)" if blurred else ""), "; ".join(sorted(how)) or "loop", text, None, None, None


def work(first, end, now, box):
    """Try programs until the time is up. One that takes 30 seconds ends this process, and `now` says which it was."""
    seed = first
    while time.time() < end:
        faulthandler.dump_traceback_later(30, exit=True, file=open(os.devnull, "w"))
        try:
            out = one(seed, mark=lambda who: setattr(now, "value", seed * len(WHO) + WHO.index(who)))
        except Exception as e:  # noqa: BLE001
            out = "crashed", f"{type(e).__name__}: {e}", source_of(seed), None, None, None
        faulthandler.cancel_dump_traceback_later()
        box.put((seed, *out))
        seed += STEP
    box.put(None)


def main():
    seconds, first = float(sys.argv[1]) if len(sys.argv) > 1 else 40, int(sys.argv[2]) if len(sys.argv) > 2 else 1
    cores, end, found, box = os.cpu_count() or 1, time.time() + seconds, [], multiprocessing.Queue()
    now = [multiprocessing.Value("q", 0) for _ in range(cores)]

    def start(k, seed):
        p = multiprocessing.Process(target=work, args=(seed, end, now[k], box))
        p.start()
        return p
    running = {k: start(k, first + k) for k in range(cores)}
    while running:
        try:
            x = box.get(timeout=1)
            if x is not None:
                found.append(x)
            continue
        except queue.Empty:
            pass
        for k, p in list(running.items()):
            if p.is_alive():
                continue
            del running[k]
            if p.exitcode:
                seed, who = divmod(now[k].value, len(WHO))
                # Python stopped with an error before it came to something that never ends, for example with a number like 2**62.
                verdict = ("stopped", "too slow after an error", "too slow in Python")[who]
                found.append((seed, verdict, f"exit code {p.exitcode}", source_of(seed), None, None, None))
                if time.time() < end:
                    running[k] = start(k, seed + STEP)
    print(len(found), "programs:", dict(collections.Counter(x[1] for x in found)))
    print("algorithms:", dict(collections.Counter(h for x in found if x[1].startswith("right") for h in x[2].split("; ")).most_common()))
    refused = [x for x in found if x[1] == "refused"]
    print(f"refused: {len(refused)};", collections.Counter(x[2].split(": ", 1)[-1][:60] for x in refused).most_common(12))
    bad = [x for x in found if x[1] in ("WRONG", "broken", "crashed", "stopped")]
    for x in sorted(bad, key=lambda x: (x[1] != "WRONG", len(x[3])))[:int(os.environ.get("SHOW", "5"))]:
        print(f"\n--- seed {x[0]}: {x[1]} ({x[2]})\n{x[3]}  inputs {x[4]}\n  naiv   {x[5]}\n  Python {x[6]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
