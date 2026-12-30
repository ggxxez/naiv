"""Random programs that look like what people write: statements of every kind, mixed types, helper functions, awkward names and data.

naiv may refuse such a program with a message, but it may never give another answer than Python.
"""
from __future__ import annotations

import random

INT, FLOAT, BOOL, TEXT = "int", "float", "bool", "text"
NAMES = {INT: ["c", "t1", "best", "long", "total", "error", "low", "i_1"], FLOAT: ["f", "double", "mean", "t2", "s1"], BOOL: ["ok", "found", "register"], TEXT: ["word", "case"]}


class Wild:
    """Writes one program. `vars` maps the names in scope to their types: int, float, bool, text, or [type] for a list."""

    def __init__(self, r: random.Random):
        self.r, self.lines, self.count = r, [], 0
        self.vars = {"a": [INT], "b": [INT], "x": [FLOAT], "w": [TEXT], "s": TEXT, "k": INT, "d": FLOAT, "n": INT}
        self.index = ["0", "-1"]  # expressions that are often a valid index
        self.locked = set()  # names that a loop is changing, so that reading them is mostly refused
        self.helpers = {}  # name -> (argument types, type)

    def pick(self, *options):
        return self.r.choice(options)

    def chance(self, p):
        return self.r.random() < p

    def named(self, kind):
        return [n for n, t in self.vars.items() if t == kind and (n not in self.locked or self.chance(0.03))]

    def fresh(self, kind):
        self.count += 1
        base = self.pick(*NAMES[kind]) if isinstance(kind, str) else self.pick("t", "out", "row", "free")
        return base if base not in self.vars and self.chance(0.7) else f"{base}{self.count}"

    # --- expressions --------------------------------------------------------------------------------------------------

    def at(self):
        i = self.pick(*self.index)
        return i if self.chance(0.75) else f"{i} {self.pick('+ 1', '- 1', '- k', '+ k', '- n')}"

    def expr(self, t, deep=2):
        return getattr(self, "expr_" + t)(deep)

    def number(self, deep):
        return self.expr(self.pick(INT, INT, FLOAT), deep)

    def leaf(self, t):
        out = [*self.named(t)] * 2
        for name in self.named([t]):
            if t != TEXT or name != "s":
                out += [f"{name}[{self.at()}]"] * 2
        if t == TEXT:
            out += ["'ant'", "'b'", "'c'"]
        elif t == INT:
            out += [str(self.r.randrange(-3, 9)), *(i for i in self.index if i != "-1"), "LIMIT", "len(a)" if "a" in self.vars else "2"]
        elif t == FLOAT:
            out += ["0.5", "2.0", "RATE", "-1.25"]
        else:
            out += ["True", "False"]
        return self.r.choice(out)

    def expr_int(self, deep):
        if deep <= 0 or self.chance(0.35):
            return self.leaf(INT)
        e = self.expr_int
        return self.pick(
            lambda: f"({e(deep - 1)} {self.pick('+', '-', '*')} {e(deep - 1)})", lambda: f"({e(deep - 1)} {self.pick('+', '-')} {e(deep - 1)})",
            lambda: f"{e(deep - 1)} {self.pick('%', '//')} {self.pick('3', '7', 'k', '(k + 1)', '-4')}", lambda: f"abs({e(deep - 1)} - {e(deep - 1)})",
            lambda: f"{self.pick('min', 'max')}({e(deep - 1)}, {e(deep - 1)})", lambda: f"({e(deep - 1)} if {self.expr_bool(deep - 1)} else {e(deep - 1)})",
            lambda: f"({e(deep - 1)} {self.pick('or', 'and')} {e(deep - 1)})", lambda: f"({self.expr_bool(deep - 1)}) * {e(deep - 1)}", lambda: f"({e(deep - 1)})**2",
            lambda: f"int({self.expr_bool(deep - 1)})", lambda: self.reduction(INT, deep), lambda: self.reduction(INT, deep), lambda: self.called(INT, deep))()

    def expr_float(self, deep):
        if deep <= 0 or self.chance(0.35):
            return self.leaf(FLOAT)
        e = self.expr_float
        return self.pick(
            lambda: f"({e(deep - 1)} {self.pick('+', '-', '*')} {self.number(deep - 1)})", lambda: f"({self.number(deep - 1)}) / {self.pick('2', 'k', '(k or 1)', '0.5', 'max(n, 1)', '(1 + n)')}",
            lambda: f"abs({e(deep - 1)})", lambda: f"{self.pick('min', 'max')}({e(deep - 1)}, {self.number(deep - 1)})", lambda: f"({e(deep - 1)} if {self.expr_bool(deep - 1)} else {e(deep - 1)})",
            lambda: f"({e(deep - 1)} or {e(deep - 1)})", lambda: f"({self.leaf(FLOAT)})**{self.pick('2', '3')}", lambda: self.reduction(FLOAT, deep), lambda: self.reduction(FLOAT, deep),
            lambda: self.called(FLOAT, deep))()

    def expr_text(self, deep):
        if deep <= 0 or self.chance(0.7):
            return self.leaf(TEXT)
        return f"({self.leaf(TEXT)} if {self.expr_bool(deep - 1)} else {self.leaf(TEXT)})"

    def expr_bool(self, deep):
        if deep <= 0 or self.chance(0.55):
            t = self.pick(INT, INT, INT, FLOAT, TEXT)
            op = self.pick("<", "<=", ">", ">=", "==", "!=", "==")
            left, right = (self.leaf(t), self.leaf(t)) if deep <= 0 else (self.expr(t, deep - 1), self.expr(t, deep - 1))
            return self.pick(f"{left} {op} {right}", f"{left} {op} {right}", f"{left} {op} {right}", self.pick(*(self.named(BOOL) or [f"{left} {op} {right}"])))
        e = self.expr_bool
        return self.pick(
            lambda: f"({e(deep - 1)} {self.pick('and', 'or')} {e(deep - 1)})", lambda: f"not ({e(deep - 1)})", lambda: f"{self.leaf(INT)} <= {self.leaf(INT)} < {self.leaf(INT)}",
            lambda: f"{self.expr_int(deep - 1)} {self.pick('in', 'not in')} {self.items(INT)}", lambda: f"{self.leaf(TEXT)} {self.pick('in', 'not in')} w", lambda: self.reduction(BOOL, deep),
            lambda: f"({e(deep - 1)}) {self.pick('==', '!=')} ({e(deep - 1)})", lambda: self.expr_int(deep - 1))()

    def items(self, t):
        """Something with items of a type."""
        name = self.pick(*self.named([t]))
        return self.pick(name, name, name, f"{name}[{self.pick(*self.index)}:]", f"{name}[:{self.pick(*self.index)}]", f"{name}[{self.pick('1:', ':-1', '::-1', 'k:', '-2:', ':3')}]")

    def header(self, deep=0):
        """(what follows `for`, the types of its names, which of them are positions)."""
        self.count += 1
        i, v = self.pick("i", "j", "q", "day") + (str(self.count) if self.chance(0.6) else ""), self.pick("v", "u", "item") + str(self.count)
        inner = [x for x in self.index if x not in ("0", "-1")]
        near = self.pick(*inner) if inner else "k"
        form = self.r.randrange(12)
        if form < 5:
            span = self.pick("n", "len(a)", "0, n", "1, n", f"{near} + 1, n", f"{near}", f"{near}, n", "n - 1, -1, -1", "0, n, 2", "1, n - 1", f"max(0, {near} - k), {near}", "n - 1", f"{near} - 1, -1, -1", f"{near}, min(n, {near} + 3)")
            return f"{i} in range({span})", {i: INT}, [i]
        t = self.pick(INT, INT, FLOAT, TEXT)
        if form < 7:
            return f"{v} in {self.items(t)}", {v: t}, []
        if form == 7:
            return f"{i}, {v} in enumerate({self.items(t)}{self.pick('', '', ', 1', ', start=1')})", {i: INT, v: t}, [i]
        if form == 8:
            u, z = self.pick(INT, FLOAT), self.pick(INT, TEXT)
            return f"{v}, {v}b in zip({self.items(u)}, {self.pick(self.items(z), f'reversed({self.pick(*self.named([z]))})')})", {v: u, v + "b": z}, []
        if form == 9:
            return f"{v} in reversed({self.pick(*self.named([t]))})", {v: t}, []
        if form == 10:
            return f"{i}, {v} in enumerate({self.pick(f'reversed({self.pick(*self.named([t]))})', self.items(t))})", {i: INT, v: t}, [i]
        return f"{i} in reversed(range({self.pick('n', '1, n', '0, n, 3')}))", {i: INT}, [i]

    def within(self, types, index, write):
        """Write something in the scope of loop variables."""
        saved, places = dict(self.vars), list(self.index)
        self.vars |= types
        self.index = [x for x in self.index if x not in types] + index * 2
        try:
            return write()
        finally:
            self.vars, self.index = saved, places

    def reduction(self, t, deep):
        head, types, index = self.header()
        kind = self.pick("any", "all") if t == BOOL else self.pick("sum", "sum", "min", "max", "count") if t == INT else self.pick("sum", "min", "max")

        def inside():
            test = f" if {self.expr_bool(deep - 1)}" if self.chance(0.7) else ""
            more = ""
            if self.chance(0.35):
                again, types2, index2 = self.header()
                more = f" for {again}"
                return self.within(types2, index2, lambda: (self.value(kind, t, deep), test + more + (f" if {self.expr_bool(deep - 1)}" if self.chance(0.6) else "")))
            return self.value(kind, t, deep), test
        value, rest = self.within(types, index, inside)
        if kind == "count":
            return f"sum(1 for {head}{rest})"
        return f"{kind}(({value} for {head}{rest}), default={'0' if t == INT else self.pick('0.0', '-1.5')})" if kind in ("min", "max") else f"{kind}({value} for {head}{rest})"

    def value(self, kind, t, deep):
        return "1" if kind == "count" else self.expr(t, deep - 1)

    def called(self, t, deep):
        fits = [(n, args) for n, (args, u) in self.helpers.items() if u == t]
        if not fits:
            return self.leaf(t)
        name, args = self.r.choice(fits)
        return f"{name}({', '.join(self.pick(*self.named(x)) if isinstance(x, list) else self.expr(x, deep - 1) for x in args)})"

    # --- statements ---------------------------------------------------------------------------------------------------

    def put(self, pad, text):
        self.lines.append("    " * pad + text)

    def program(self):
        self.put(0, "LIMIT = 4")
        self.put(0, "RATE = 0.75")
        self.put(0, "t1 = 100")  # a name the function may also use for itself
        if self.chance(0.3):
            self.helper()
        self.put(0, "")
        self.put(0, "")
        self.put(0, "def f(a: list[int], b: list[int], x: list[float], w: list[str], s: str, k: int, d: float):")
        self.put(1, "n = len(a)")
        if self.chance(0.2):
            self.nested()
        if self.chance(0.15):
            self.put(1, f"if {self.expr_bool(1)}:")
            self.early = self.pick(INT, FLOAT, BOOL)
            self.put(2, f"return {self.expr(self.early, 1)}")
        else:
            self.early = None
        for _ in range(self.r.randrange(1, 4)):
            self.pick(self.plain, self.loop, self.loop, self.loop, self.make_list, self.branch)()
        self.finish()
        return "\n".join(self.lines) + "\n"

    def helper(self):
        """A function of the module."""
        kind = self.pick(INT, FLOAT)
        self.put(0, "")
        self.put(0, "")
        self.put(0, "def helper(p, z):")
        saved, self.vars = self.vars, {"p": kind, "z": INT}
        index, self.index = self.index, ["0"]
        if self.chance(0.5):
            self.put(1, f"if {self.leaf(INT)} {self.pick('<', '==', '>=')} {self.leaf(INT)}:")
            self.put(2, f"return {self.leaf(kind)}")
        body = self.pick(f"p + {self.leaf(INT)}", f"max(p, {self.leaf(kind)})", f"p if z > {self.leaf(INT)} else {self.leaf(kind)}", "p * z", "p - LIMIT")
        self.put(1, f"return {body}")
        self.vars, self.index = saved, index
        self.helpers["helper"] = [kind, INT], kind

    def nested(self):
        """A function inside the function, sometimes one that calls itself."""
        if self.chance(0.5):
            test = self.pick("m <= 0", "m == 0", "m < 1")
            step = self.pick("again(m - 1) + a[m - 1]", "max(again(m - 1), a[m - 1])", "max((again(p) + 1 for p in range(m) if a[p] < b[p]), default=0)", "again(m - 1) + again(m - 2)" if test != "m == 0" else "again(m - 1) + k",
                             "min((again(p) + abs(a[p] - a[m - 1]) for p in range(m)), default=0)", "again(m // 2) + 1")
            self.lines += ["    def again(m):", f"        if {test}:", f"            return {self.pick('0', '1', 'k')}", f"        return {step}"]
            self.helpers["again"] = [INT], INT
        else:
            self.lines += ["    def gap(p, q):", f"        return {self.pick('abs(a[p] - b[q])', 'a[p] * a[q]', '(p - q) * k', 'a[p] if p < q else b[q]')}"]
            self.helpers["gap"] = [INT, INT], INT

    def plain(self, pad=1):
        t = self.pick(INT, INT, FLOAT, BOOL, TEXT)
        name = self.fresh(t)
        self.put(pad, f"{name} = {self.expr(t, 2)}")
        self.vars[name] = t
        if t in (INT, FLOAT) and self.chance(0.3):
            self.put(pad, f"{name} {self.pick('+=', '-=', '*=')} {self.expr(t, 1)}")

    def make_list(self):
        t = self.pick(INT, INT, FLOAT)
        name = self.fresh([t])
        head, types, index = self.header()
        value = self.within(types, index, lambda: self.expr(t, 2))
        same = self.pick(*self.named([t]))
        self.put(1, f"{name} = " + self.pick(f"[{value} for {head}]", f"[{value} for {head}]", f"sorted({same})", f"list({same})", f"{same}[::-1]", f"[{self.leaf(t)}] * n", f"[{self.leaf(t)}, {self.leaf(t)}, {self.leaf(t)}]", f"{same}[1:]"))
        self.vars[name] = [t]
        if self.chance(0.15):
            self.put(1, f"{name}[{self.pick('0', '-1', 'k')}] = {self.expr(t, 1)}")
        if self.chance(0.1):
            self.put(1, f"{name}.sort()")

    def branch(self, pad=1):
        t = self.pick(INT, FLOAT)
        name = self.pick(*[n for n in self.named(t) if n not in ("n", "k", "d")] or [self.fresh(t)])
        if name not in self.vars:
            self.put(pad, f"{name} = {self.leaf(t)}")
            self.vars[name] = t
        self.put(pad, f"if {self.expr_bool(1)}:")
        self.put(pad + 1, f"{name} {self.pick('=', '+=')} {self.expr(t, 1)}")
        for _ in range(self.r.randrange(0, 3)):
            self.put(pad, f"{self.pick('elif', 'if')} {self.expr_bool(1)}:")
            self.put(pad + 1, f"{name} {self.pick('=', '+=', '-=')} {self.expr(t, 1)}")
        if self.chance(0.4):
            self.put(pad, "else:")
            self.put(pad + 1, f"{name} = {self.expr(t, 1)}")

    def loop(self):
        """Some accumulators, and a loop that feeds them."""
        feeds = []
        for _ in range(self.r.randrange(1, 4)):
            kind = self.pick("sum", "sum", "sum", "extreme", "extreme", "flag", "table", "histogram", "append", "running")
            t = self.pick(INT, INT, FLOAT)
            if kind == "flag":
                name, start = self.fresh(BOOL), self.pick("True", "False")
                self.put(1, f"{name} = {start}")
                self.vars[name] = BOOL
            elif kind in ("table", "histogram"):
                name, start = self.fresh([t]), None
                self.put(1, f"{name} = " + self.pick(f"[{self.leaf(t)}] * n", f"[{self.leaf(t)}] * (n + 1)", f"[{self.pick('0', '1') if t == INT else '0.0'}] * n"))
                self.vars[name] = [t]
            elif kind in ("append", "running"):
                name, start = self.fresh([t]), None
                self.put(1, f"{name} = [{self.leaf(t) if kind == 'running' else ''}]")
                self.vars[name] = [t]
            else:
                name, start = self.fresh(t), None
                self.put(1, f"{name} = {self.leaf(t) if self.chance(0.6) else '0' if t == INT else '0.0'}")
                self.vars[name] = t
            feeds.append((kind, t, name, start))
        self.locked |= {name for _, _, name, _ in feeds}
        self.one_loop(1, feeds, 0)
        self.locked.clear()

    def one_loop(self, pad, feeds, level):
        head, types, index = self.header()
        self.put(pad, f"for {head}:")

        def inside():
            left = list(feeds)
            temps = {}
            for _ in range(self.r.randrange(0, 3)):
                roll = self.r.random()
                if roll < 0.35:
                    t = self.pick(INT, INT, FLOAT, TEXT)
                    name = self.fresh(t)
                    if name in self.locked:
                        continue
                    if self.chance(0.3):
                        self.put(pad + 1, f"if {self.expr_bool(1)}:")
                        self.put(pad + 2, f"{name} = {self.expr(t, 1)}")
                        self.put(pad + 1, "else:")
                        self.put(pad + 2, f"{name} = {self.expr(t, 1)}")
                    else:
                        self.put(pad + 1, f"{name} = {self.expr(t, 1)}")
                    self.vars[name] = temps[name] = t
                elif roll < 0.65:
                    self.leave(pad + 1)
                elif left:
                    self.feed(pad + 1, *left[0], index)
                    if self.chance(0.7):
                        left.pop(0)
            if level < 2 and self.chance(0.45 if level == 0 else 0.15):
                part = [x for x in left if x[0] not in ("append", "running")] or left
                self.one_loop(pad + 1, part[:self.r.randrange(1, 3)], level + 1)
                left = [x for x in left if x not in part[:1]]
            for x in left:
                self.feed(pad + 1, *x, index)
                if self.chance(0.12):
                    self.leave(pad + 1)
            self.put(pad + 1, "pass")
        self.within(types, index, inside)

    def leave(self, pad):
        """continue, break or an early return, plain or deep inside other conditions."""
        what = self.pick("continue", "continue", "break", "break", "break")
        self.put(pad, f"if {self.expr_bool(1)}:")
        if self.chance(0.3):
            self.put(pad + 1, f"if {self.expr_bool(1)}:")
            self.put(pad + 2, what)
        else:
            self.put(pad + 1, what)
        if self.chance(0.3):
            self.put(pad, f"elif {self.expr_bool(1)}:")
            self.put(pad + 1, self.pick("continue", "break", "pass"))

    def feed(self, pad, kind, t, name, start, index):
        if self.chance(0.45) and kind not in ("append", "running"):
            self.put(pad, f"if {self.expr_bool(1)}:")
            pad += 1
        value = self.expr(t, 2)
        if kind == "sum":
            self.put(pad, self.pick(f"{name} += {value}", f"{name} += {value}", f"{name} -= {value}", f"{name} = {name} + {value}"))
        elif kind == "extreme":
            f = self.pick("min", "max")
            if self.chance(0.5):
                self.put(pad, f"{name} = {self.pick(f'{f}({name}, {value})', f'{f}({value}, {name})')}")
            else:
                self.put(pad, f"if {value} {self.pick('<', '>', '>=')} {name}:")
                self.put(pad + 1, f"{name} = {value}")
        elif kind == "flag":
            self.put(pad, f"{name} = {'False' if start == 'True' else 'True'}")
            if self.chance(0.4):
                self.put(pad, "break")
        elif kind == "append":
            self.put(pad, f"{name}.append({value})")
        elif kind == "running":
            self.put(pad, f"{name}.append({self.pick(f'{name}[-1] + {value}', f'max({name}[-1], {value})', value)})")
        elif kind == "histogram":
            at = self.pick(f"{self.leaf(INT)} % n", self.pick(*self.index), f"abs({self.leaf(INT)}) % 3")
            self.put(pad, self.pick(f"{name}[{at}] += {value}", f"{name}[{at}] = max({name}[{at}], {value})", f"{name}[{at}] = min({value}, {name}[{at}])"))
        else:
            i, j = (index or ["0"])[0], self.pick(*self.index)
            entry = f"{name}[{self.pick(i, i, self.index[-1])}]"
            other = f"{name}[{self.pick(j, j, f'{i} - 1', f'{i} - 2')}]"
            self.put(pad, self.pick(f"{entry} = max({entry}, {other} + {value})", f"{entry} = min({entry}, {other} + {value})", f"{entry} += {other}", f"{entry} = {other} + {value}", f"{entry} = {value}"))

    def finish(self):
        if self.early:
            self.put(1, f"return {self.expr(self.early, 2)}")
            return
        mine = [n for n in self.vars if n not in ("a", "b", "x", "w", "s", "k", "d", "n")]
        parts = [*mine[-4:], *(self.expr(self.pick(INT, FLOAT, BOOL, TEXT), 2) for _ in range(self.r.randrange(0 if mine else 1, 2)))]
        self.put(1, f"return {', '.join(parts)}")


def data(r: random.Random):
    """Arguments: mostly small and ordinary, now and then with infinities, nans or huge numbers."""
    n, top = r.choice([0, 1, 2, 3, 4, 6, 9]), r.choice([2, 4, 9, 9, 50])
    odd = r.random()

    def whole():
        return r.choice([2**62, -2**62, 2**63 - 1, -2**63, 2**53 + 1, 2**31]) if odd < 0.04 and r.random() < 0.3 else r.randrange(-top, top + 1)

    def real():
        if 0.04 < odd < 0.10 and r.random() < 0.25:
            return r.choice([float("inf"), float("-inf"), float("nan"), 1e308, -0.0, 5e-324])
        return r.choice([r.randrange(-top, top + 1) / 4, float(r.randrange(-top, top + 1)), r.uniform(-top, top)])
    x = [real() for _ in range(n)]
    if r.random() < 0.1:
        x = [r.randrange(-top, top) for _ in range(n)]  # whole numbers where floats are declared
    return ([whole() for _ in range(n)], [whole() for _ in range(n)], x, [r.choice(["ant", "b", "c", "bee"]) for _ in range(n)], "".join(r.choice("abc") for _ in range(n)), r.randrange(0, 4), real())
