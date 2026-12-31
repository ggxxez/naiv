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
        self.vars = {"a": [INT], "b": [INT], "x": [FLOAT], "w": [TEXT], "p": [BOOL], "s": TEXT, "k": INT, "d": FLOAT, "n": INT}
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
            lambda: f"max([{e(deep - 1)}, {e(deep - 1)}, {self.leaf(INT)}])", lambda: f"g[{self.at()}][{self.pick('0', '-1', 'k')}]", lambda: f"len({self.items(INT)})",
            lambda: f"sum(1 for row in g if row[0] {self.pick('<', '==')} {self.leaf(INT)})", lambda: f"sum(g[{self.at()}])",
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
            lambda: f"{self.expr_int(deep - 1)} {self.pick('in', 'not in')} ({self.leaf(INT)}, {self.leaf(INT)})", lambda: f"{self.leaf(TEXT)} in ('ant', 'b')",
            lambda: f"{self.pick('not a', 'not w', 'not b[1:] or a[0] > 1', 'a and b[0] == k')}", lambda: self.called(BOOL, deep), lambda: f"{self.pick('any', 'all', 'max', 'min')}(p)" if "p" in self.vars else "True",
            lambda: f"sum(1 for z in s if z in 'ab') > {self.leaf(INT)}", lambda: self.window(deep),
            lambda: f"({e(deep - 1)}) {self.pick('==', '!=')} ({e(deep - 1)})", lambda: self.expr_int(deep - 1))()

    def items(self, t):
        """Something with items of a type."""
        name = self.pick(*[n for n in self.named([t]) if n not in self.locked] or [{INT: "a", FLOAT: "x", TEXT: "w", BOOL: "p"}[t]])  # a loop over a list that it makes longer never ends
        return self.pick(name, name, name, f"{name}[{self.pick(*self.index)}:]", f"{name}[:{self.pick(*self.index)}]", f"{name}[{self.pick('1:', ':-1', '::-1', 'k:', '-2:', ':3')}]")

    def window(self, deep):
        """Brute force over stretches: a sum or a count over a[i:q] deep inside other loops."""
        inner = self.pick("sum(a[i0:q0])", "sum(1 for t0 in range(i0, q0) if a[t0] == a[p0])", "sum(b[i0:q0 + 1])", "sum(1 for t0 in range(i0, q0) if a[t0] > 0)", "max(a[i0:q0 + 1], default=0)", "sum(a[:q0])", "sum(a[q0:j0])")
        loop = self.pick("q0 in range(i0, j0)", "q0 in range(j0)", "q0 in range(n)", "q0 in range(3)")
        inner = inner.replace("p0", self.pick("q0", "i0", "0"))
        test = f"{self.pick('all', 'any')}({inner} {self.pick('>=', '<', '==')} {self.pick('0', '2', 'k')} for {loop})" if self.chance(0.6) else f"{self.pick('max', 'min')}(({inner} for {loop}), default=0) {self.pick('<', '==')} {self.pick('k', '3')}"
        return f"sum(1 for i0 in range(n) for j0 in range({self.pick('i0, n', 'n', 'i0')}) if {test}) {self.pick('>', '==')} {self.leaf(INT)}"

    def header(self, deep=0):
        """(what follows `for`, the types of its names, which of them are positions)."""
        self.count += 1
        i, v = self.pick("i", "j", "q", "day") + (str(self.count) if self.chance(0.6) else ""), self.pick("v", "u", "item") + str(self.count)
        inner = [x for x in self.index if x not in ("0", "-1")]
        near = self.pick(*inner) if inner else "k"
        form = self.r.randrange(13)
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
        if form == 12:
            step = self.pick("2", "3", "4")
            turn = self.pick(f"reversed(range({self.pick('0', '1')}, {self.pick('n', '9')}, {step}))", f"reversed(range({self.pick('n', '9')}, 0, -{step}))", f"range({self.pick('n', '9')}, 0, -{step})", f"range(1, n + 3, {step})")
            return f"{v}, {i} in zip({self.items(t)}, {turn})", {i: INT, v: t}, [i]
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
        self.put(0, "TABLE = [3, 1, 2]")
        if self.chance(0.3):
            self.helper()
        if self.chance(0.3):
            self.recipe()
        self.put(0, "")
        self.put(0, "")
        self.put(0, "def f(a: list[int], b: list[int], x: list[float], w: list[str], s: str, k: int, d: float, p: list[bool], g: list[list[int]]):")
        self.put(1, "n = len(a)")
        if self.chance(0.2):
            self.nested()
        if self.chance(0.15):
            self.put(1, f"if {self.expr_bool(1)}:")
            self.early = self.pick(INT, FLOAT, BOOL, [INT], [FLOAT], (INT, INT), TEXT)
            self.put(2, f"return {self.result(self.early)}")
        else:
            self.early = None
        for _ in range(self.r.randrange(1, 4)):
            self.pick(self.plain, self.loop, self.loop, self.loop, self.make_list, self.branch, self.tricky, self.tricky)()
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

    def recipe(self):
        """A function of the module that calls itself, changes a list, loops over names that the function uses too, or is called like one of Python's."""
        text, name, args, kind = self.pick(
            ("def digits(m):\n    return 0 if m == 0 else m % 10 + digits(m // 10)", "digits", [INT], INT),
            ("def deep(m):\n    if m == 1:\n        return 2\n    return deep(m - 2) + m", "deep", [INT], INT),
            ("def odd(m):\n    return False if m == 0 else not odd(m - 1)", "odd", [INT], BOOL),
            ("def common(p, q):\n    return p if q == 0 else common(q, p % q)", "common", [INT, INT], INT),
            ("def ways(m, q):\n    if q == 0 or q == m:\n        return 1\n    return ways(m - 1, q - 1) + ways(m - 1, q)", "ways", [INT, INT], INT),
            ("def half(m):\n    return 0.5 if m <= 0 else half(m - 1) / 2 + m", "half", [INT], FLOAT),
            ("def least(t):\n    t.sort()\n    return t[0]", "least", [[INT]], INT),
            ("def bump(t):\n    for i in range(len(t)):\n        t[i] += 1\n    return len(t)", "bump", [[INT]], INT),
            ("def set_first(t, v):\n    t[0] = v\n    return v", "set_first", [[INT], INT], INT),
            ("def ones(m):\n    c = 0\n    for y in range(m):\n        c += 1\n    return c", "ones", [INT], INT),
            ("def filled(v):\n    t = [0] * 3\n    for i in range(1, 3):\n        t[i] = t[i - 1] + v\n    return t[2]", "filled", [INT], INT),
            ("def middle(v):\n    t = [0.5] * 3\n    for i in range(3):\n        t[i] += v\n    return t[1]", "middle", [INT], FLOAT),
            ("def rate(i):\n    return TABLE[i % 3] * LIMIT", "rate", [INT], INT),
            ("def max(p, q):\n    return p if abs(p) > abs(q) else q", "max", [INT, INT], INT),
            ("def grade(m):\n    return 'ant' if m > 2 else 'b'", "grade", [INT], TEXT),
            ("def first_big(t, v):\n    for i in range(len(t)):\n        if t[i] > v:\n            return i\n    return -1", "first_big", [[INT], INT], INT),
            ("def pick(t, v):\n    for i, q in enumerate(t):\n        if q == v:\n            break\n    else_ = 0\n    for q in t:\n        if q < v:\n            return q\n    return else_", "pick", [[INT], INT], INT))
        self.lines += ["", "", *text.split("\n")]
        self.helpers[name] = args, kind

    def nested(self):
        """A function inside the function, sometimes one that calls itself."""
        if self.chance(0.4):
            text, name, args, kind = self.pick(
                ("def walk(i, j):\n    if i == 0 or j == 0:\n        return 1\n    return walk(i - 1, j) + walk(i, j - 1)", "walk", [INT, INT], INT),
                ("def fits(i, m):\n    if m == 0:\n        return True\n    if i == n:\n        return False\n    return fits(i + 1, m) or a[i] <= m and fits(i + 1, m - a[i])", "fits", [INT, INT], BOOL),
                ("def down(i):\n    if i >= n:\n        return 0\n    return max(down(i + 1), a[i] + down(i + 2))", "down", [INT], INT),
                ("def sum_to(m):\n    def add(q):\n        return m if q <= 0 else add(q - 1) + q\n    return add(3)", "sum_to", [INT], INT),
                ("def far(m):\n    r = range(m, n)\n    def add(q):\n        return 0 if q <= 0 else add(q - 1) + len(r)\n    return add(2)", "far", [INT], INT),
                ("def least_of(t):\n    return min(t) if t else 0", "least_of", [[INT]], INT),
                ("def late(i):\n    return k + i", "late", [INT], INT),
                ("def name(i):\n    return 'b' if i <= 0 else 'c' if i % 2 else name(i - 2)", "name", [INT], TEXT))
            self.lines += ["    " + line for line in text.split("\n")]
            self.helpers[name] = args, kind
            return
        if self.chance(0.5):
            test = self.pick("m <= 0", "m == 0", "m < 1")
            step = self.pick("again(m - 1) + a[m - 1]", "max(again(m - 1), a[m - 1])", "max((again(p) + 1 for p in range(m) if a[p] < b[p]), default=0)", "again(m - 1) + again(m - 2)" if test != "m == 0" else "again(m - 1) + k",
                             "min((again(p) + abs(a[p] - a[m - 1]) for p in range(m)), default=0)", "again(m // 2) + 1")
            self.lines += ["    def again(m):", f"        if {test}:", f"            return {self.pick('0', '1', 'k')}", f"        return {step}"]
            self.helpers["again"] = [INT], INT
        else:
            self.lines += ["    def gap(p, q):", f"        return {self.pick('abs(a[p] - b[q])', 'a[p] * a[q]', '(p - q) * k', 'a[p] if p < q else b[q]')}"]
            self.helpers["gap"] = [INT, INT], INT

    def tricky(self):
        """Shapes that are easy to get wrong: lists that change while they are read, ranges with a name, tables that read each other, and so on."""
        r, e, i = self.r, self.expr, self.pick("i", "j", "q")
        self.count += 1
        t, u, c = f"t{self.count}", f"u{self.count}", f"c{self.count}"
        kind = self.pick(INT, INT, FLOAT)
        start = self.pick("0", "1", "k") if kind == INT else self.pick("0.0", "1.5")
        size = self.pick("n", "n", "(n + 1)", "(n + k)", "3")
        value = self.within({i: INT}, [i], lambda: e(kind, 1))
        test = self.within({i: INT}, [i], lambda: self.expr_bool(1))
        many = self.pick(f"-{self.pick('1', 'k', 'n')}, n", "k - 1, n", "1, n", "0, n", "n", f"{self.pick('n', '3')}, 0, -1", "0, n, 2", "k - 2, n")
        shape = r.randrange(48)
        lists, scalars = {}, {}
        if shape == 0:
            self.lines += [f"    {t} = [{start}] * {size}", f"    {c} = {start}", f"    for {i} in range({many}):", f"        {t}[{i}] {self.pick('=', '+=')} {value}", f"        {c} += {self.pick(value, f'{t}[{i}]')}"]
            lists, scalars = {t: [kind]}, {c: kind}
        elif shape == 1:
            self.lines += [f"    {t} = [{start}] * {size}", f"    {u} = [{start}] * {self.pick('n', '(n + 1)', '(n + 2)')}", f"    for {i} in range({self.pick('1, n', '0, n', 'k, n')}):",
                           f"        {t}[{i}] = {u}[{i} - {self.pick('1', '1', '2')}] + {value}", f"        {u}[{i}] {self.pick('=', '+=')} {t}[{self.pick(i, f'{i} - 1')}]"]
            lists = {t: [kind], u: [kind]}
        elif shape == 2:
            first, more = e(self.pick(INT, FLOAT), 0), self.pick(f"/ {self.pick('2', '4')}", "* 2", f"+ {self.leaf(kind)}", "- 1")
            self.lines += [f"    {t} = []", f"    for {i} in range(n):", f"        {t}.append({first} if {i} == 0 else {t}[{self.pick(f'{i} - 1', '-1', '0')}] {more})"]
            lists = {t: [FLOAT]}
        elif shape == 3:
            read = self.pick(f"{c} += {t}[{i}]", f"if {t}[{i}] < 3:\n                {c} += 1", f"{c} = max({c}, {t}[{i}])")
            pad = self.pick("        ", "            ", "            ")
            self.lines += [f"    {t} = [{start}] * {size}", f"    {c} = {start}", f"    for {i} in range(n):", f"        for y{self.count} in range({self.pick('3', i, 'n')}):", f"            {t}[{i}] += {self.pick('1', value)}", *(pad + read).split("\n")]
            lists, scalars = {t: [kind]}, {c: kind}
        elif shape == 4:
            over = self.pick(f"y{self.count} in {t}", f"m{self.count}, y{self.count} in enumerate({t})", f"m{self.count}, y{self.count} in zip(range(n), {t})", f"y{self.count} in reversed({t})")
            self.lines += [f"    {t} = {self.pick('list(a)', 'sorted(b)', 'a[1:]')}", f"    {c} = 0", f"    for {over}:", f"        {t}[{self.pick('-1', '0', 'k')}] {self.pick('+=', '=')} {self.pick('1', f'y{self.count}', 'k')}", f"        {c} += y{self.count}"]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 5:
            self.lines += [f"    {c} = 0", f"    for y{self.count} in {self.pick('a', 'b[1:]', 'range(n)')}:", f"        for {i} in range({self.pick('3', 'k', 'n')}):", f"            y{self.count} {self.pick('+=', '-=')} {self.pick(i, '1', 'k')}", f"        {c} += y{self.count}"]
            scalars = {c: INT}
        elif shape == 6:
            self.lines += [f"    m{self.count} = {self.leaf(INT)}", f"    {u} = range({self.pick(f'm{self.count}', f'1, m{self.count} + n', 'n, 0, -2', '0, n, 3', self.called(INT, 1))})", f"    m{self.count} = {self.leaf(INT)}",
                           f"    {c} = {self.pick(f'len({u})', f'sum({u})', f'sum(y * m{self.count} for y in {u})', f'sum(y * z for y, z in zip({u}, reversed({u})))', f'sum(y * z for y, z in enumerate({u}))')}"]
            scalars = {c: INT, f"m{self.count}": INT}
        elif shape == 7:
            self.lines += [f"    {t} = [[{self.within({i: INT, 'z': INT}, [i, 'z'], lambda: e(INT, 1))} for z in range({self.pick(i, '0', '0', '0', '1')}, {self.pick('3', 'n', '2')})] for {i} in range({self.pick('n', '2', 'k')})]",
                           f"    {c} = {self.pick(f'sum(sum(y) for y in {t})', f'sum(y[0] for y in {t})', f'len({t})', f'max((y[-1] for y in {t}), default=0)')}"]
            scalars = {c: INT}
        elif shape == 8:
            change = self.pick(f"{t}.sort()", f"{t}[0] = {self.leaf(INT)}", f"{t} = {self.pick('sorted(b)', 'list(b)', 'b', 'b[1:]', '[]', '[1, 2]')}", f"for {i} in range(len({t})):\n            {t}[{i}] += 1", f"{t}.append(5)")
            self.lines += [f"    {t} = {self.pick('list(a)', 'list(a)', 'a[1:]', '[0] * n')}", f"    if {self.expr_bool(1)}:", *("        " + change).split("\n")]
            if self.chance(0.4):
                self.lines += ["    else:", f"        {self.pick(f'{t}[-1] = 9', f'{t} = b', f'{t}.sort()', 'pass')}"]
            if self.chance(0.5):
                self.lines += [f"    {t}[{self.pick('0', '-1')}] = {self.leaf(INT)}"]
            lists = {t: [INT]}
        elif shape == 9:
            flag = self.pick("True", "False")
            self.lines += [f"    {c} = {self.pick('False', 'True', self.expr_bool(1))}"]
            for over in (f"{i} in range(n)", f"{i} in range({self.pick('1, n', 'k', 'n - 1')})"):
                self.lines += [f"    for {over}:", f"        if {test}:", f"            {c} = {flag}"]
            scalars = {c: BOOL}
        elif shape == 10:
            self.lines += [f"    {c} = sum(1 for {i} in range(n) for y{self.count} in range(n) if " + " or ".join(f"a[{i}] == b[y{self.count}] + {q} and {self.pick(f'b[{i}] == a[y{self.count}]', f'{i} < y{self.count}', f'b[{i}] <= {q}')}" for q in range(r.randrange(2, 8))) + ")"]
            scalars = {c: INT}
        elif shape == 11:  # an early return protects what follows
            self.lines += [f"    if {self.pick('n > 4', 'n < 2', 'k == 0', 'not b', 'not any(a)')}:"]
            kinds = self.early or self.pick(INT, (INT, INT), [INT], [FLOAT])
            self.early = kinds
            self.lines += [f"        return {self.result(kinds)}", f"    {c} = {self.pick('a[1] + b[-1]', 'max(b)', 'a[n - 2] // k', 'min(q for q in b if q in a)')}"]
            scalars = {c: INT}
        elif shape == 12:  # the first hit
            self.early = self.early or self.pick(INT, (INT, INT), TEXT, FLOAT)
            y = f"y{self.count}"
            found = self.within({i: INT, y: INT}, [i, y], lambda: (self.expr_bool(1), self.result(self.early)))
            self.lines += [f"    for {i} in {self.pick('range(n)', 'range(n - 1, -1, -1)', 'range(1, n)')}:", f"        for {y} in range({self.pick(f'{i} + 1, n', f'{i}', 'n', f'{i}, -1, -1')}):", f"            if {found[0]}:", f"                return {found[1]}"]
        elif shape == 13:
            self.early = self.early or self.pick(INT, (INT, INT), BOOL)
            tests = [self.within({i: INT}, [i], lambda: (self.expr_bool(1), self.result(self.early))) for _ in range(2)]
            self.lines += [f"    for {i} in range(n):", f"        if {tests[0][0]}:", f"            return {tests[0][1]}", f"        {self.pick('if', 'elif')} {tests[1][0]}:", f"            {self.pick(f'return {tests[1][1]}', 'break', 'continue')}"]
        elif shape == 14:
            self.lines += [f"    k{self.count} = {self.leaf(INT)}", f"    def g{self.count}(z):", f"        return z * k{self.count} + {self.leaf(INT)}", f"    {c} = g{self.count}(2)", f"    k{self.count} = {self.leaf(INT)}", f"    {c} += g{self.count}({self.leaf(INT)})"]
            scalars = {c: INT}
        elif shape == 17:  # two ways out with the same result, and conditions that can fail
            y, flag = f"y{self.count}", self.pick("True", "False")
            tests = [self.within({i: INT}, [i], lambda: self.pick(self.expr_bool(1), f"12 // a[{i}] > {self.leaf(INT)}", f"{i} >= n", f"a[{i} + 1] == {self.leaf(INT)}", f"{i} == k")) for _ in range(2)]
            if self.chance(0.5):
                self.lines += [f"    {c} = {'False' if flag == 'True' else 'True'}", f"    for {i} in range({self.pick('n', 'n + 3', '9')}):"]
                for t_ in tests:
                    self.lines += [f"        if {t_}:", f"            {c} = {flag}", "            break"]
                scalars = {c: BOOL}
            else:
                self.early = self.early or self.pick(INT, BOOL)
                result = self.result(self.early)
                self.lines += [f"    for {i} in range({self.pick('n', 'n + 3', '9')}):", f"        if {tests[0]}:", f"            return {result}"]
                if self.chance(0.4):
                    self.lines += [f"        for {y} in range({self.pick(i, 'n', f'12 // a[{i}]')}):", f"            if {self.pick(f'a[{y}] == a[{i}]', f'{y} > k', f'{i} + {y} == 4')}:", f"                return {self.pick(result, self.result(self.early))}"]
                self.lines += [f"        if {tests[1]}:", f"            {self.pick(f'return {result}', 'break')}"]
        elif shape in (18, 19):  # a guard in front of a range that needs it
            y, div = f"y{self.count}", self.pick(f"a[{i}]", f"(a[{i}] - {i})", f"({i} - k)", f"b[{i}]")
            guard = self.pick(f"{div} != 0", f"{div} > 0", f"{div} != 0 and {i} > 0")
            span, over = f"12 // {div}", self.pick("n", "1, n", "1, n", "n - 1, -1, -1", "0, n, 2")
            if self.chance(0.4):
                self.lines += [f"    {t} = [sum({self.pick('1', y, f'{y} * {i}')} for z{self.count} in range(1) if {guard} for {y} in range({span})) for {i} in range({over})]"]
                lists = {t: [INT]}
            else:
                step = self.pick(f"{c} += {y}", f"{c} = max({c}, {y})", f"{t}[{i}] += {y}")
                self.lines += [f"    {c} = 0", f"    {t} = [0] * n", f"    for {i} in range({over}):", f"        {t}[{i}] = {self.pick('1', f'a[{i}]', i)}", *self.pick([f"        if not ({guard}):", "            continue"], [f"        if {guard}:"], [f"        if {guard}:"])]
                pad = "        " if "continue" in self.lines[-1] else "            "
                self.lines += [f"{pad}for {y} in range({span}):", f"{pad}    {step}"]
                if self.chance(0.4):
                    self.lines += [f"{pad}    if {y} == k:", f"{pad}        break"]
                lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 20:  # a second name in one branch only
            self.lines += [f"    {t} = {self.pick('list(a)', '[1] * n', 'b[1:]')}", f"    {u} = {self.pick('[]', '[0] * n', 'list(b)')}", f"    if {self.expr_bool(1)}:", f"        {u} = {t}",
                           f"    {self.pick(f'{t}.sort()', f'{t}[0] = 9', f'{u}[0] = 9', 'pass')}"]
            lists = {t: [INT], u: [INT]}
        elif shape == 21:  # values that take each other's place
            self.lines += [f"    {c}, m{self.count} = {self.leaf(INT)}, {self.leaf(INT)}"]
            for _ in range(r.randrange(1, 14)):
                self.lines += [f"    {c}, m{self.count} = m{self.count}, {self.pick(f'({c} + m{self.count} * 3) % 17', f'{c} - m{self.count}', f'max({c}, k)')}"]
            scalars = {c: INT, f"m{self.count}": INT}
        elif shape == 22:  # many rules
            inside = self.chance(0.5)
            pad, x = ("        ", f"a[{i}]") if inside else ("    ", "k")
            self.lines += [f"    {c} = 0", *([f"    for {i} in range(n):", f"        p{self.count} = {i}"] if inside else [f"    p{self.count} = 1"])]
            for q in range(r.randrange(3, 14)):
                self.lines += [f"{pad}{self.pick('if', 'if', 'elif') if q else 'if'} {x} {self.pick('>', '<', '==')} {r.randrange(-2, 9)}:", f"{pad}    p{self.count} {self.pick('+=', '+=', '-=')} {self.pick(str(q), x)}"]
            self.lines += [f"{pad}{c} += p{self.count}"]
            scalars = {c: INT}
        elif shape == 23:  # a name that an inner loop uses for something else
            self.lines += [f"    {c} = 0", f"    for {i} in range(n):", *r.sample([f"        {c} += {i}", f"        for z in {self.pick('a', 'range(2)')}:\n            {c} {self.pick('=', '+=')} z", f"        for {c} in range(2):\n            pass", f"        {c} = {i}"], 2)]
            self.lines = [line for x in self.lines for line in x.split("\n")]
            scalars = {c: INT}
        elif shape == 24:  # lists chosen by a condition, or handed to a helper
            self.lines += [f"    {t} = {self.pick('[q + k for q in a]', 'a', 'sorted(b)', '[]', '[0] * n')} if {self.expr_bool(1)} else {self.pick('[]', 'b[1:]', '[1, 2]', 'list(a)')}", f"    def least{self.count}(z):", "        return min(z) if z else 0",
                           f"    {c} = least{self.count}({self.pick('[q * 2 for q in b]', t, 'a[1:]', '[k, n]')})"]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 25:  # a recursion that keeps its own results, or is asked about them
            own = self.pick("first = g{0}(0)\n        return first + m", "s = 0\n        for z in range(m):\n            s += g{0}(z)\n        return s % 91", "y = g{0}(m - 1)\n        return y + a[m % n]", "return min((g{0}(z) + abs(a[z % n] - m) for z in range(m) if z % 2 == m % 2), default=m)")
            self.lines += [f"    def g{self.count}(m):", f"        if m {self.pick('<=', '<', '==')} 0:", f"            return {self.pick('0', '1', 'k')}", *("        " + own.format(self.count)).split("\n"),
                           f"    {t} = [z % 7 for z in b]", f"    {c} = {self.pick(f'g{self.count}(g{self.count}(2) % 9)', f'g{self.count}(n) + sum(g{self.count}(z) for z in {t})', f'max((g{self.count}(z) for z in range(n + 3)), default=0)')}"]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 26:  # work that a test keeps Python from doing
            heavy = self.pick("sum(1 for q in range(k * k) for z in range(n) if (q * a[z]) % 7 == 3)", "max((abs(a[q] - b[z]) for q in range(n) for z in range(q)), default=0)", "sum(a[q] for q in range(n) if b[q] in a)", "a[7]", "10 // k")
            self.lines += [f"    {c} = sum({heavy} for {i} in {self.pick('range(n)', 'range(k)')} if {self.pick(f'a[{i}] > 3', 'k > 0', 'False', f'{i} > n')})", f"    {t} = [{heavy} if {self.pick('k > 0 and n > 7', f'b[z{self.count}] > 1', 'n > 7')} else 0 for z{self.count} in range(n)]"]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 27:  # floats of very different sizes
            self.lines += [f"    {u} = [{self.pick('1e9', '1e12', '0.1', 'z')} * {self.pick('1', '-1')} if q % {self.pick('2', '3')} else z for q, z in enumerate(x)]",
                           f"    {t} = [{self.pick('sum', 'max')}([{self.leaf(FLOAT)}, 0.0]) + sum({u}[z] for z in range(n) if {self.pick(f'abs(a[z] - a[{i}]) <= k', f'a[z] != a[{i}]', f'z < {i}', f'a[z] < a[{i}] or b[z] == b[{i}]')}) for {i} in range(n)]"]
            lists = {t: [FLOAT], u: [FLOAT]}
        elif shape in (28, 29):  # several questions to the same structure
            key, low = self.pick("a", "b"), self.pick("a", "b")
            asks = [self.pick(f"sum(1 for z in range(n) if {key}[z] < {low}[{i}])", f"sum(z for z in range(n) if {key}[z] < {low}[{i}])", f"sum(b[z] for z in range(n) if {key}[z] < {low}[{i}] and b[z] > {low}[{i}])", f"max((z for z in range(n) if {key}[z] == {low}[{i}]), default=-1)",
                              f"min((a[z] * {i} for z in range({i}) if {key}[z] >= {low}[{i}]), default=0)", f"sum(1 for z in range({i} + 1, n) if {key}[z] < {low}[{i}])", f"any({key}[z] == {low}[{i}] + 1 for z in range(n))", f"sum(1 for z in range(n) if {key}[z] < {low}[{i}] and b[z] > {low}[{i}])") for _ in range(3)]
            self.lines += [f"    {t} = [{asks[0]} for {i} in range(n)]", f"    {u} = [{asks[1]} + ({asks[2]}) for {i} in range({self.pick('n', 'n - 1', '1, n')})]"]
            lists = {t: [INT if "any" not in asks[0] else BOOL], u: [INT]}
        elif shape == 30:  # a recursion that is fed with its own results, and asked before it is known how far it goes
            g, inner = f"g{self.count}", self.pick("sum(g{0}(z) for z in range(m))", "max((g{0}(z) for z in range(m) if a[z % n] < a[m % n]), default=0)", "sum(1 for z in range(m) if g{0}(z) > m % 5)", "g{0}(m - 1) + max((b[z % n] for z in range(m)), default=0)")
            self.lines += [f"    def {g}(m):", f"        if m {self.pick('<=', '<')} 0:", f"            return {self.pick('0', '1')}", f"        return (m + {inner.format(self.count)}) % {self.pick('7', '20', '61')}"]
            some = [f"    {t} = [{g}({self.pick('z', 'z % 50', 'min(z, 30)')}) for z in {self.pick('a', 'b', 'range(n)', 'range(n)')}{self.pick('', ' if z > k', f' if z > {r.randrange(4)}')}]", f"    {c} = {g}({self.pick('0', '1', 'k')})",
                    f"    m{self.count} = {self.pick('min(max(b), 40)', 'len(a)', 'max(a) % 30 + k', 'sum(1 for z in a if z > 0)')}"]
            r.shuffle(some)
            self.lines += [*some, f"    {u} = [{g}(z) for z in {self.pick(t, f'{t}[::-1]', f'[{c}, m{self.count}]')}]", f"    {c} += {g}(m{self.count}) + {self.pick(f'{g}(len({t}))', f'{g}(max({u}, default=0))', f'sum({g}(z) for z in {u})')}"]
            lists, scalars = {t: [INT], u: [INT]}, {c: INT}
        elif shape == 31:  # a flag that is set in several places, one of which ends the loop
            tests = [self.within({i: INT}, [i], lambda: self.pick(self.expr_bool(1), f"a[{i} + 1] == {self.leaf(INT)}", f"{i} == n - 1", f"a[{i}] == k")) for _ in range(2)]
            ends = r.sample([[f"        if {tests[0]}:", f"            {c} = True"], [f"        if {tests[1]}:", *([f"            {c} = True"] if self.chance(0.8) else []), "            break"], [f"        if {i} == n:", f"            {c} = True", "            break"]], self.pick(2, 3))
            self.lines += [f"    {c} = False", f"    for {i} in range({self.pick('n', 'n + 5', '1, n')}):", *(line for x in ends for line in x)]
            scalars = {c: BOOL}
        elif shape == 32:  # a nan that comes up on the way
            step = self.pick(f"x[{i}] - x[{i} - 1]", f"x[{i}] * 1e200 * 1e200 - x[{i} - 1] * 1e200 * 1e200", f"((1e999 - 1e999) if a[{i}] > 2 else x[{i}])", f"x[{i}] * 1e308 * 10 * (a[{i}] - 1)")
            word = self.pick("min", "max")
            self.lines += [f"    {c} = {self.pick('0.0', '5.0', 'x[0]')}", f"    {t} = [{self.pick('0.0', '1.5')}] * n", f"    for {i} in range({self.pick('n', '1, n')}):", f"        d{self.count} = {step}",
                           *self.pick([f"        {c} = {word}({c}, d{self.count})"], [f"        if d{self.count} {self.pick('<', '>', '<=')} {c}:", f"            {c} = d{self.count}"], [f"        {c} = {word}(d{self.count}, {c})"]),
                           *([f"        {t}[{i}] = {word}({t}[{i}], d{self.count})"] if self.chance(0.4) else [f"        for z in range({i}):", f"            {t}[{i}] = {word}({t}[{i}], x[z] - x[{i}])"] if self.chance(0.5) else [])]
            lists, scalars = {t: [FLOAT]}, {c: FLOAT}
        elif shape == 33:  # how many different ones there are in a slice
            of, y = self.pick("a", "b", "s", "x", "w"), f"y{self.count}"
            self.lines += [f"    {t} = [len(set({of}[{self.pick(f'{i}:{i} + k', f'{i}:{i} + 3', f'{i} - 2:{i} + 1', f'k:{i}', f'{i}:', f':{i}')}])) for {i} in range({self.pick('n', 'n + 1')})]",
                           f"    {c} = sum(1 for {i} in range(n) for {y} in range({i} + 1, n + 1) if len(set({of}[{i}:{y}])) {self.pick('== 1', f'== {y} - {i}', '> k', '< 3')})"]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 34:  # a costly test beside a cheap one
            y, z = self.pick((i, f"y{self.count}"), (f"y{self.count}", i))
            costly = self.pick(f"all(abs(a[{z}]) % d != 0 for d in range(2, abs(a[{z}])))", f"sum(1 for d in range(1, 9) if a[{z}] % d == 0) > 2", f"sum(1 for d in range(n) if a[d] < b[{z}]) > k", f"b[{z}] in a")
            tests = [f"a[{i}] {self.pick('==', '<', '>')} {self.pick('a', 'b')}[{y if y != i else z}]", costly]
            r.shuffle(tests)
            self.lines += [f"    {t} = [{self.pick('sum(1', f'max((b[y{self.count}]', f'sum(b[y{self.count}]')} for y{self.count} in range({self.pick('n', i, f'{i} + 1, n')}) if {' and '.join(tests)}{'), default=0)' if False else ')'} for {i} in range(n)]"]
            if "max((" in self.lines[-1]:
                self.lines[-1] = self.lines[-1].replace(f") for {i} in range(n)]", f"), default=0) for {i} in range(n)]")
            self.lines += [f"    {c} = sum(1 for {i} in range(n) for y{self.count} in range({self.pick('n', i)}) if {' and '.join(tests)})"]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 35:  # a helper with names of its own, called where a test lets it
            y = f"y{self.count}"
            self.lines += [f"    def wide{self.count}(z):", f"        low = min(z[q] * {self.pick('k', '3', 'n')} for q in range(len(z)))", f"        high = {self.pick('0', 'z[0]')}", "        for q in z:", f"            high {self.pick('+=', '-=')} q * low", "        return high - low",
                           f"    {t} = [{self.pick(f'wide{self.count}(b) + {y}', f'{y} * wide{self.count}(b)')} if {self.pick(f'{y} > 2', 'k > 1', f'{y} == a[0]', 'False')} else {y} for {y} in {self.pick('a', 'range(n)', 'a[k:]')}]",
                           f"    {c} = 0", f"    for {i} in range({self.pick('n', 'k')}):", f"        if {self.pick(f'a[{i}] > 3', f'{i} > n', 'k > 2', test)}:", f"            {c} += wide{self.count}({self.pick('b', 'a', t)})"]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 36:  # a table that is filled until something is found
            self.early = self.early or self.pick(INT, (INT, INT), BOOL)
            fill = self.pick([f"        {t}[{i}] = {value}"], [f"        for y{self.count} in range({self.pick(i, 'n', '3')}):", f"            {t}[{i}] += {value}"], [f"        {t}[{i}] = {t}[{i} - 1] + {value}"], [f"        {t}[{i}] += {value}", f"        {t}[{i}] += {start}"])
            self.lines += [f"    {t} = [{start}] * {size}", f"    for {i} in range({self.pick('n', '1, n')}):", *fill, f"        if {t}[{self.pick(i, i, f'{i} - 1', '0')}] {self.pick('>', '==', '<')} {self.leaf(kind)}:", f"            {self.pick('return ' + self.result(self.early), 'return ' + self.result(self.early), 'break')}"]
            lists = {t: [kind]}
        elif shape == 37:  # results that only one side of a test needs
            y, m = f"y{self.count}", f"m{self.count}"
            self.lines += [f"    {m} = {self.pick('sum(q * z for q in a for z in b)', 'max(a[q] + b[q + 1] for q in range(n - 1))', '12 // min(a)', 'sum(1 for q in range(n) for z in range(q) if a[z] < a[q])')}", f"    {u} = [{self.pick('q * k', 'a[q] + b[q]', 'sum(a[:q])', '9 // a[q]')} for q in range({self.pick('n', 'n - 1')})]",
                           f"    {c} = sum({self.pick(m, f'{u}[{y}]', f'{m} - {u}[{i}]', f'b[{y}] + {m}')} for {i} in range({self.pick('n', '1, n', 'k')}) for {y} in range({self.pick('n', i, '1, n')}) if {self.pick(f'a[{y}] < a[{i}]', f'{u}[{y}] == b[{i}]', f'k > 1 and a[{y}] > a[{i}]', f'{m} > {i}')} and {self.pick(f'b[{y}] > 1', f'{u}[{i}] > {u}[{y}]', f'{m} % 3 != {y}', f'k < {m}')})",
                           f"    {t} = [{u}[{i}] if {self.pick(f'a[{i}] > 2', 'k > 2', f'{m} > {i}')} else {m} for {i} in range({self.pick('n', 'k')})]"]
            lists, scalars = {t: [INT], u: [INT]}, {c: INT}
        elif shape in (38, 39):  # a table that loops around one another change here and there
            y, u_, kind2 = f"y{self.count}", f"u{self.count}", self.pick(INT, INT, FLOAT)
            inner = self.pick("n", i, f"{i} + 1, n", f"max(0, {i} - k), {i}", f"{i}, min(n, {i} + 3)", f"a[{i}] % 5", f"b[{i}], b[{i}] + 3", "1, k + 2", f"0, n, {r.randrange(2, 4)}")
            places = [i, y, f"{i} + {y}", f"{i} * {y}", f"abs(a[{i}] - b[{y} % n])", f"a[{i}] % 7", f"(a[{i}] + {y}) % 7", f"a[{y} % n] * {i} % 5", f"{i} - {y}", f"a[{i}]", f"b[{y} % n] % 6", f"{y} * k + {i}"]
            tests = [f"a[{i}] {self.pick('<', '==', '>')} b[{y} % n]", f"b[{i}] > 1", f"{y} != {i}", "k > 1", f"({i} + {y}) % 3 == 1", f"a[{y} % n] > 0", f"x[{i}] > x[{y} % n]", f"sum(a[:{i}]) > {y}"]
            amounts = ["1", "1", f"a[{i}]", f"b[{y} % n] * a[{i}]", f"{i} - {y}", f"{y}", "k", f"min((z for z in a if z > {y}), default=0)", f"max((z for z in b if z < {i}), default={y})"] if kind2 == INT else ["0.5", f"x[{i}]", f"x[{y} % n] * x[{i}]", f"x[{y} % n] - 0.1", f"a[{i}]"]
            self.lines += [f"    {t} = {self.pick('[0]' if kind2 == INT else '[0.0]', '[3]' if kind2 == INT else '[1.5]')} * {self.pick('60', '9', '(n * n + 7)', '(min(max(a, default=0), 60) + n + 1)')}", f"    for {i} in range({self.pick('n', 'n', '1, n', 'k', 'n - 1, -1, -1')}):"]
            if self.chance(0.3):
                self.lines += [f"        {u_} = {self.pick(f'a[{i}] * 2', f'{i} % 3', f'sum(b[:{i}])')}"]
                places, amounts = [*places, f"{u_} % 6", u_], [*amounts, u_]
            if self.chance(0.25):
                self.lines += [f"        if {self.pick(f'a[{i}] < 0', f'{i} == 4', test)}:", f"            {self.pick('continue', 'break')}"]
            self.lines += [f"        for {y} in range({inner}):"]
            how = self.pick("+=", "+=", "+=", "-=", "max", "min")
            tested = False
            for _ in range(self.pick(1, 1, 2)):
                place, amount = self.pick(*places), self.pick(*amounts)
                word, tested = self.pick("if", "elif") if tested else "if", self.chance(0.6)
                if tested:
                    self.lines += [f"            {word} {self.pick(*tests)}{self.pick('', '', f' and {self.pick(*tests)}')}:"]
                self.lines += [("                " if tested else "            ") + (f"{t}[{place}] {how} {amount}" if how in ("+=", "-=") else f"{t}[{place}] = {how}({t}[{place}], {amount})")]
            if self.chance(0.4):
                self.lines += [f"    for {i} in {self.pick('a', 'b', 'range(n)')}:", f"        {t}[{i}] {self.pick('+=', '-=')} {'1' if kind2 == INT else '0.25'}"]
            self.lines += [f"    {c} = {self.pick(f'max({t})', f'sum({t})', f'sum(1 for z in {t} if z == 1)', f'min({t})', f'{t}[k]')}"]
            lists, scalars = {t: [kind2]}, {c: kind2 if "1 for" not in self.lines[-1] else INT}
        elif shape == 40:  # how many different ones there are among things that change with a loop
            y, of = f"y{self.count}", self.pick(f"y{self.count} * {i} % 7", f"y{self.count} // ({i} + 1)", f"(y{self.count} + {i}) // 3", f"min(y{self.count}, {i})", f"y{self.count} > {i}", f"y{self.count}", f"sum(1 for z in b if z < y{self.count})", f"a[y{self.count} % n] + {i}")
            if self.chance(0.3):
                of = self.pick(f"x[{i}] * y{self.count}", f"x[y{self.count} % n] * {i}", f"-0.0 * y{self.count}", f"x[{i}] / (y{self.count} * y{self.count} + 1)")
            of = f"{of} for {y} in {self.pick('a', 'b', 'range(n)', f'a[:{i}]', f'range({i}, n)', 'range(0, 20, 3)')}{self.pick('', '', f' if {y} > {i}', f' if {y} % 2 == {i} % 2', f' if {y} > sum(1 for z in a if z > {y})')}"
            self.lines += [f"    {t} = [len({self.pick(f'set({of})', f'{{{of}}}', f'set([{of}])')}) for {i} in range({self.pick('n', '1, n', 'k + 1')})]",
                           self.pick(f"    {c} = sum({self.pick('1', i, f'a[{i}]')} for {i} in range(n) if not any(a[{y}] == a[{i}]{self.pick('', f' and b[{y}] == b[{i}]')} for {y} in range({i})))", f"    {c} = len(set(x)) + len(set(a[k:]))")]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 41:  # ranges with a step
            y, step = f"y{self.count}", self.pick("2", "3", "7", "-1", "-2", "-5", "1000")
            ends = self.pick("k, n", "0, n", f"0, {self.pick('20', '10**6')}", "-3, 12") if step[0] != "-" else self.pick("n, k", "n - 1, -1", f"{self.pick('20', '9000')}, 0", "12, -3")
            opening, closing = self.pick(("sum(", ")"), ("max((", "), default=0)"))
            over = self.pick(f"range({ends}, {step})", f"range({ends}, {step})", f"reversed(range({ends}, {step}))")
            self.lines += [f"    {t} = [{self.pick(i, f'{i} * k', f'a[{i} % n]')} for {i} in {over}{self.pick('', f' if {i} % 5 != 1', f' if a[{i} % n] > 0')}][:50]",
                           f"    {c} = {opening}{self.pick(y, f'a[{y} % n]', '1')} for {i} in range({self.pick('n', '3')}) for {y} in range({self.pick(i, '0', f'n - {i}', f'a[{i} % n]')}, {self.pick('n + 9', f'{i} + 40', '30')}, {self.pick('2', '5', '11')}){self.pick('', f' if {y} > {i}', f' if a[{y} % n] == {i}')}{closing}"]
            if self.chance(0.4):
                self.lines += [f"    for {i}, {y} in {self.pick(f'enumerate(range({ends}, {step}))', f'zip(range({ends}, {step}), a)')}:", f"        if {self.pick(f'{y} > 6', f'{i} > {y}', test)}:", f"            {self.pick('break', f'{c} += {y}', f'{c} -= {i}')}", f"        {c} += 1"]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 42:  # a loop in which only one step can do anything
            y, one = f"y{self.count}", self.pick(f"a[{i}]", f"b[{i}] - {i}", "k", f"n // ({i} + 1)", f"10 // a[{i}]", f"sum(a[:{i}])", f"a[{i} + 1]", f"a[a[{i}]]")
            span = self.pick("n", "k, n", "0, 30, 4", f"{i}, n", "9, -4, -1", "20, 0, -3", f"a[{i}], b[{i}]", "0")
            tests = [*r.sample([f"a[{y} % n] > 1", f"{y} > 0", f"9 // {y} > 1", f"b[{i}] > 2", f"a[{y}] == b[{i}]"], self.pick(0, 0, 1, 2)), self.pick(f"{y} == {one}", f"{y} == {one}", f"{one} == {y}")]
            self.lines += [f"    {c} = sum({self.pick('1', y, f'a[{y} % n] + {i}')} for {i} in range(n) for {y} in range({span}) if {' and '.join(tests)})",
                           f"    {t} = [{self.pick('1', i)} if {one} {self.pick('in', 'in', 'not in')} range({span}) else 0 for {i} in range(n)]",
                           f"    def g{self.count}(m):", f"        return 1 + g{self.count}(m // 2) if m in range({self.pick('2', '1', 'k + 1')}, {self.pick('99', 'n * 9', '10**9')}{self.pick('', '', ', 2')}) else {self.pick('0', 'm')}",
                           f"    {c} += g{self.count}({self.pick('n', 'k * 7', 'sum(a)', '4096')})", f"    for {i} in range({self.pick('n', 'k')}):", f"        for {y} in range({self.pick('n', '12', f'{i}, 9')}):", f"            if {' and '.join(tests)}:", f"                {self.pick(f'{c} += {y}', f'{c} += {i}', f'{c} += 1', f'{c} -= a[{y} % n]')}", *(["                break"] if self.chance(0.4) else [])]
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 43:  # tests on what is known before the loops, which may not run at all
            y, m = f"y{self.count}", f"m{self.count}"
            of = self.pick("b", f"range({i})", "range(k)", "range(1, n)", "a[1:]", f"range(b[{i}])")
            tests = [f"{m} > 2", f"a[{i}] > {m}", f"{y} < {m}", f"a[{i}] < {y}", f"b[{i}] == {m}", "k > 1", f"{t}[{i}] > 0", f"mid{self.count}(b) > {i}"]
            self.lines += [f"    def mid{self.count}(z):", "        low = sum(z) // len(z)", "        return low", f"    {m} = {self.pick('max(a)', 'sum(a) // n', 'len([z for z in b if z > 0])', '12 // k', f'mid{self.count}(b)')}", f"    {t} = [{self.pick('6 // z', 'z + 1', 'max(b) - z')} for z in a]",
                           f"    {c} = {self.pick('sum', 'any', 'sum')}({self.pick('1', f'{y} * a[{i}]')} for {i} in range({self.pick('n', 'k')}) for {y} in {of} if {' and '.join(r.sample(tests, self.pick(1, 2, 2)))})"]
            lists, scalars = {t: [INT]}, {c: BOOL if " any(" in self.lines[-1] else INT}
        elif shape == 44:  # names that short loops make from one another
            y, names = f"y{self.count}", [f"{v}{self.count}" for v in ("e", "h", "o")]
            before = f"a[{i}]"
            self.lines += [f"    {c} = 0", f"    for {i} in range(n):"]
            for v in names[:self.pick(1, 2, 3, 3)]:
                self.lines += [f"        {v} = {self.pick(f'sum(TABLE[q] * {before} % 10 for q in range(3))', f'sum(1 for q in range({r.randrange(2, 12)}) if ({before} + q) % 3 == 1)', f'max(q * {before} % 7 for q in range(9))', f'min(TABLE[({before} + q) % 3] for q in range(4))')}"]
                before = v
            self.lines += [f"        for {y} in {self.pick('a', 'range(n)', 'b')}:", f"            if {self.pick(f'{y} * {before} % 5 == 2', f'{y} > {before}', f'{y} == {before}')}:", f"                {c} += {self.pick('1', before, y)}"]
            scalars = {c: INT}
        elif shape == 45:  # loops that change a table whose place only the outer one knows, by what an inner one finds
            y, word = f"y{self.count}", self.pick("+=", "+=", "max", "min")
            place, value2 = self.pick(f"a[{i}]", f"a[{i}] % 5", f"9 // a[{i}]", f"{i} // 2", f"b[a[{i}]]"), self.pick("1", f"a[{y}]", f"{y}", f"a[{y}] * b[{i}]", f"{y} - {i}", f"{self.pick('min', 'max')}((z for z in b if z > a[{y}]), default={self.pick('0', '2', y)})", f"sum(z for z in a if z < {y})")
            tests = self.pick(f"a[{y}] < a[{i}]", f"a[{y}] == a[{i}]", f"b[{y}] > {i}", f"b[{i}] > 0 and a[{y}] < b[{i}]", f"a[{y}] - a[{i}] in (1, 2)")
            self.lines += [f"    {t} = [{self.pick('0', '0', '-4', '7')}] * {self.pick('10', '(min(max(a, default=0), 60) + 1)', 'n')}", f"    for {i} in range({self.pick('n', '1, n')}):", f"        for {y} in range({self.pick('n', i, f'max(0, {i} - k), {i}')}):", f"            if {tests}:",
                           f"                {t}[{place}] += {value2}" if word == "+=" else f"                {t}[{place}] = {word}({t}[{place}], {value2})"]
            lists = {t: [INT]}
        elif shape == 46:  # a name that a step of a loop uses again and again
            m, y, rest = f"m{self.count}", f"y{self.count}", f"o{self.count}"
            self.lines += [f"    {c} = 0", f"    {t} = [0] * 7", f"    for {i} in range({self.pick('n', 'n', '1, n')}):",
                           f"        {m} = {self.pick(f'sum(1 for z in a if z * a[{i}] % 3 == 1)', f'sum(b[q] for q in range({i}) if a[q] < a[{i}])', f'max(z * b[{i}] for z in a[{i}:])', f'sum(10 // z for z in b if z > a[{i}])', f'min(b[:{i}]) + sum(b[:{i}])', f'len(set(z // (k + 1) for z in a[:{i}]))')}"]
            for _ in range(self.pick(1, 2, 3)):
                self.lines += [f"        if {self.pick(f'{m} % 3 == 0', f'{m} > {i}', f'{m} < a[{i}]', f'{m} > 2 and b[{i}] > 0')}:", f"            {m} = {self.pick(f'{m} + 1', f'{m} * 2 - 1', f'{m} - a[{i}]', f'max({m}, 3)')}"]
                self.lines += ["        else:", f"            {m} = {self.pick(f'{m} - 2', f'abs({m})')}"] if self.chance(0.3) else []
            if self.chance(0.5):
                self.lines += [f"        {rest} = {self.pick(f'sum(z % 5 for z in a if z > {m})', f'sum(1 for z in range(n) if b[z] == {m})', f'{m} * {m} % 7')}", f"        for {y} in {self.pick('a', 'range(n)', f'range({i})')}:", f"            if {self.pick(f'{y} > {rest}', f'{y} * {m} % 3 == {rest} % 3', f'{y} != {m} and {y} < {rest}', f'b[{i}] > 2 and {y} < {m} or b[{i}] < 1 and {y} > {m}', f'({y} != {m} if a[{i}] > 1 else {y} == {rest})')}:", f"                {c} += {self.pick('1', m, f'{rest} - {m}', y)}"]
            self.lines += self.pick([f"        {c} += {m}"], [f"        {t}[{m} % 7] += {m}"], [f"        if {m} == {self.pick('k', '3')}:", "            break", f"        {c} += {m} * {m}"], [f"        {c} = max({c}, {m})"] if f"{c} +=" not in self.lines[-1] else [f"        {c} -= {m}"])
            lists, scalars = {t: [INT]}, {c: INT}
        elif shape == 47:  # a function that calls itself once, so that it keeps no results
            g, y = f"g{self.count}", f"y{self.count}"
            how, two = self.pick((f"def {g}(p, q):\n    return p if q == 0 else {g}(q, p % q)", True), (f"def {g}(p, q):\n    if q <= 0:\n        return {self.pick('0', 'p', '1')}\n    return {g}(p {self.pick('+ 1', '* 2 % 11', '- q')}, q {self.pick('- 1', '// 2', '- 2')}) + {self.pick('p', '1', 'q % 3', 'a[q % n]')}", True),
                                 (f"def {g}(p):\n    return 0 if p == 0 else p % 10 + {g}(p // 10)", False), (f"def {g}(p):\n    if p <= {self.pick('1', '0', '-3')}:\n        return {self.pick('0', '1', 'k')}\n    if p % 2 == 0:\n        return {g}(p // 2) + 1\n    return {g}(p {self.pick('- 1', '- 3', '// 3')}) + {self.pick('1', 'p', 'len(a)')}", False),
                                 (f"def {g}(p, q):\n    return 1 if q == 0 else {g}(p * p % 97, q // 2) * (p if q % 2 else 1) % 97", True), (f"def {g}(p):\n    return {self.pick('0.5', '1.0')} if p <= 0 else {g}(p - {self.pick('1', '2', '7')}) {self.pick('* 0.5', '+ 0.25', '/ 3')}", False))
            self.lines += ["    " + x for x in how.split("\n")]
            asked = [f"{g}({self.pick(f'a[{i}]', f'a[{i}] * 1000', f'abs(b[{i}])', i, '10**9', f'{i} * 7919')}{', ' + self.pick(f'abs(b[{i}])', i, 'k', f'b[{i}]', '360') if two else ''})" for _ in range(2)]
            tested = self.pick(asked[0], asked[1])
            self.lines += [f"    {t} = [{asked[0]} for {i} in range(n)]", f"    {u} = [{asked[1]} if {tested} {self.pick('>', '==', '!=')} {self.pick('1', '0', 'k')} else {asked[0]} for {i} in range({self.pick('n', 'k')})]",
                           f"    {c} = {self.pick(f'sum(1 for {i} in range(n) for {y} in range({i}) if {asked[0]} > {y})', f'max(({asked[1]} for {i} in range(n)), default=0)', f'sum({asked[0]} for {i} in range(n))')}"]
            real = FLOAT if "/ 3" in how or "0.5" in how or "1.0" in how else INT
            lists, scalars = {t: [real], u: [real]}, {c: INT if "1 for" in self.lines[-1] else real}
        elif shape == 15:
            self.lines += [f"    {t} = [{test} for {i} in range(n)]", self.pick(f"    {t}.sort()", f"    {t} = sorted({t})", f"    {t} = {t}[::-1]", f"    {c} = max({t}, default=False)"), f"    {c} = sum({t})"]
            lists, scalars = {t: [BOOL]}, {c: INT}
        else:
            self.lines += [f"    {t} = {self.pick('list(a)', 'sorted(a)', '[1, 2, 3]')}", f"    {u} = {self.pick(t, f'list({t})')}", f"    def put{self.count}(v):", f"        {u}{self.pick('[0] = v', '.append(v)', '.sort()')}", "        return v + len(a)", f"    {c} = put{self.count}(4)"]
            lists, scalars = {t: [INT], u: [INT]}, {c: INT}
        self.vars |= lists | scalars

    def result(self, kind):
        """Something of this kind to return: a number, a text, a list or two numbers."""
        if isinstance(kind, tuple):
            return ", ".join(self.expr(x, 1) for x in kind)
        if isinstance(kind, list):
            return self.pick("[]", *self.named(kind) or ["[]"], f"[{self.expr(kind[0], 1)}]", f"[{self.expr(kind[0], 1)} for z in range(k)]")
        return self.expr(kind, 1)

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
            self.put(1, f"return {self.result(self.early)}")
            return
        mine = [n for n in self.vars if n not in ("a", "b", "x", "w", "s", "k", "d", "n", "p")]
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
    width = r.randrange(1, 4)
    x = [real() for _ in range(n)]
    if r.random() < 0.1:
        x = [r.randrange(-top, top) for _ in range(n)]  # whole numbers where floats are declared
    return ([whole() for _ in range(n)], [whole() for _ in range(n)], x, [r.choice(["ant", "b", "c", "bee"]) for _ in range(n)], "".join(r.choice("abc") for _ in range(n)), r.randrange(0, 4), real(),
            [r.random() < 0.5 for _ in range(n)], [[r.randrange(-2, 5) for _ in range(width)] for _ in range(r.randrange(0, 4))])
