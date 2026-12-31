"""Core expressions -> C.

Every value is checked as Python would check it: an index outside a list, a division by zero, or a result above 64 bits sets
`error` and jumps to the label of the value being computed. Nothing is ever silently wrong.
"""
from __future__ import annotations

import sys
from collections import namedtuple
from contextlib import contextmanager

from .core import ONE, TRUE, ZERO, alike, bare, bound, children, combine, constant, expression, first_hit, free, home, moves, poly, tables, tidy, walk
from .front import BOOL, FLOAT, INT, Array, Unit
from .plan import Hoister, Loop, repeated, steps

# What a reduction has found so far. For min and max, name_any says if anything; name_c holds the rounding errors of a sum of floats that
# is made up for them at the end, as Python's sum() does since 3.12.
Total = namedtuple("Total", "kind type name exact", defaults=(False,))

C_TYPE = {INT: "i64", FLOAT: "f64", BOOL: "int", "text": "i64"}
LEAST = {INT: ("int", -(1 << 63)), "text": ("int", -1), FLOAT: ("float", float("-inf"))}  # no larger than anything
MOST_OF = {INT: ("int", (1 << 63) - 1), "text": ("int", (1 << 63) - 1), FLOAT: ("float", float("inf"))}
COMPARE = {"lt": "<", "le": "<=", "eq": "==", "ne": "!=", "flt": "<", "fle": "<=", "feq": "==", "fne": "!="}
FLOATS = {"float", "sure", "float_", "exact", "ratio", "fpow", "fadd", "fsub", "fmul", "div", "fneg", "fabs", "fmin2", "fmax2", "sqrt"}
CHECKED = {"add": "add", "sub": "sub", "mul": "mul"}
MOST = 1 << 34  # entries in one list
FEW = ("max2", ("int", 1 << 16), ("mul", ("int", 4), ("var", "items")))  # how far to look ahead in a loop that may end early
TABLE = 1 << 26  # entries in the table of a recursive function; beyond that each result is kept when it is asked for


class Gen:
    def __init__(self, unit: Unit, planner=None):
        self.unit, self.planner = unit, planner
        self.types = {n: k for n, k in unit.params if isinstance(k, str)} | {n: "text" for n, k in unit.params if isinstance(k, tuple)}
        self.arrays = unit.arrays
        self.globals, self.functions, self.resets, self.main = [], [], [], []
        self.lines = self.main
        self.count = 0
        self.label = "failed"
        # Scalars and lists that the program computes on the way. Each has a function that makes it when it is first needed; one that failed, or
        # was never made, is an error only where the program reads it.
        self.lets = {s[0] for s in unit.steps if isinstance(s, tuple)}
        self.failing = {s.name for s in unit.steps if not isinstance(s, tuple) and s.kind != "function"}
        self.types |= {s[0]: s[2] for s in unit.steps if isinstance(s, tuple)}
        self.steps = {(s[0] if isinstance(s, tuple) else s.name): s for s in unit.steps}
        self.owner = {s[1]: a.name for a in self.arrays.values() if a.kind == "collected" for s in a.sizes}
        self.asking = True  # whether the code being written has to see to it that what it reads is there
        self.have, self.covered = set(), set()  # what is there for certain at this place; what is there wherever the present expression reads it
        self.steady = False  # whether all that is written next runs one after the other, unless `branch` says so
        self.shuffled = False  # whether its tests are made in another order than the program's, so that the latter cannot be relied on
        self.loops = []  # the C loops around the code being written
        self.outside = []  # for each of them, what was there before it
        self.root = []  # lines at the start of the C function being written
        self.repeated = frozenset()  # reductions that are asked for more than once in one step of a loop
        self.meter = None  # the reduction whose own loops are being written, which run for a certain number of steps only
        self.strict = False  # whether items are looked at in another order than Python's, so that a nan must not come up
        self.building, self.building_vars = set(), set()  # the recursive function whose table is being filled
        self.notes = []  # what the optimiser did, for `naiv check`
        self.sorts = False  # whether anything is sorted
        self.odd = False  # whether infinities and nans are allowed in the data
        self.whole = False  # whether some floats are whole numbers in Python, so that none may grow beyond what a float holds exactly
        self.deepest = 0  # most loops around one another that the compiled program runs, when all goes well
        self.used = set()  # the steps that the results depend on

    # --- writing C ----------------------------------------------------------------------------------------------------

    def put(self, *lines):
        self.lines.extend(lines)

    def fresh(self, base="t"):
        self.count += 1
        return f"{base}{self.count}"

    def let(self, ctype, value):
        t = self.fresh()
        self.put(f"{ctype} {t} = {value};")
        return t

    def fail(self, code):
        return f"{{ error = {code}; goto {self.label}; }}"

    class Into:
        """Write into another list of lines, with another label for failures, for a while."""

        def __init__(self, gen, lines, label=None):
            self.gen, self.lines, self.label = gen, lines, label or gen.label

        def __enter__(self):
            g = self.gen
            self.saved = g.lines, g.label
            g.lines, g.label = self.lines, self.label
            return self.lines

        def __exit__(self, *_):
            self.gen.lines, self.gen.label = self.saved

    @contextmanager
    def branch(self):
        """What is made in code that may be skipped is not there for certain afterwards."""
        saved, self.steady = (set(self.have), set(self.covered), self.steady), True
        yield
        self.have, self.covered, self.steady = saved

    @contextmanager
    def apart(self, lines, label="failed", planner=False):
        """Write a C function of its own."""
        saved = self.loops, self.have, self.covered, self.meter, self.planner, self.shuffled, self.root, self.steady
        self.loops, self.have, self.covered, self.meter, self.shuffled, self.root, self.steady = [], set(), set(), None, False, [], False
        if planner is not False:
            self.planner = planner
        with self.Into(self, lines, label):
            self.put(self.root)
            yield
        self.loops, self.have, self.covered, self.meter, self.planner, self.shuffled, self.root, self.steady = saved

    def tick(self, many="1"):
        """Count steps of a loop. The loops of a reduction that may get something better only go on for a while."""
        m = self.meter
        end = f"{m}_end" if m else "until"
        if many == "1":
            self.put(f"if (unlikely(++ticks > {end})) {f'goto {m}_over;' if m else self.fail('E_STOP')}")
        else:
            many = self.let("i64", many)
            stop = f"{{ {m}_skip = {many}; goto {m}_over; }}" if m else self.fail("E_STOP")
            self.put(f"if (unlikely({many} > {end} - ticks)) {stop}", f"ticks += {many};")

    # --- types --------------------------------------------------------------------------------------------------------

    def type(self, e):
        k = e[0]
        if k == "var":
            return self.types.get(e[1], INT)
        if k in ("get", "call"):
            return self.arrays[e[1]].type
        if k in FLOATS:
            return FLOAT
        if k in ("bool", "and", "or", "not") or k in COMPARE:
            return BOOL
        if k == "if":
            return self.type(e[2])
        if k == "reduce":
            return BOOL if e[1] == "any" else self.type(e[4])
        return INT

    # --- expressions --------------------------------------------------------------------------------------------------

    def ex(self, e, context=()):
        """Write the statements that compute e and return the C name or constant that holds it.

        context: the loops around e, outermost first, as (variable, low, high).
        """
        covered = self.covered
        if self.asking and not self.loops and e[0] in ("var", "get", "call", "reduce"):
            self.need(e)
        x = self.write(e, context)
        self.covered = covered
        return x

    def write(self, e, context):
        k = e[0]
        if k in ("var", "get"):
            self.wish(e[1])
        if k == "at":
            return self.ex(e[2], context)
        if k == "sure":
            a = self.ex(e[1], context)
            self.put(f"if (unlikely({a} != {a})) {self.fail('E_NAN')}")
            return a
        if k == "int":
            if not -(1 << 63) <= e[1] < 1 << 63:
                self.put(self.fail("E_OVERFLOW"))
                return "INT64_C(0)"
            return f"INT64_C({e[1]})" if e[1] != -(1 << 63) else "I64_MIN"
        if k == "float":
            return {float("inf"): "INFINITY", float("-inf"): "(-INFINITY)"}.get(e[1], "NAN" if e[1] != e[1] else f"({e[1]!r})" if str(e[1])[0] == "-" else repr(e[1]))
        if k == "stop":
            self.put(self.fail("E_ORDER"))
            return "0"
        if k == "try":  # another value in place of an error
            t, bad = self.fresh(), self.fresh("bad")
            self.put(f"i64 {t};", "{")
            with self.branch(), self.Into(self, self.lines, bad):
                self.put(f"{t} = {self.ex(e[1], context)};")
            self.put("}", f"if (0) {{ {bad}: if (passes(error)) goto {self.label}; error = OK; {t} = {self.ex(e[2], context)}; }}")
            return t
        if k == "bool":
            return "1" if e[1] else "0"
        if k == "var":
            if e[1] in self.lets:
                self.put(f"if (unlikely({e[1]}_bad)) {self.fail(e[1] + '_bad')}")
            elif e[1] in self.owner:  # the length of a list that shows only when all of it is there
                self.put(f"if (unlikely({self.owner[e[1]]}_fail)) {self.fail(self.owner[e[1]] + '_fail')}")
            return e[1]
        if k in CHECKED:
            a, b = self.ex(e[1], context), self.ex(e[2], context)
            t = self.fresh()
            self.put(f"i64 {t}; if (unlikely(__builtin_{CHECKED[k]}_overflow({a}, {b}, &{t}))) {self.fail('E_OVERFLOW')}")
            return t
        if k == "neg":
            return self.ex(("sub", ZERO, e[1]), context)
        if k in ("fadd", "fsub", "fmul"):
            a, b = self.ex(e[1], context), self.ex(e[2], context)
            return self.held(self.let("f64", f"{a} {'+-*'[('fadd', 'fsub', 'fmul').index(k)]} {b}"))
        if k == "div":
            a, b = self.ex(e[1], context), self.ex(e[2], context)
            self.put(f"if (unlikely({b} == 0)) {self.fail('E_ZERO')}")
            return self.let("f64", f"{a} / {b}")
        if k == "ratio":
            a, b = self.ex(e[1], context), self.ex(e[2], context)
            self.put(f"if (unlikely({b} == 0)) {self.fail('E_ZERO')}")
            return self.let("f64", f"ratio({a}, {b})")
        if k == "exact":
            a = self.ex(e[1], context)
            t = self.let("f64", f"(f64){a}")
            self.put(f"if (unlikely(!is_exact({a}))) {self.fail('E_FLOAT')}")
            return t
        if k == "fpow":
            a, b = self.ex(e[1], context), self.ex(e[2], context)
            self.put(f"if (unlikely({a} == 0 && {b} < 0)) {self.fail('E_ZERO')}", f"if (unlikely({a} < 0 && {b} != floor({b}))) {self.fail('E_ROOT')}")
            t = self.let("f64", f"pow({a}, {b})")
            self.put(f"if (unlikely(isinf({t}) && !isinf({a}) && !isinf({b}))) {self.fail('E_LARGE')}")
            return self.held(t)
        if k in ("floordiv", "mod"):
            a, b = self.ex(e[1], context), self.ex(e[2], context)
            if e[2][0] == "int" and e[2][1] > 0:
                return self.let("i64", f"floor_{'div' if k == 'floordiv' else 'mod'}({a}, {b})")
            self.put(f"if (unlikely({b} == 0)) {self.fail('E_ZERO')}")
            if k == "mod":
                return self.let("i64", f"{b} == -1 ? 0 : floor_mod({a}, {b})")
            self.put(f"if (unlikely({b} == -1 && {a} == I64_MIN)) {self.fail('E_OVERFLOW')}")
            return self.let("i64", f"floor_{'div' if k == 'floordiv' else 'mod'}({a}, {b})")
        if k == "abs":
            a = self.ex(e[1], context)
            self.put(f"if (unlikely({a} == I64_MIN)) {self.fail('E_OVERFLOW')}")
            return self.let("i64", f"{a} < 0 ? -{a} : {a}")
        if k in ("fabs", "sqrt"):
            a = self.ex(e[1], context)
            if k == "sqrt":
                self.put(f"if (unlikely({a} < 0)) {self.fail('E_ROOT')}")
            return self.let("f64", f"{k}({a})")
        if k == "fneg":
            return self.let("f64", f"-{self.ex(e[1], context)}")
        if k == "float_":
            return self.let("f64", f"(f64){self.ex(e[1], context)}")
        if k in ("min2", "max2", "fmin2", "fmax2"):
            a, b = self.ex(e[1], context), self.ex(e[2], context)
            # As in Python, the first of two equal values wins.
            return self.let(C_TYPE[self.type(e)], f"{b} {'<' if 'min' in k else '>'} {a} ? {b} : {a}")
        if k in COMPARE:
            a, b = self.ex(e[1], context), self.ex(e[2], context)
            return self.let("int", f"{a} {COMPARE[k]} {b}")
        if k == "not":
            return self.let("int", f"!{self.ex(e[1], context)}")
        if k in ("and", "or"):
            t = self.let("int", self.ex(e[1], context))
            self.put(f"if ({'' if k == 'and' else '!'}{t}) {{")
            with self.branch():
                self.put(f"{t} = {self.ex(e[2], context)};", "}")
            return t
        if k == "if":
            test, t = self.ex(e[1], context), self.fresh()
            self.put(f"{C_TYPE[self.type(e)]} {t};", f"if ({test}) {{")
            with self.branch():
                self.put(f"{t} = {self.ex(e[2], context)};", "} else {")
            with self.branch():
                self.put(f"{t} = {self.ex(e[3], context)};", "}")
            return t
        if k == "get":
            return self.element(e, context)
        if k == "call":
            return self.recall(e, context)
        if k == "reduce":
            total = self.accumulator(e)
            if e[1] == "sum" and e[5] is not None:
                self.put(f"{total.name} = {self.ex(e[5], context)};")
            with self.branch():
                if not (self.planner and self.planner.into(e, context, total)):
                    self.loop(e, context, total)
                return self.finish(total, e[5], context)
        if k == "fkey":
            a = self.ex(e[1], context)
            self.put(f"if (unlikely({a} != {a})) {self.fail('E_FLOAT')}")
            return self.let("i64", f"float_key({a})")
        raise AssertionError(e)

    def held(self, x):
        """A float that stands for a whole number in Python must not be larger than a float can tell apart."""
        if self.whole:
            self.put(f"if (unlikely(fabs({x}) >= 0x1p53)) {self.fail('E_FLOAT')}")
        return x

    # --- what is made when it is first needed -------------------------------------------------------------------------

    def lazily(self, name, lines, code, after=()):
        """A function that runs some lines once, the first time that something needs what they make. It has memory of its own.

        code: where the lines leave the reason why they could not make it. If that says nothing about the value itself, they run again when it
        is asked for again. after: what has to be there first."""
        self.globals.append(f"static Arena {name}_arena; static int {name}_done; static void {name}_make(void);")
        self.resets.append(f"{name}_done = 0;")
        self.functions.append((f"static void {name}_make(void) {{", [
            *(f"if (!{x}_done) {x}_make(); if ({x}_done != 2) return;" for x in after),
            f"{name}_done = 1; Arena *outside = use(&{name}_arena); release(0);", *lines, f"arena = outside; {name}_done = passes({code}) ? 0 : 2; made++;"]))

    def wish(self, name):
        """See to it that a value or list is there where it is read, unless it has been made before."""
        name = self.owner.get(name, name)
        if self.asking and name in self.steps and name not in self.have and (name not in self.covered or self.shuffled):
            m = self.meter  # the steps that this takes are not steps of the loops being measured
            made = f"{{ i64 was = ticks; {name}_make(); was = ticks - was; {m}_from += was; {m}_end = was > until - {m}_end ? until : {m}_end + was; }}" if m else f"{name}_make();"
            self.put(f"if (unlikely(!{name}_done)) {made}")

    def need(self, *found):
        """Have the values and lists made that these expressions read, before any loop starts. One that is read only under a test is made under
        that test, and if the test can only be made inside a loop, it is made there: nothing is computed that Python would not get to."""
        late = set()
        wanted = [w for e in found for w in self.wants(e, self.have, late)]
        self.covered = self.covered | names_of(wanted) - late
        self.fetch(wanted)

    def fetch(self, wanted):
        for w in wanted:
            if isinstance(w, str):
                self.put(f"if (!{w}_done) {w}_make();")
                continue
            test, yes, no = w
            t, unsure = self.fresh(), self.fresh("unsure")
            self.put(f"int {t} = -1;", "{")
            asking, self.asking = self.asking, False
            with self.Into(self, self.lines, unsure):
                self.put(f"{t} = {self.ex(test)};")
            self.asking = asking
            self.put("}", f"if (0) {{ {unsure}: error = OK; }}")  # then the test fails where it stands, too
            for value, more in ((1, yes), (0, no)):
                if more:
                    self.put(f"if ({t} == {value}) {{")
                    self.fetch(more)
                    self.put("}")

    def wants(self, e, have, late):
        """What has to be made for an expression: names, or (test, what is needed if it holds, what is needed if not).

        have: what is there already. late: gets the names that can only be made where they are read."""
        k = e[0]
        if k in ("get", "call", "var"):
            name = self.owner.get(e[1], e[1])
            args = [w for x in e[2:] for w in self.wants(x, have, late)]
            if k == "call" or name in have or name not in self.steps:
                return args
            have.add(name)
            return [*args, name]
        if k in ("if", "and", "or"):
            first = self.wants(e[1], have, late)
            yes, no = self.wants(e[2], set(have), late), self.wants(e[3], set(have), late) if k == "if" else []
            if k == "or":
                yes, no = no, yes
            return first + self.under(e[1], yes, no, have, late)
        if k == "reduce":
            _, _, binders, conditions, body, default = e

            def after(tests, have):
                if not tests:
                    return self.wants(body, have, late)
                (test, sure), *more = tests
                if not sure:  # it cannot be made in advance, nor can anything be made that depends on how it turns out
                    late.update(names_of(self.wants(test, set(have), late)), names_of(after(more, set(have))))
                    return []
                first = self.wants(test, have, late)
                return first + self.under(test, after(more, set(have)), [], have, late)
            return after(self.order(binders, conditions), have) + (self.under(None, self.wants(default, set(have), late), [], have, late) if default else [])
        if k == "put":  # where nothing is put, nobody asks for the place
            return self.wants(e[2], have, late) + self.under(None, self.wants(e[1], set(have), late), [], have, late)
        return [w for x in children(e) for w in self.wants(x, have, late)]

    @staticmethod
    def order(binders, conditions):
        """What `loop` tests one after the other: (test, whether it is certain that it comes in this place)."""
        out, waiting, later, sure = [], list(conditions), {b[0] for b in binders}, True
        while waiting and home(waiting[0]) is not None and home(waiting[0]) not in later and not free(waiting[0]) & later:
            out.append((waiting.pop(0), True))
        for v, lo, hi in binders:
            out.append((("lt", lo, hi), True))
            later -= {v}
            while waiting and not free(waiting[0]) & later and (not later or home(waiting[0]) not in (None, *later)):
                out.append((waiting.pop(0), sure))
            sure = sure and not (waiting and not free(waiting[0]) & later)  # from here on `loop` may make a harmless test before its time
        return out

    def under(self, test, yes, no, have, late):
        """What is needed only if a test holds, or only if it does not."""
        both = [w for w in yes if isinstance(w, str) and w in no]
        have.update(both)
        yes, no = [w for w in yes if w not in both], [w for w in no if w not in both]
        if not yes and not no:
            return both
        if test and self.settled(test):
            return [*both, (test, yes, no)]
        late |= names_of([*yes, *no])
        return both

    def costly(self, *found):
        """May it take more than a few steps to compute one of these?"""
        return any(x[0] == "reduce" or x[0] == "call" and x[1] not in self.building or x[0] in ("get", "var") and self.absent(x[1]) for e in found if e for x in walk(e))

    def absent(self, name):
        name = self.owner.get(name, name)
        return name in self.steps and name not in self.have and name not in self.covered

    def settled(self, test):
        """Can a test be made before any loop starts, and at next to no cost?"""
        return free(test) <= self.known() and not any(x[0] in ("reduce", "call", "stop") for x in walk(test))

    def known(self):
        """Names that have a value outside of all loops."""
        if not hasattr(self, "_known"):
            self._known = {n for n, k in self.unit.params if not isinstance(k, Array)} | self.lets | {s[1] for a in self.arrays.values() for s in a.sizes if s[0] == "var"}
        return self._known

    def reachable(self):
        """The steps that the results depend on."""
        found = set()
        todo = [r.name if isinstance(r, Array) else r[0] for r in self.unit.results]
        while todo:
            x = todo.pop()
            for name in ([x] if isinstance(x, str) else [y[1] for y in walk(x) if y[0] in ("get", "call", "var")]):
                name = self.owner.get(name, name)
                if name in self.steps and name not in found:
                    found.add(name)
                    todo += self.made_of(self.steps[name])
        return found

    @staticmethod
    def made_of(step):
        """All expressions that a step computes."""
        if isinstance(step, tuple):
            return [step[1]]
        body = [step.body] if isinstance(step.body, tuple) else [("get", step.body)] if step.body else []
        return [*step.sizes, *body, *([step.puts[0], *(e for _, e in step.puts[1])] if step.puts else [])]

    def element(self, e, context):
        a = self.arrays[e[1]]
        at = None
        if a.name in self.failing:
            self.put(f"if (unlikely({a.name}_fail)) {self.fail(a.name + '_fail')}")
        for d, i in enumerate(e[2:]):
            x, n = self.ex(i, context), self.size(a, d)
            if not self.inside(i, a, d, context):
                x = self.let("i64", x) if x[0] != "t" else x
                y = self.fresh()
                self.put(f"i64 {y} = {x} < 0 ? {x} + {n} : {x};", f"if (unlikely((u64){y} >= (u64){n})) {self.fail('E_INDEX')}")
                x = y
            at = x if at is None else f"({at}) * {n} + {x}"
        if a.kind == "list":
            self.put(f"if (unlikely({a.name}_bad && {a.name}_bad[{at}])) {self.fail(f'{a.name}_bad[{at}]')}")
        return self.let(C_TYPE[a.type], f"{a.name}[{at}]")

    def size(self, a, d):
        return f"{a.name}_n{d}"

    def inside(self, i, a, d, context):
        """Is the index certainly within the list? Then it needs no check."""
        ranges = {v: (lo, hi) for v, lo, hi in context}
        low, high = bound(i, ranges, False), bound(i, ranges, True)
        if low is None or high is None or i[0] != "var" and not free(i) <= ranges.keys():
            return False
        c = constant(poly(low))
        gap = constant(combine(poly(high), poly(tidy(a.sizes[d])), -1))
        return c is not None and c >= 0 and gap is not None and gap < 0

    # --- recursive functions ------------------------------------------------------------------------------------------

    def recall(self, e, context):
        """A result of a recursive function: from its table, or else by calling it."""
        a = self.arrays[e[1]]
        args = [self.ex(x, context) for x in e[2:]]
        t = self.fresh()
        cell, inside = self.cell(a, args)
        self.put(f"{C_TYPE[a.type]} {t};", f"if (likely({inside}) && likely({a.name}_state[{cell}] == 1)) {t} = {a.name}[{cell}];",
                 f"else if ({a.name}_slow({', '.join(args)}, &{t})) goto {self.label};")
        return t

    def cell(self, a, args):
        cell, inside = None, []
        for d, x in enumerate(args):
            inside.append(f"(u64)({x} - {a.name}_low{d}) < (u64){self.size(a, d)}")
            cell = f"{x} - {a.name}_low{d}" if cell is None else f"({cell}) * {self.size(a, d)} + ({x} - {a.name}_low{d})"
        return cell, " && ".join(inside)

    # --- reductions ---------------------------------------------------------------------------------------------------

    def open(self, v, lo, hi, low=None, high=None, context=(), up=True, tick=True, by=1, far=False, only=None):
        """Start a loop over v; the bounds may have been computed already. tick: whether each step is to be counted here. by: how far it goes in one
        step. far: the steps are counted from its other end. only: the C name of the one value that it takes."""
        low, high = low or self.ex(lo, context), high or self.ex(hi, context)
        before = []
        first, more, step = (low, f"{v} < {high}", f"{v}++") if up else (f"{high} - 1", f"{v} >= {low}", f"{v}--")
        if only:
            first, more, step = f"{only} >= {low} ? {only} : {high}", f"{v} < {high}", f"{v} = {high}"
        elif by > 1:
            if far:  # it starts where the last step from the other end leads
                rest = f"(i64)(((u64){high} - (u64){low} - 1) % {by})"
                first = f"{low} < {high} ? {low} + {rest} : {high}" if up else f"{low} < {high} ? {high} - 1 - {rest} : {low} - 1"
            step = f"{v} = {high} - {v} > {by} ? {v} + {by} : {high}" if up else f"{v} = {v} - {low} >= {by} ? {v} - {by} : {low} - 1"
        self.put(before, f"for (i64 {v} = {first}; {more}; {step}) {{")
        head = []
        self.loops.append(Loop(v, lo, hi, up, before, head, only is not None))
        self.outside.append(set(self.have))
        if tick:
            self.tick()
        self.put(head)
        if self.planner and self.planner.counts:
            self.deepest = max(self.deepest, sum(moves(l.low, l.high) and not l.single for l in self.loops))

    def close(self, release=True):
        """End a loop, and give back the memory taken since it began unless something made in it is still needed."""
        self.put("}")
        self.have = self.outside.pop()  # it may not have run at all
        before = self.loops.pop().before
        if before and release:
            mark = self.fresh("mark")
            before.insert(0, f"i64 {mark} = n_blocks;")
            self.put(f"release({mark});")
        return bool(before)

    def accumulator(self, e, name=None):
        kind = e[1]
        t = "int" if kind == "any" else self.type(e[4])
        total = Total(kind, t, name or self.fresh("total"), kind == "sum" and t == FLOAT and e[5] is None and sys.version_info >= (3, 12))
        ctype = "int" if kind == "any" else "i128" if kind == "sum" and t != FLOAT else C_TYPE[t]
        self.put(f"{ctype} {total.name} = 0;" + (f" int {total.name}_any = 0;" if kind in ("min", "max") else f" f64 {total.name}_c = 0;" if total.exact else ""))
        return total

    @staticmethod
    def found(total):
        """C: has anything been found that counts?"""
        return f"{total.name}_any" if total.kind in ("min", "max") else f"{total.name} != 0" + (f" || {total.name}_c != 0" if total.exact else "")

    def add(self, total, x):
        """Count one more value in."""
        n = total.name
        if total.kind == "any":
            self.put(f"{n} = 1;")
        elif total.exact:
            s, y = self.fresh(), self.let("f64", x)
            self.put(f"f64 {s} = {n} + {y}; {n}_c += fabs({n}) >= fabs({y}) ? ({n} - {s}) + {y} : ({y} - {s}) + {n}; {n} = {s};")
        elif total.kind == "sum":
            self.put(f"{n} += {x};")
            if total.type == FLOAT:
                self.held(n)
        elif total.kind == "list":
            self.put(f"if ({n}_n0 == {n}_cap) {{ {C_TYPE[total.type]} *more = keep((({n}_cap = {n}_cap * 2 + 16)) * 8); memcpy(more, {n}, {n}_n0 * 8); {n} = more; }}", f"{n}[{n}_n0++] = {x};")
        else:
            if self.strict and total.type == FLOAT:  # which one of a nan and a number is the smaller depends on the order
                self.put(f"if (unlikely({x} != {x})) {self.fail('E_FLOAT')}")
            self.put(f"if (!{n}_any || {x} {'<' if total.kind == 'min' else '>'} {n}) {{ {n} = {x}; {n}_any = 1; }}")

    def twin(self, total):
        """Another accumulator that goes on from what this one has found."""
        other = total._replace(name=self.fresh("total"))
        parts = self.fields(total)
        self.put(" ".join(f"{t} {other.name}{p} = {total.name}{p};" for p, t in parts.items()))
        return other, " ".join(f"{total.name}{p} = {other.name}{p};" for p in parts)

    @staticmethod
    def fields(total):
        """The C variables of an accumulator: what comes after its name -> their type."""
        first = {"": "int" if total.kind == "any" else "i128" if total.kind == "sum" and total.type != FLOAT else C_TYPE[total.type]}
        return first | ({"_any": "int"} if total.kind in ("min", "max") else {"_c": "f64"} if total.exact else {})

    def add_product(self, total, amount, factor, outer, context):
        """Add a C expression times a constant times an expression of the outer variables."""
        if total.kind == "any":
            self.put(f"if ({amount} > 0) {total.name} = 1;")
            return
        t = self.fresh()
        self.put(f"i128 {t} = {amount};")
        for x in (factor, outer):
            if x is not None and x != ONE:
                self.put(f"if (wide_product({t}, {self.ex(x, context)}, &{t})) goto {self.label};")
        self.put(f"if (__builtin_add_overflow({total.name}, {t}, &{total.name})) goto {self.label};")

    def merge(self, total, part):
        n, p = total.name, part.name
        if total.kind == "any":
            self.put(f"{n} |= {p};")
        elif total.type == FLOAT and total.kind == "sum":
            self.add(total, p)
            if part.exact:
                self.add(total, f"(isfinite({p}_c) ? {p}_c : 0)")  # as Python does when a sum has grown to infinity
        elif total.kind == "sum":
            self.put(f"if (__builtin_add_overflow({n}, {p}, &{n})) goto {self.label};")
        else:
            self.put(f"if ({p}_any) {{")
            self.add(total, p)
            self.put("}")

    def combine(self, total, made):
        """Independent parts: a sum of products is a product of sums, and the best total is the total of the bests."""
        names = [m.name for m in made]
        t = self.fresh()
        if total.kind == "any":
            self.put(f"if ({' && '.join(names)}) {total.name} = 1;")
        elif total.kind == "sum":
            self.put(f"i128 {t} = {names[0]};", *(f"if (wide_product({t}, {n}, &{t})) goto {self.label};" for n in names[1:]))
            self.put(f"if (__builtin_add_overflow({total.name}, {t}, &{total.name})) goto {self.label};")
        else:
            self.put(f"if ({' && '.join(n + '_any' for n in names)}) {{", f"i64 {t} = {names[0]};",
                     *(f"if (__builtin_add_overflow({t}, {n}, &{t})) goto {self.label};" for n in names[1:]))
            self.add(total, t)
            self.put("}")

    def finish(self, total, default, context):
        n = total.name
        if total.kind == "sum" and total.type != FLOAT:
            t = self.fresh()
            self.put(f"if (unlikely({n} > I64_MAX || {n} < I64_MIN)) {self.fail('E_OVERFLOW')}", f"i64 {t} = (i64){n};")
            return t
        if total.exact:
            self.put(f"if ({n}_c != 0 && isfinite({n}_c)) {n} += {n}_c;")
        if total.kind == "sum":
            self.held(n)
        if total.kind in ("min", "max"):
            self.put(f"if (!{n}_any) {{")
            self.put(f"{n} = {self.ex(default, context)};" if default else self.fail("E_EMPTY"))
            self.put("}")
        return n

    def harmless(self, e, context):
        """Certain not to stop with an error, apart from overflow."""
        k = e[0]
        if k == "var" and self.owner.get(e[1], e[1]) in self.steps:  # what the program computes on the way may be missing
            return False
        if k in ("call", "reduce", "div", "ratio", "exact", "fpow", "stop", "sqrt", "fkey", "sure") or k in ("floordiv", "mod") and not (e[2][0] == "int" and e[2][1]):
            return False
        if k == "get":
            a = self.arrays[e[1]]
            if a.kind != "input" or not all(self.inside(i, a, d, context) for d, i in enumerate(e[2:])):
                return False
        return all(self.harmless(x, context) for x in children(e))

    @staticmethod
    def stride(v, lo, hi, tests):
        """range(lo, hi, step) is a loop over all numbers with a test. (The step, that test, whether it counts from the end where the loop stops),
        or (1, None, False)."""
        for c in tests:
            t = bare(c)
            if t[0] == "eq" and t[2] == ZERO and t[1][0] == "mod" and t[1][2][0] == "int" and t[1][2][1] > 1:
                for down, gap in enumerate((("sub", ("var", v), lo), ("sub", ("sub", hi, ONE), ("var", v)))):
                    if not combine(poly(t[1][1]), poly(gap), -1):
                        return t[1][2][1], c, down != v.endswith("_down")
        return 1, None, False

    def pinned(self, v, lo, hi, tests, later, context):
        """The only value that v can have, if a test says so, as `k in range(lo, hi)` does, and that test. Else (None, None)."""
        sure = True  # whether Python is certain to get to the test if there is any v at all
        for c in tests:
            t = bare(c)
            if t[0] == "eq" and home(c) in (None, v):
                for x, y in (t[1:], t[:0:-1]):
                    if x == ("var", v) and not free(y) & {v, *later} and (sure or self.harmless(y, context)):
                        return y, c
            if self.stride(v, lo, hi, [c])[1] is None:
                sure = False
                if not self.harmless(t, (*context, (v, lo, hi))):
                    break
        return None, None

    @staticmethod
    def once(binders, conditions):
        """What a loop counts only once, as len(set(...)) does: its last test is that no item before was equal. Else None."""
        if len(binders) != 1 or not conditions:
            return None
        (v, low, _), others, c = binders[0], conditions[:-1], bare(conditions[-1])
        if v.endswith("_down") or c[0] not in ("not", "lt") or c[1][0] != "reduce" or len(c[1][2]) != 1:
            return None
        _, kind, ((w, lo, hi),), tests, test, _ = c[1]
        if c[0] == "lt" and kind == "max" and test == ("var", w) and lo == ZERO and c[2] == low and len(tests) == 1 and not others:
            tests, test = (), tests[0]  # the last equal item before it lies before the slice
        elif c[0] != "not" or kind != "any" or lo != low:
            return None
        test = bare(test)
        if hi != ("var", v) or test[0] not in ("eq", "feq") or len(tests) != len(others) or not all(v not in free(a) and alike(a, b, {w: v}) for a, b in zip(tests, others)):
            return None
        for y, x in (test[1:], test[:0:-1]):
            if v not in free(y) and alike(y[1] if y[0] == "sure" else y, x[1] if x[0] == "sure" else x, {w: v}):
                return x
        return None

    def loop(self, e, context, total):
        """A reduction as it is written: nested loops."""
        _, kind, binders, conditions, body, _ = e
        done, inner, waiting, start, held = self.fresh("done"), context, list(conditions), [], False
        self.repeated |= repeated((*conditions, body))
        item, seen = self.once(binders, conditions), self.fresh("seen")
        if item:
            waiting.pop()
            start.append(f"i64 {seen}_mark = n_blocks; Seen {seen}; {seen}.cap = {seen}.count = {seen}.zero = 0;")
        later = {b[0] for b in binders}
        first = first_hit(kind, binders, body)
        self.put(start)
        # Conditions run as early as they can, in the order they are written, but one that could stop with an error does not leave the place
        # where it is written, because Python might never get to it.
        early = False
        while waiting and home(waiting[0]) is not None and home(waiting[0]) not in later and not free(waiting[0]) & later:
            self.put(f"if (!{self.ex(waiting.pop(0), context)}) goto {done};")
            early = True
        for v, lo, hi in binders:
            low, high = self.ex(lo, inner), self.ex(hi, inner)
            # The steps of an innermost loop that runs to its end are counted at once, so that the C compiler can do several of them together.
            whole = v == binders[-1][0] and kind != "any" and not first and not self.costly(*waiting, body)
            later -= {v}
            only, test = self.pinned(v, lo, hi, [*waiting, body] if kind == "any" and not later else waiting, later, inner)
            by, step, far = self.stride(v, lo, hi, waiting) if test is None else (1, None, False)
            if test is not None:
                whole, value = False, self.fresh("only")
                self.put(f"i64 {value} = {high};", f"if ({low} < {high}) {{")
                with self.branch():
                    self.put(f"{value} = {self.ex(only, inner)};", "}")
                only = value
                if test in waiting:
                    waiting.remove(test)
                else:
                    body = TRUE
            if step is not None:
                waiting.remove(step)
            if whole:
                self.tick(f"span({low}, {high})" + (f" / {by}" if by > 1 else ""))
            self.open(v, lo, hi, low, high, up=not v.endswith("_down"), tick=not whole, by=by, far=far, only=only)
            inner = (*inner, (v, lo, hi))
            while waiting and not free(waiting[0]) & later and (not later or home(waiting[0]) not in (None, *later) or self.harmless(waiting[0], inner)):
                self.put(f"if (!{self.ex(waiting.pop(0), inner)}) continue;")
        if not binders:  # every variable was solved for: one candidate, if its conditions hold
            self.put("do {")
            for c in waiting:
                self.put(f"if (!{self.ex(c, inner)}) break;")
        if item:
            x = self.ex(item, inner)
            self.put(f"if (!unseen(&{seen}, {f'bits_of({x} + 0.0)' if self.type(item) == FLOAT else x})) continue;")
        if kind == "put":
            self.change(total, body, inner)
        else:
            x = self.ex(body, inner)
            self.put(f"if ({x}) {{ {total.name} = 1; goto {done}; }}") if kind == "any" else self.add(total, x)
        if first:  # the first step that qualifies is the smallest one: `break` stops there, and so do we
            self.put(f"goto {done};")
        if not binders:
            self.put("} while (0);")
        for _ in binders:
            held |= self.close()
        if kind == "any" or first or early:
            self.put(f"{done}:;")
            if held:  # leaving early has skipped giving back what the inner loops took
                mark = self.fresh("mark")
                start.append(f"i64 {mark} = n_blocks;")
                self.put(f"release({mark});")
        if item:
            self.put(f"release({seen}_mark);")

    # --- the program --------------------------------------------------------------------------------------------------

    def program(self):
        for name, kind in self.unit.params:
            if isinstance(kind, Array):
                self.globals.append(f"static {C_TYPE[kind.type]} *{name};")
                self.globals.append("static i64 " + ", ".join(f"{name}_n{d}" for d in range(len(kind.sizes))) + ";")
            else:
                self.globals.append(f"static {C_TYPE[self.types[name]]} {name};")
        self.used = self.reachable()
        self.put(self.resets, self.root)
        for step in self.unit.steps:
            name = step[0] if isinstance(step, tuple) else step.name
            if name not in self.used:
                continue
            if not isinstance(step, tuple) and step.kind == "function":
                self.table(step)
                continue
            lines = []
            with self.apart(lines):
                code = self.step(step)
            self.lazily(name, lines, code)
        for k, r in enumerate(self.unit.results):
            if isinstance(r, Array):
                self.wish(r.name)
                cells = " * ".join(self.size(r, d) for d in range(len(r.sizes)))
                self.put(f"if ({r.name}_fail) {self.fail(r.name + '_fail')}", f"for (i64 i = 0; i < {cells}; i++) if ({r.name}_bad && {r.name}_bad[i]) {self.fail(f'{r.name}_bad[i]')}",
                         f"out[{k}].p = {r.name}; out[{k}].type = {'if'.index('f' if r.type == FLOAT else 'i')};",
                         *(f"out[{k}].n[{d}] = {self.size(r, d)};" for d in range(len(r.sizes))))
            else:
                e, t = r
                x = self.ex(e)
                self.put(f"out[{k}].f = {x};" if t == FLOAT else f"out[{k}].i = {x};")
        return self.source()

    def step(self, step):
        """One value or list that the program computes on the way. Returns the C name that says what is wrong with it. That is only cleared once
        all of it is there: nothing that runs in the meantime may read it half made."""
        if not isinstance(step, tuple):
            return self.collect(step) if step.kind == "collected" else self.array(step)
        name, e, t = step
        self.globals.append(f"static {C_TYPE[t]} {name}; static int {name}_bad;")
        self.resets.append(f"{name}_bad = E_ABSENT;")
        bad = self.fresh("bad")
        self.repeated |= repeated((e,))
        self.put(f"{name}_bad = E_ABSENT;", "{")
        with self.Into(self, self.lines, bad):
            self.put(f"{name} = {self.ex(e)};", f"{name}_bad = OK;")
        self.put("}", f"if (0) {{ {bad}: {name}_bad = error; error = OK; }}")
        return f"{name}_bad"

    def array(self, a):
        """A list: every element is computed. One that fails is only an error if the program reads it."""
        sizes, wrong = [self.size(a, d) for d in range(len(a.sizes))], self.fresh("bad")
        self.globals.append(f"static {C_TYPE[a.type]} *{a.name}; static uint8_t *{a.name}_bad; static i64 {', '.join(sizes)}; static int {a.name}_fail;")
        self.resets.append(f"{' = '.join(sizes)} = 0; {a.name}_fail = E_ABSENT; {a.name}_bad = NULL;")
        cells = " * ".join(sizes)
        self.put(f"{a.name}_fail = E_ABSENT; {a.name}_bad = NULL;")
        if a.kind == "sorted":
            self.wish(a.body)
        self.put("{")
        with self.Into(self, self.lines, wrong):
            found = [self.ex(s) for s in a.sizes]
            if a.kind == "sorted":
                self.put(f"if ({a.body}_fail) {self.fail(a.body + '_fail')}" if a.body in self.failing else "",
                         f"for (i64 i = 0; i < {found[0]}; i++) if ({a.body}_bad && {a.body}_bad[i]) {self.fail(f'{a.body}_bad[i]')}" if a.body in self.failing else "",
                         f"for (i64 i = 0; i < {found[0]}; i++) if ({a.body}[i] != {a.body}[i]) {self.fail('E_NAN')}" if a.type == FLOAT else "")
            self.put(f"if ({' * '.join(f'(f64){x}' for x in found)} > {MOST}.0 || {found[-1]} > {MOST}) {self.fail('E_MEMORY')}")
            self.put(*(f"{n} = {x};" for n, x in zip(sizes, found)), f"{a.name} = get(({cells}) * 8);")
            if a.kind == "sorted":
                self.tick(cells)
                self.put(f"sort_{'f64' if a.type == FLOAT else 'bool' if a.type == BOOL else 'i64'}({a.name}, {a.body}, {cells});")
                self.deepest, self.sorts = max(self.deepest, 1), True
            else:
                self.types |= {n: INT for n in sizes}
                self.changed(a, sizes) if a.puts else self.entries(a, a.body, sizes)
            self.put(f"{a.name}_fail = OK;")
        self.put("}", f"if (0) {{ {wrong}: {a.name}_fail = error; error = OK; }}")
        return f"{a.name}_fail"

    def changed(self, a, sizes):
        """A list that loops change here and there. Either they run as they are written and change it entry by entry, or each entry asks for all
        that goes into it, which may have a better answer. First the loops run. If they take many more steps than there are entries and data,
        the two take turns, each time for twice as long."""
        (start, puts), n, cells = a.puts, a.name, " * ".join(sizes)
        t, again, over, done = (self.fresh(x) for x in ("turn", "again", "over", "done"))
        self.put("{", f"i64 {t}_was = until, {t}_mark = n_blocks, {t}_size = patience(16 * ({cells} + items) + 1000), {t}_from; int {t}_asks = 0, {t}_wrong = 0, {t}_tight;",
                 f"{again}: {t}_from = ticks; until = ahead({t}_asks && !{t}_wrong ? allowance({t}_size) : {t}_size); {t}_tight = until == {t}_was;", f"if (!{t}_asks) {{")
        deepest, notes, self.deepest, self.notes = self.deepest, self.notes, 0, []
        with self.branch(), self.Into(self, self.lines, over):
            self.entries(a, start, sizes)
            for kind, e in puts:
                e = self.gathered(kind, e, a.type)
                self.need(e)
                self.put("{")
                self.loop(e, (), Total(f"put {kind}", a.type, n))
                self.put("}")
        first, found, self.deepest, self.notes = self.deepest, self.notes, 0, []
        self.put("} else {")
        with self.branch(), self.Into(self, self.lines, over):
            self.entries(a, a.body, sizes)
        self.notes = notes + (found if first <= self.deepest else self.notes)
        self.deepest = max(deepest, min(first, self.deepest))
        self.put("}", f"until = {t}_was; goto {done};", f"{over}: release({t}_mark); {n}_bad = NULL; until = {t}_was;",
                 f"if (error == E_STOP && !{t}_tight) {{",
                 f"if ({t}_wrong) {{ error = {t}_wrong; goto {self.label}; }}",
                 f"error = OK; {t}_asks = !{t}_asks; if ({t}_size < I64_MAX >> 4) {t}_size = {t}_size * 2 + 1000; goto {again};", "}",
                 # Python stops there as well, unless a number has become too large on the way. Then the entries may still be told one by one.
                 f"if ({t}_asks || passes(error) || error == E_INDEX || error == E_ZERO || error == E_EMPTY || error == E_ROOT) goto {self.label};",
                 f"{t}_wrong = error; error = OK; {t}_asks = 1; {t}_size = 4 * (ticks - {t}_from + {cells}) + 1000; goto {again};", f"{done}:;", "}")

    def gathered(self, kind, e, t):
        """The loops that change a list, but those further in that have nothing to do with the place become one question."""
        _, _, binders, conditions, (_, place, value), _ = e
        k = 1 + max((i for i, b in enumerate(binders) if b[0] in free(place)), default=0)
        outer, inner = binders[:k], binders[k:]
        if not inner or kind == "sum" and t == FLOAT:  # (the order in which floats are added shows)
            return e
        names, own = {b[0] for b in inner}, []
        while len(own) < len(conditions) and home(conditions[len(own)]) not in (None, *names) and not free(conditions[len(own)]) & names:
            own.append(conditions[len(own)])
        value = "reduce", kind, inner, conditions[len(own):], value, {"sum": None, "max": LEAST.get(t), "min": MOST_OF.get(t)}[kind]
        return "reduce", "put", outer, tuple(own), ("put", place, value), None

    def change(self, total, body, context):
        """One change of a list: add to an entry, or put in something smaller or larger."""
        (_, place, value), n, t, kind = body, total.name, total.type, total.kind.split()[1]
        x = self.let(C_TYPE[t], self.ex(value, context))
        end = {"max": LEAST, "min": MOST_OF}.get(kind, {INT: ZERO}).get(t)  # what an inner question says that has found nothing: see `gathered`
        nothing = end if value[0] == "reduce" and (kind == "sum" or value[5] == end) else None
        if nothing:
            self.put(f"if ({x} != {self.ex(nothing)}) {{")
        with self.branch():
            at = self.ex(place, context)
            self.put(f"if (unlikely((u64){at} >= (u64){n}_n0)) {self.fail('E_INDEX')}")
            if kind != "sum":
                self.put(f"if ({x} {'<' if kind == 'min' else '>'} {n}[{at}]) {n}[{at}] = {x};")
            elif t == FLOAT:
                self.put(f"{n}[{at}] += {x};")
                self.held(f"{n}[{at}]")
            else:
                self.put(f"if (unlikely(__builtin_add_overflow({n}[{at}], {x}, &{n}[{at}]))) {self.fail('E_OVERFLOW')}")
        if nothing:
            self.put("}")

    def entries(self, a, body, sizes):
        """Fill a list. A test that is the same for all entries is made once, so that only the entries of one side are computed."""
        cells = " * ".join(sizes)
        if body[0] == "if" and self.settled(body[1]):
            bad, t = self.fresh("bad"), self.fresh()
            self.put(f"int {t} = 0;", "{")
            with self.Into(self, self.lines, bad):
                self.put(f"{t} = {self.ex(body[1])};")
            self.put("}", f"if (0) {{ {bad}: if ({cells}) goto {self.label}; error = OK; }}", f"if ({t}) {{")
            with self.branch():
                self.entries(a, body[2], sizes)
            self.put("} else {")
            with self.branch():
                self.entries(a, body[3], sizes)
            self.put("}")
            return
        covered, self.repeated = self.covered, self.repeated | repeated((body,))
        self.put(f"if ({cells}) {{")
        with self.branch():
            self.need(body)
            context, bad, whole = (), self.fresh("bad"), not self.costly(body)
            if whole:
                self.tick(cells)
            for v, s in zip(a.vars, a.sizes):
                self.open(v, ZERO, tidy(s), high=self.size(a, len(context)), tick=not whole)
                context = (*context, (v, ZERO, tidy(s)))
            place = a.vars[0] if len(a.vars) == 1 else f"{a.vars[0]} * {sizes[1]} + {a.vars[1]}"
            mark = self.fresh("mark")
            self.put(f"i64 {mark} = n_blocks;")
            with self.Into(self, self.lines, bad):
                self.put(f"{a.name}[{place}] = {self.ex(body, context)};", "continue;")
            self.put(f"{bad}: if (passes(error)) goto {self.label};", f"release({mark}); if (!{a.name}_bad) {a.name}_bad = keep({cells});",
                     f"{a.name}_bad[{place}] = error; {a.name}[{place}] = 0; error = OK;")
            for _ in a.vars:
                self.close()
        self.put("}")
        self.covered = covered

    def collect(self, a):
        """A list whose length shows only while it is made."""
        n, bad = a.name, self.fresh("bad")
        self.globals.append(f"static {C_TYPE[a.type]} *{n}; static uint8_t *{n}_bad; static i64 {n}_n0, {n}_cap; static int {n}_fail;")
        self.resets.append(f"{n}_n0 = 0; {n}_fail = E_ABSENT; {n}_bad = NULL;")
        self.need(a.body)
        self.put(f"{n} = get(8); {n}_n0 = {n}_cap = 0; {n}_fail = E_ABSENT;", "{")
        with self.Into(self, self.lines, bad):
            self.loop(a.body, (), Total("list", a.type, n))
        self.put(f"{n}_fail = OK;", "}", f"if (0) {{ {bad}: {n}_fail = error; {n}_n0 = 0; error = OK; }}")
        return f"{n}_fail"

    def calls(self, name):
        """Every call of a recursive function: (arguments, loops around it, inside its own body?)."""
        def visit(e, ranges, own):
            if e[0] == "call" and e[1] == name:
                yield e[2:], ranges, own
            if e[0] == "reduce":
                inner = dict(ranges)
                for v, lo, hi in e[2]:
                    yield from visit(lo, inner, own)
                    yield from visit(hi, inner, own)
                    inner[v] = (lo, hi)
                for x in (*e[3], e[4]):
                    yield from visit(x, inner, own)
                if e[5]:
                    yield from visit(e[5], ranges, own)
                return
            for x in children(e):
                yield from visit(x, ranges, own)
        for key, step in self.steps.items():
            if key not in self.used:
                continue
            if isinstance(step, tuple):
                yield from visit(step[1], {}, False)
            elif step.body is not None and step.kind != "sorted":
                own = step.name == name
                ranges = {} if step.kind == "function" else {v: (ZERO, s) for v, s in zip(step.vars, step.sizes)}
                if step.kind == "function" and not own:
                    ranges = {v: (lo, ("add", hi, ONE)) for v, (lo, hi) in zip(step.vars, self.reach(step))}
                yield from visit(step.body, ranges, own)
        for r in self.unit.results:
            if not isinstance(r, Array):
                yield from visit(r[0], {}, False)

    def reach(self, a):
        """The range of each argument of a recursive function, as far as it is known."""
        if not hasattr(a, "reach"):
            a.reach = ()  # in case the question comes back to this function
            a.reach = [(lo, hi) for lo, hi, _ in self.shape(a)]
        return a.reach

    def reads(self, *found):
        """The steps that expressions read."""
        return {self.owner.get(x[1], x[1]) for e in found for x in walk(e) if x[0] in ("get", "call", "var")} & self.steps.keys()

    def readers(self, name):
        """All steps that need a recursive function, and the function itself."""
        needs = {n: self.reads(*self.made_of(s)) for n, s in self.steps.items()}
        out = {name}
        while more := {n for n, x in needs.items() if x & out} - out:
            out |= more
        return out

    def shape(self, a):
        """For each parameter: smallest and largest argument the table holds, and whether to fill it upwards."""
        out = []
        found, mine = list(self.calls(a.name)), self.readers(a.name)
        steps = {n for n, s in self.steps.items() if n in self.used and (isinstance(s, tuple) or s.kind != "function")}
        inputs = {n for n, k in self.unit.params if isinstance(k, Array)} | steps
        known = {n for n, k in self.unit.params if not isinstance(k, Array)} | steps | {s[1] for n in inputs for s in (self.arrays[n].sizes if n in self.arrays else ()) if s[0] == "var"}
        for d, v in enumerate(a.vars):
            tops, bottoms, up, down = [], [], False, False
            for args, ranges, own in found:
                x = args[d]
                if not own:
                    tops.append(bound(x, ranges, True))
                    bottoms.append(bound(x, ranges, False))
                    continue
                step = combine(poly(x), poly(("var", v)), -1)
                if not step:
                    continue
                c = constant(step)
                if c is not None:
                    up, down = up or c < 0, down or c > 0
                    continue
                high = bound(expression(step), ranges, True)
                low = bound(expression(step), ranges, False)
                if high is not None and (constant(poly(high)) or 0) < 0:
                    up = True
                elif low is not None and (constant(poly(low)) or 0) > 0:
                    down = True
                    tops.append(bound(x, ranges, True))
                    if tops[-1] and v in free(tops[-1]):
                        tops.pop()
                else:
                    up = True
            if down and not up:
                # f(i) needs f(i + 1): the end is where the body says `i == n` or `i >= n`.
                for e in walk(a.body):
                    if e[0] in ("eq", "le", "lt", "ne") and ("var", v) in e[1:]:
                        other = e[2] if e[1] == ("var", v) else e[1]
                        tops.append(other)
            # What the function itself helps to make cannot tell how large its table has to be.
            tops = [t for t in tops if t is not None and free(t) <= known and tables(t) <= inputs and not self.reads(t) & mine]
            bottoms = [b for b in bottoms if b is not None and free(b) <= known]
            if not tops:
                # The arguments come from the data: the largest one of a list that is there already will do.
                for args, ranges, own in found:
                    if not own and len(ranges) == 1 and tables(args[d]) <= inputs and not any(x[0] == "reduce" for x in walk(args[d])):
                        (w, (lo, hi)), = ranges.items()
                        top = "reduce", "max", ((w, lo, ("min2", hi, ("add", lo, FEW))),), (), args[d], ("int", -1)  # the loop may end long before hi
                        if not free(args[d]) - known - {w} and not (free(lo) | free(hi)) - known and not self.reads(top) & mine:
                            tops.append(top)
            if not tops:
                tops = [("int", 1023)]
            tops = [t if not tables(t) else ("try", t, ("int", -1)) for t in tops]
            top, bottom = tops[0], ZERO
            for t in tops[1:]:
                top = ("max2", top, t) if t != top else top
            # The table starts at 0 unless a call says otherwise; anything below it is computed when it is asked for.
            for b in bottoms:
                if (constant(poly(b)) or 0) < 0:
                    bottom = ("int", max(-64, min(constant(poly(b)), bottom[1])))
            out.append((tidy(bottom), tidy(top), not (down and not up)))
        return out

    def straight(self, a):
        """Does a function call itself once at most, and do nothing else that takes long? Then it is computed again as fast as it is looked up, and
        Python, unless it was told to keep the results, takes as many steps."""
        def calls(e):
            if e[0] == "reduce":
                return 2 if steps(e) > 16 else 0
            if e[0] == "if":
                return calls(e[1]) + max(calls(e[2]), calls(e[3]))
            return sum(map(calls, children(e))) + (e[0] == "call") + (e[0] == "call" and e[1] != a.name)
        return not a.remembers and len(a.vars) <= 4 and calls(a.body) <= 1

    def table(self, a):
        """A recursive function: its results are kept in a table, or by argument when they do not fit in one."""
        shape = self.shape(a)
        self.repeated |= repeated((a.body,))
        a.reach = [(lo, hi) for lo, hi, _ in shape]
        a.lows = tuple(lo for lo, _, _ in shape)
        a.sizes = [("sub", ("add", hi, ONE), lo) for lo, hi, _ in shape]
        ctype, n, sizes = C_TYPE[a.type], a.name, [self.size(a, d) for d in range(len(shape))]
        cells, many = " * ".join(sizes), " * ".join(f"(f64){x}" for x in sizes)
        params, given = ", ".join(f"i64 {v}" for v in a.vars), ", ".join(a.vars)
        self.globals += [f"static i64 {n}_low{d}, {x};" for d, x in enumerate(sizes)]
        self.globals += [f"static {ctype} *{n}; static uint8_t *{n}_state; static Memo {n}_memo = {{.width = {len(a.vars)}}}; static Arena {n}_arena;",
                         f"static i64 {n}_open, {n}_calls, {n}_work, {n}_total, {n}_most; static int {n}_ready, {n}_busy;",
                         f"static int {n}_slow({params}, {ctype} *result);"]
        self.resets.append(f"{' = '.join(sizes)} = {' = '.join(f'{n}_low{d}' for d in range(len(shape)))} = 0; {n}_open = -1; {n}_ready = 1; {n}_busy = 0; "
                           f"{n}_calls = {n}_work = {n}_total = 0; {n}_memo.cap = {n}_memo.count = 0;")
        # Python computes only the results it is asked for. So does this, until it has been asked for so many that filling the whole table in
        # order is no waste. Then the optimiser's version runs, which needs that order. If some entries take too long, filling it stops.
        context = tuple((v, lo, ("add", hi, ONE)) for v, (lo, hi, _) in zip(a.vars, shape))
        skip, mark, fill, body, size = self.fresh("skip"), self.fresh("mark"), [], [], []
        cell, inside = self.cell(a, a.vars)
        questions = self.planner.questions if self.planner else 0
        with self.apart(fill):
            self.building, self.building_vars = {n}, set(a.vars)
            self.put(f"i64 {n}_mark = n_blocks, before = limit, was = until; int all = 0; filling++; {n}_busy++; {n}_ready = 1;",
                     f"limit = depth + 64; until = ahead(allowance(2 * {n}_total + ({cells}) * 8 + 1000));")
            for d, (v, (lo, hi, up)) in enumerate(zip(a.vars, shape)):
                self.open(v, lo, ("add", hi, ONE), f"{n}_low{d}", f"{n}_low{d} + {sizes[d]}", up=up)
            self.put(f"if ({n}_state[{cell}]) continue;", f"i64 {mark} = n_blocks;")
            with self.Into(self, self.lines, skip):
                self.put(f"{n}[{cell}] = {self.ex(a.body, context)};", f"{n}_state[{cell}] = 1; continue;")
            self.put(f"{skip}: if (error == E_STOP) goto failed;", f"{n}_state[{cell}] = passes(error) ? 2 : 16 + error; error = OK; release({mark});")
            for _ in a.vars:
                self.close()
            self.put("all = 1;", f"failed: error = OK; release({n}_mark); limit = before; until = was; {n}_busy--; filling--;",
                     f"if (!all) {{ {n}_ready = 0; {n}_calls = {n}_work = 0; {n}_most = {n}_most * 4 + 64; }}")
            self.building, self.building_vars = set(), set()
        self.functions.append((f"static void {n}_fill(void) {{", fill))
        # With a faster way at hand, the steps of the loops count: they must not cost more than filling the table. Without one, only a small part
        # of the table may be done twice.
        faster, straight = self.planner is not None and self.planner.questions > questions, self.straight(a)
        with self.apart(body, planner=Hoister(self, counts=False)):
            self.put(f"*result = {self.ex(a.body)};", "return 0;", "failed: return 1;")
        self.functions.append((f"static int {n}_body({params}, {ctype} *result) {{", body))
        # How large the table is may depend on something that is not there yet. Until it is, each result is kept by argument.
        with self.apart(size, planner=None):
            self.asking = False
            self.put(f"Arena *outside = use(&{n}_arena);", "{")
            ends = [(self.ex(lo), self.ex(hi)) for lo, hi, _ in shape]
            self.put(*(f"{n}_low{d} = {low}; {x} = {high} - {n}_low{d} + 1; if ({x} < 0) {x} = 0;" for d, (x, (low, high)) in enumerate(zip(sizes, ends))), "}",
                     f"{n}_open = 0; if ({many} > {TABLE}.0 || {many} * 36 > room()) {' = '.join(sizes)} = 0;",
                     f"{n} = get(({cells}) * 8); {n}_state = keep({cells}); {n}_ready = !({cells}); {n}_most = patience(64 + ({cells}) {'* 8' if faster else '/ 4' if straight else '/ 32'});",
                     f"if (0) {{ failed: {n}_open = error == E_STOP ? -1 : passes(error) ? made : 0; error = OK; }}", "arena = outside;")
            self.asking = True
        self.functions.append((f"static void {n}_size(void) {{", size))
        store, load = ("bits_of(*result)", "from_bits(old)") if ctype == "f64" else ("*result", "old")
        if straight:
            self.globals.append(f"static Recent {n}_recent;")
            self.resets.append(f"memset({n}_recent.used, 0, 64);")
            recall = f"if (cell < 0 && !{n}_busy) {{ int found; old = *recent_slot(&{n}_recent, key, {len(a.vars)}, &found); if (found) {{ *result = {load}; return 0; }} }}"
            remember, blame = f"if (top) recent_add(&{n}_recent, key, {len(a.vars)}, {store});", ""
        else:
            recall = f"if (!known) {{ known = memo_get(&{n}_memo, key, &old); if (known == 1) {{ *result = {load}; return 0; }} }}"
            remember, blame = f"memo_add(&{n}_memo, key, {store}, 1);", f"else if (code) memo_add(&{n}_memo, key, 0, code);"
        self.functions.append((f"static int {n}_slow({params}, {ctype} *result) {{", [
            f"if (unlikely({n}_open && {n}_open != made)) {n}_size();",
            f"i64 key[] = {{{given}}}, old = 0, cell = {inside} ? {cell} : -1;",
            f"int known = cell >= 0 ? {n}_state[cell] : 0; if (known == 1) {{ *result = {n}[cell]; return 0; }}",
            recall,
            "if (known >= 16) { error = known - 16; return 1; }",
            "if (known == 2 && filling) { error = E_LATER; return 1; }",
            f"i64 before = limit, from = ticks, others = nested; int top = !{n}_busy, bad = 1; nested = 0;",
            f"if (top) {{ {n}_busy = 1; limit = filling && depth + 20000 < deepest ? depth + 20000 : deepest; }}",
            "if (++ticks > until) error = E_STOP;",
            "else if (++depth > limit || (char *)__builtin_frame_address(0) < lowest) { error = depth > deepest || !filling ? E_DEPTH : E_LATER; depth--; }",
            f"else if (!{n}_ready && cell >= 0 && {f'{n}_work' if faster else f'{n}_calls++'} > {n}_most) {{ error = E_BUDGET; spent = &{n}_work; depth--; }}",
            f"else {{ bad = {n}_body({given}, result); depth--; }}",
            f"i64 all = ticks - from, own = all - nested; nested = others + all; {n}_total += own; if (cell >= 0) {n}_work += own;",
            f"if (top) {{ {n}_busy = 0; limit = before; }}",
            f"if (top && bad && error == E_BUDGET && spent == &{n}_work) {{ error = OK; {n}_fill(); nested = others + ticks - from; return {n}_slow({given}, result); }}",
            f"if (!bad) {{ if (cell >= 0) {{ {n}[cell] = *result; {n}_state[cell] = 1; }} else {remember} return 0; }}",
            "/* A failure is remembered too, unless it only shows that it was too early or too deep to tell. */",
            "int code = error == E_LATER || error == E_ABSENT ? 2 : !passes(error) && (error != E_DEPTH || depth < deepest / 2) ? 16 + error : 0;",
            f"if (code && cell >= 0) {n}_state[cell] = code; {blame}",
            "return 1;"]))

    def source(self):
        from importlib.resources import files
        head = files(__package__).joinpath("runtime.h").read_text()
        params = ["items = 0;"]
        for i, (name, kind) in enumerate(self.unit.params):
            if isinstance(kind, Array):
                params += [f"{name} = in[{i}].p;", *(f"{name}_n{d} = in[{i}].n[{d}];" for d in range(len(kind.sizes))), f"items += {' * '.join(self.size(kind, d) for d in range(len(kind.sizes)))};"]
            else:
                params.append(f"{name} = in[{i}].{'f' if self.types[name] == FLOAT else 'i'};")
        out = [head, *self.globals]
        for title, lines in self.functions:
            out += [title, *lines, "}"]
        if not self.odd:
            floats = [name for name, kind in self.unit.params if (kind.type if isinstance(kind, Array) else self.types[name]) == FLOAT]
            for name in floats:
                a = self.arrays.get(name)
                cells = " * ".join(self.size(a, d) for d in range(len(a.sizes))) if a else ""
                params.append(f"for (i64 i = 0; i < {cells}; i++) if (!isfinite({name}[i])) return E_ODD;" if a else f"if (!isfinite({name})) return E_ODD;")
        out += ["typedef struct { void *p; i64 n[2]; i64 i; f64 f; i64 type; } Cell;", "typedef struct { Cell *in, *out; int result; } Job;",
                "static int compute(Cell *in, Cell *out) {", *params, *self.main, "return OK;", "failed: return error ? error : E_INDEX;", "}",
                # A deep recursion needs a deep stack, which costs nothing until it is used.
                "static void *job(void *j) {", "  arena = &passing; lowest = (char *)__builtin_frame_address(0) - ((i64)1 << stack_bits) + (1 << 20);",
                "  ((Job *)j)->result = setjmp(escape) ? E_MEMORY : compute(((Job *)j)->in, ((Job *)j)->out); return NULL;", "}",
                "int naiv_run(Cell *in, Cell *out) {", "  error = OK; depth = fallbacks = filling = ticks = nested = 0; until = I64_MAX; made = 1;",
                "  Job j = {in, out, 0}; pthread_t t; pthread_attr_t a;",
                "  for (int bits = 31; bits >= 24; bits--) { /* the deepest stack that the system gives */",
                "    pthread_attr_init(&a); stack_bits = bits; limit = deepest = ((i64)1 << bits) / 2048;",
                "    if (pthread_attr_setstacksize(&a, (size_t)1 << bits) || pthread_create(&t, &a, job, &j)) continue;",
                "    pthread_join(t, NULL); return j.result;", "  }", "  return E_MEMORY;", "}", "void naiv_free(void) { release_all(); }", "i64 naiv_fallbacks(void) { return fallbacks; }"]
        return "\n".join(x for x in flat(out) if x) + "\n"


def written_depth(unit, used):
    """How many loops around one another the program has as it is written."""
    def depth(e):
        if e[0] == "reduce":
            loops = sum(moves(lo, hi) and v not in unit.linear for v, lo, hi in e[2])
            return max(loops + max(map(depth, (*e[3], e[4]))), depth(e[5]) if e[5] else 0)
        return max(map(depth, children(e)), default=0)
    most = 0
    for s in unit.steps:
        if (s[0] if isinstance(s, tuple) else s.name) not in used:
            continue
        if isinstance(s, tuple):
            most = max(most, depth(s[1]))
        elif s.kind == "sorted":
            most = max(most, 1)
        elif s.body is not None:
            most = max(most, s.loops or len(s.vars) + depth(s.body))
    return max([most, *(depth(r[0]) for r in unit.results if not isinstance(r, Array))])


def names_of(wanted):
    """All names in a list of what is needed."""
    return {n for w in wanted for n in ([w] if isinstance(w, str) else names_of([*w[1], *w[2]]))}


def flat(lines):
    for l in lines:
        if isinstance(l, list):
            yield from flat(l)
        else:
            yield l


__all__ = ["Gen"]
