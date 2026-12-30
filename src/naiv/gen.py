"""Core expressions -> C.

Every value is checked as Python would check it: an index outside a list, a division by zero, or a result above 64 bits sets
`error` and jumps to the label of the value being computed. Nothing is ever silently wrong.
"""
from __future__ import annotations

from collections import namedtuple

from .core import ONE, ZERO, bound, children, combine, constant, expression, free, moves, poly, tables, tidy, walk
from .front import BOOL, FLOAT, INT, Array, Unit
from .plan import Loop

Total = namedtuple("Total", "kind type name")  # what a reduction has found so far; for min and max, name_any says if anything

C_TYPE = {INT: "i64", FLOAT: "f64", BOOL: "int", "text": "i64"}
COMPARE = {"lt": "<", "le": "<=", "eq": "==", "ne": "!=", "flt": "<", "fle": "<=", "feq": "==", "fne": "!="}
FLOATS = {"float", "float_", "exact", "ratio", "fpow", "fadd", "fsub", "fmul", "div", "fneg", "fabs", "fmin2", "fmax2", "sqrt"}
CHECKED = {"add": "add", "sub": "sub", "mul": "mul"}
MOST = 1 << 34  # entries in one list
TABLE = 1 << 26  # entries in the table of a recursive function; beyond that each result is kept when it is asked for


class Gen:
    def __init__(self, unit: Unit, planner=None):
        self.unit, self.planner = unit, planner
        self.types = {n: k for n, k in unit.params if isinstance(k, str)} | {n: "text" for n, k in unit.params if isinstance(k, tuple)}
        self.arrays = unit.arrays
        self.globals, self.functions, self.main = [], [], []
        self.lines = self.main
        self.count = 0
        self.label = "failed"
        self.lets = set()  # scalars computed beforehand; one that failed is an error only where the program reads it
        self.failing = set()  # lists made by the program, whose length may have failed
        self.loops = []  # the C loops around the code being written
        self.prologue = []  # lines that run before the current statement
        self.building, self.building_vars = set(), set()  # the recursive function whose table is being filled
        self.notes = []  # what the optimiser did, for `naiv check`
        self.sorts = False  # whether anything is sorted
        self.odd = False  # whether infinities and nans are allowed in the data
        self.deepest = 0  # most loops around one another that the compiled program runs, when all goes well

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
        k = e[0]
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
        if k == "bool":
            return "1" if e[1] else "0"
        if k == "var":
            if e[1] in self.lets:
                self.put(f"if (unlikely({e[1]}_bad)) {self.fail(e[1] + '_bad')}")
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
            return self.let("f64", f"{a} {'+-*'[('fadd', 'fsub', 'fmul').index(k)]} {b}")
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
            return t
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
            self.put(f"{t} = {self.ex(e[2], context)};", "}")
            return t
        if k == "if":
            test, t = self.ex(e[1], context), self.fresh()
            self.put(f"{C_TYPE[self.type(e)]} {t};", f"if ({test}) {{")
            self.put(f"{t} = {self.ex(e[2], context)};", "} else {")
            self.put(f"{t} = {self.ex(e[3], context)};", "}")
            return t
        if k == "get":
            return self.element(e, context)
        if k == "call":
            return self.recall(e, context)
        if k == "reduce":
            total = self.accumulator(e)
            if not (self.planner and self.planner.into(e, context, total)):
                self.loop(e, context, total)
            return self.finish(total, e[5], context)
        if k == "fkey":
            a = self.ex(e[1], context)
            self.put(f"if (unlikely({a} != {a})) {self.fail('E_INDEX')}")
            return self.let("i64", f"float_key({a})")
        raise AssertionError(e)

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

    def open(self, v, lo, hi, low=None, high=None, context=(), up=True):
        """Start a loop over v; the bounds may have been computed already."""
        low, high = low or self.ex(lo, context), high or self.ex(hi, context)
        before = []
        self.put(before, f"for (i64 {v} = {low}; {v} < {high}; {v}++) {{" if up else f"for (i64 {v} = {high} - 1; {v} >= {low}; {v}--) {{")
        self.loops.append(Loop(v, lo, hi, up, before))
        if self.planner:
            self.deepest = max(self.deepest, sum(moves(l.low, l.high) for l in self.loops))

    def close(self, release=True):
        """End a loop, and give back the memory taken since it began unless something made in it is still needed."""
        self.put("}")
        before = self.loops.pop().before
        if before and release:
            mark = self.fresh("mark")
            before.insert(0, f"i64 {mark} = n_blocks;")
            self.put(f"release({mark});")

    def accumulator(self, e, name=None):
        kind = e[1]
        t = "int" if kind == "any" else self.type(e[4])
        total = Total(kind, t, name or self.fresh("total"))
        ctype = "int" if kind == "any" else "i128" if kind == "sum" and t != FLOAT else C_TYPE[t]
        self.put(f"{ctype} {total.name} = 0;" + (f" int {total.name}_any = 0;" if kind in ("min", "max") else ""))
        return total

    def add(self, total, x):
        """Count one more value in."""
        n = total.name
        if total.kind == "any":
            self.put(f"{n} = 1;")
        elif total.kind == "sum":
            self.put(f"{n} += {x};")
        elif total.kind == "list":
            self.put(f"if ({n}_n0 == {n}_cap) {{ {C_TYPE[total.type]} *more = keep((({n}_cap = {n}_cap * 2 + 16)) * 8); memcpy(more, {n}, {n}_n0 * 8); {n} = more; }}", f"{n}[{n}_n0++] = {x};")
        else:
            self.put(f"if (!{n}_any || {x} {'<' if total.kind == 'min' else '>'} {n}) {{ {n} = {x}; {n}_any = 1; }}")

    def add_product(self, total, amount, factor, outer, context):
        """Add a C expression times a constant times an expression of the outer variables."""
        if total.kind == "any":
            self.put(f"if ({amount} > 0) {total.name} = 1;")
            return
        t = self.fresh()
        self.put(f"i128 {t} = {amount};")
        for x in (factor, outer):
            if x is not None and x != ONE:
                self.put(f"if (__builtin_mul_overflow({t}, (i128){self.ex(x, context)}, &{t})) goto {self.label};")
        self.put(f"if (__builtin_add_overflow({total.name}, {t}, &{total.name})) goto {self.label};")

    def merge(self, total, part):
        n, p = total.name, part.name
        if total.kind == "any":
            self.put(f"{n} |= {p};")
        elif total.kind == "sum":
            self.put(f"{n} += {p};" if total.type == FLOAT else f"if (__builtin_add_overflow({n}, {p}, &{n})) goto {self.label};")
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
            self.put(f"i128 {t} = {names[0]};", *(f"if (__builtin_mul_overflow({t}, {n}, &{t})) goto {self.label};" for n in names[1:]))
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
        if total.kind in ("min", "max"):
            self.put(f"if (!{n}_any) {{")
            self.put(f"{n} = {self.ex(default, context)};" if default else self.fail("E_EMPTY"))
            self.put("}")
        return n

    def harmless(self, e, context):
        """Certain not to stop with an error, apart from overflow."""
        k = e[0]
        if k in ("call", "reduce", "div", "ratio", "exact", "fpow", "stop", "sqrt", "fkey") or k in ("floordiv", "mod") and not (e[2][0] == "int" and e[2][1]):
            return False
        if k == "get":
            a = self.arrays[e[1]]
            if a.kind in ("list", "collected") or not all(self.inside(i, a, d, context) for d, i in enumerate(e[2:])):
                return False
        return all(self.harmless(x, context) for x in children(e))

    def loop(self, e, context, total):
        """A reduction exactly as it is written: nested loops."""
        _, kind, binders, conditions, body, _ = e
        done, inner, waiting = self.fresh("done"), context, list(conditions)
        later = {b[0] for b in binders}
        for v, lo, hi in binders:
            self.open(v, lo, hi, context=inner, up=not v.endswith("_down"))
            inner = (*inner, (v, lo, hi))
            later -= {v}
            # Conditions run as early as they can, in the order they are written. One that could stop with an error is not moved out of
            # the loop it is written in, because Python might never get to it.
            while waiting and not free(waiting[0]) & later and (not later or (v, waiting[0]) in self.unit.written or self.harmless(waiting[0], inner)):
                self.put(f"if (!{self.ex(waiting.pop(0), inner)}) continue;")
        if not binders:  # every variable was solved for: one candidate, if its conditions hold
            self.put("do {")
            for c in waiting:
                self.put(f"if (!{self.ex(c, inner)}) break;")
        x = self.ex(body, inner)
        self.put(f"if ({x}) {{ {total.name} = 1; goto {done}; }}") if kind == "any" else self.add(total, x)
        # The first step that qualifies is the smallest one: `break` stops there, and so do we.
        first = kind in ("min", "max") and len(binders) == 1 and (kind == "max") == binders[0][0].endswith("_down") and body[0] in ("var", "add") \
            and constant(combine(poly(body), poly(("var", binders[0][0])), -1)) is not None
        if first:
            self.put(f"goto {done};")
        if not binders:
            self.put("} while (0);")
        for _ in binders:
            self.close()
        if kind == "any" or first:
            self.put(f"{done}:;")

    # --- the program --------------------------------------------------------------------------------------------------

    def program(self):
        for name, kind in self.unit.params:
            if isinstance(kind, Array):
                self.globals.append(f"static {C_TYPE[kind.type]} *{name};")
                self.globals.append("static i64 " + ", ".join(f"{name}_n{d}" for d in range(len(kind.sizes))) + ";")
            else:
                self.globals.append(f"static {C_TYPE[self.types[name]]} {name};")
        for step in self.unit.steps:
            self.statement()
            if isinstance(step, tuple):
                name, e, t = step
                self.types[name] = t
                self.globals.append(f"static {C_TYPE[t]} {name}; static int {name}_bad;")
                bad = self.fresh("bad")
                self.put(f"{name} = 0; {name}_bad = 0;", "{")
                with self.Into(self, self.lines, bad):
                    self.put(f"{name} = {self.ex(e)};")
                self.put("}", f"if (0) {{ {bad}: {name}_bad = error; error = OK; }}")
                self.lets.add(name)
            elif step.kind == "function":
                self.table(step)
            elif step.kind == "collected":
                self.collect(step)
            else:
                self.array(step)
        for k, r in enumerate(self.unit.results):
            self.statement()
            if isinstance(r, Array):
                cells = " * ".join(self.size(r, d) for d in range(len(r.sizes)))
                self.put(f"if ({r.name}_fail) {self.fail(r.name + '_fail')}", f"for (i64 i = 0; i < {cells}; i++) if ({r.name}_bad && {r.name}_bad[i]) {self.fail(f'{r.name}_bad[i]')}",
                         f"out[{k}].p = {r.name}; out[{k}].type = {'if'.index('f' if r.type == FLOAT else 'i')};",
                         *(f"out[{k}].n[{d}] = {self.size(r, d)};" for d in range(len(r.sizes))))
            else:
                e, t = r
                x = self.ex(e)
                self.put(f"out[{k}].f = {x};" if t == FLOAT else f"out[{k}].i = {x};")
        return self.source()

    def statement(self):
        """Start a new statement, with a new place for what it wants computed beforehand."""
        self.prologue = []
        self.put(self.prologue)

    def array(self, a):
        """A list: every element is computed. One that fails is only an error if the program reads it."""
        sizes, wrong = [self.size(a, d) for d in range(len(a.sizes))], self.fresh("bad")
        self.globals.append(f"static i64 {', '.join(sizes)}; static int {a.name}_fail;")
        self.put(*(f"{n} = 0;" for n in sizes), f"{a.name}_fail = 0;", "{")
        with self.Into(self, self.lines, wrong):
            found = [self.ex(s) for s in a.sizes]
        self.put(*(f"{n} = {x};" for n, x in zip(sizes, found)), "}", f"if (0) {{ {wrong}: {a.name}_fail = error; error = OK; }}")
        self.failing.add(a.name)
        cells = " * ".join(sizes)
        self.globals.append(f"static {C_TYPE[a.type]} *{a.name}; static uint8_t *{a.name}_bad;")
        self.put(f"if ({' > ' + str(MOST) + ' || '}{sizes[0]} > {MOST}) {self.fail('E_MEMORY')}".replace("( > " + str(MOST) + " || ", "("),
                 f"{a.name} = get(({cells}) * 8); {a.name}_bad = NULL;")
        if a.kind == "sorted":
            if a.body in self.failing:
                self.put(f"if ({a.body}_fail) {{ {a.name}_fail = {a.body}_fail; {sizes[0]} = 0; }}",
                         f"for (i64 i = 0; i < {sizes[0]}; i++) if ({a.body}_bad && {a.body}_bad[i]) {{ {a.name}_fail = {a.body}_bad[i]; {sizes[0]} = 0; }}")
            self.put(f"sort_{'f64' if a.type == FLOAT else 'i64'}({a.name}, {a.body}, {cells});")
            self.deepest, self.sorts = max(self.deepest, 1), True
            return
        self.types |= {n: INT for n in sizes}
        context, bad = (), self.fresh("bad")
        for v, s in zip(a.vars, a.sizes):
            self.open(v, ZERO, tidy(s), high=self.size(a, len(context)))
            context = (*context, (v, ZERO, tidy(s)))
        at = a.vars[0] if len(a.vars) == 1 else f"{a.vars[0]} * {sizes[1]} + {a.vars[1]}"
        with self.Into(self, self.lines, bad):
            self.put(f"{a.name}[{at}] = {self.ex(a.body, context)};", "continue;")
        self.put(f"{bad}: if (!{a.name}_bad) {a.name}_bad = keep({cells}); {a.name}_bad[{at}] = error; error = OK;")
        for _ in a.vars:
            self.close()

    def collect(self, a):
        """A list whose length shows only while it is made."""
        n, bad = a.name, self.fresh("bad")
        self.globals.append(f"static {C_TYPE[a.type]} *{n}; static uint8_t *{n}_bad; static i64 {n}_n0, {n}_cap; static int {n}_fail;")
        self.put(f"{n} = get(8); {n}_bad = NULL; {n}_n0 = {n}_cap = 0; {n}_fail = 0;", "{")
        with self.Into(self, self.lines, bad):
            self.loop(a.body, (), Total("list", a.type, n))
        self.put("}", f"if (0) {{ {bad}: {n}_fail = error; {n}_n0 = 0; error = OK; }}")
        self.failing.add(n)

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
        for step in self.unit.steps:
            if isinstance(step, tuple):
                yield from visit(step[1], {}, False)
            elif step.body is not None and step.kind != "sorted":
                own = step.name == name
                ranges = {} if step.kind == "function" else {v: (ZERO, s) for v, s in zip(step.vars, step.sizes)}
                if step.kind == "function" and not own:
                    ranges = {v: (lo, ("add", hi, ONE)) for v, (lo, hi) in zip(step.vars, getattr(step, "reach", ()))}
                yield from visit(step.body, ranges, own)
        for r in self.unit.results:
            if not isinstance(r, Array):
                yield from visit(r[0], {}, False)

    def shape(self, a):
        """For each parameter: smallest and largest argument the table holds, and whether to fill it upwards."""
        out = []
        found = list(self.calls(a.name))
        known = self.types.keys() | {s[1] for x in self.arrays.values() for s in x.sizes if s[0] == "var"}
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
            tops = [t for t in tops if t is not None and free(t) <= known]
            bottoms = [b for b in bottoms if b is not None and free(b) <= known]
            if not tops:
                # The arguments come from the data: the largest one of a list that is there already will do.
                inputs = {n for n, k in self.unit.params if isinstance(k, Array)}
                for args, ranges, own in found:
                    if not own and len(ranges) == 1 and tables(args[d]) <= inputs and not any(x[0] == "reduce" for x in walk(args[d])):
                        (w, (lo, hi)), = ranges.items()
                        if not free(args[d]) - known - {w} and not (free(lo) | free(hi)) - known:
                            tops.append(("reduce", "max", ((w, lo, hi),), (), args[d], ("int", -1)))
            if not tops:
                tops = [("int", 1023)]
            top, bottom = tops[0], ZERO
            for t in tops[1:]:
                top = ("max2", top, t) if t != top else top
            # The table starts at 0 unless a call says otherwise; anything below it is computed when it is asked for.
            for b in bottoms:
                if (constant(poly(b)) or 0) < 0:
                    bottom = ("int", max(-64, min(constant(poly(b)), bottom[1])))
            out.append((tidy(bottom), tidy(top), not (down and not up)))
        return out

    def table(self, a):
        """Fill the table of a recursive function in an order where each entry finds what it needs."""
        shape = self.shape(a)
        a.reach = [(lo, hi) for lo, hi, _ in shape]
        a.lows = tuple(lo for lo, _, _ in shape)
        a.sizes = [("sub", ("add", hi, ONE), lo) for lo, hi, _ in shape]
        ctype, n = C_TYPE[a.type], a.name
        # Without a size there is no table, and every result is computed when it is asked for.
        self.globals += [f"static i64 {n}_low{d}, {self.size(a, d)};" for d in range(len(shape))]
        self.put(*(f"{n}_low{d} = {self.size(a, d)} = 0;" for d in range(len(shape))), "{")
        wrong = self.fresh("bad")
        with self.Into(self, self.lines, wrong):
            ends = [(self.ex(lo), self.ex(hi)) for lo, hi, _ in shape]
        self.put(*(f"{n}_low{d} = {low}; {self.size(a, d)} = {high} - {n}_low{d} + 1; if ({self.size(a, d)} < 0) {self.size(a, d)} = 0;" for d, (low, high) in enumerate(ends)), "}",
                 f"if (0) {{ {wrong}: error = OK; }}")
        cells = " * ".join(self.size(a, d) for d in range(len(shape)))
        self.globals.append(f"static {ctype} *{n}; static uint8_t *{n}_state; static Memo {n}_memo = {{.width = {len(a.vars)}}};")
        self.globals.append(f"static int {n}_slow({', '.join(f'i64 {v}' for v in a.vars)}, {ctype} *result);")
        self.put(f"if ((f64){' * (f64)'.join(self.size(a, d) for d in range(len(shape)))} > {TABLE}.0) {' '.join(f'{self.size(a, d)} =' for d in range(len(shape)))} 0;",
                 f"{n} = get(({cells}) * 8); {n}_state = zeroed({cells}); {n}_memo.cap = {n}_memo.count = 0;")
        # The definition itself, for arguments outside the table and for entries that failed.
        slow = []
        with self.Into(self, slow, "failed"):
            planner, self.planner, loops, self.loops = self.planner, None, self.loops, []
            keys = ", ".join(a.vars)
            store = "bits_of(*result)" if ctype == "f64" else "*result"
            load = "from_bits(*seen)" if ctype == "f64" else "*seen"
            self.put(f"i64 key[] = {{{keys}}}; i64 *seen = memo_find(&{n}_memo, key);", f"if (seen) {{ *result = {load}; return 0; }}",
                     f"if (++depth > deepest) {self.fail('E_DEPTH')}")
            self.put(f"*result = {self.ex(a.body)};", "depth--;", f"memo_add(&{n}_memo, key, {store});", "return 0;", "failed: depth--; return 1;")
            self.planner, self.loops = planner, loops
        self.functions.append((f"static int {n}_slow({', '.join(f'i64 {v}' for v in a.vars)}, {ctype} *result) {{", slow))
        context = tuple((v, lo, ("add", hi, ONE)) for v, (lo, hi, _) in zip(a.vars, shape))
        skip = self.fresh("skip")
        self.building, self.building_vars = {a.name}, set(a.vars)
        for d, (v, (lo, hi, up)) in enumerate(zip(a.vars, shape)):
            self.open(v, lo, ("add", hi, ONE), f"{n}_low{d}", f"{n}_low{d} + {self.size(a, d)}", up=up)
        cell, _ = self.cell(a, a.vars)
        with self.Into(self, self.lines, skip):
            self.put(f"{n}[{cell}] = {self.ex(a.body, context)};", f"{n}_state[{cell}] = 1; continue;")
        self.put(f"{skip}: error = OK; {n}_state[{cell}] = 2;")
        for _ in a.vars:
            self.close()
        self.building, self.building_vars = set(), set()

    def source(self):
        from importlib.resources import files
        head = files(__package__).joinpath("runtime.h").read_text()
        params = []
        for i, (name, kind) in enumerate(self.unit.params):
            if isinstance(kind, Array):
                params += [f"{name} = in[{i}].p;", *(f"{name}_n{d} = in[{i}].n[{d}];" for d in range(len(kind.sizes)))]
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
                "static void *job(void *j) { ((Job *)j)->result = setjmp(escape) ? E_MEMORY : compute(((Job *)j)->in, ((Job *)j)->out); return NULL; }",
                "int naiv_run(Cell *in, Cell *out) {", "  error = OK; depth = 0; fallbacks = 0;", "  Job j = {in, out, 0}; pthread_t t; pthread_attr_t a;",
                "  for (int bits = 32; bits >= 24; bits--) { /* the deepest stack that the system gives */",
                "    pthread_attr_init(&a); deepest = ((i64)1 << bits) / 2048;",
                "    if (pthread_attr_setstacksize(&a, (size_t)1 << bits) || pthread_create(&t, &a, job, &j)) continue;",
                "    pthread_join(t, NULL); return j.result;", "  }", "  return E_MEMORY;", "}", "void naiv_free(void) { release_all(); }", "i64 naiv_fallbacks(void) { return fallbacks; }"]
        return "\n".join(flat(out)) + "\n"


def written_depth(unit):
    """How many loops around one another the program has as it is written."""
    def depth(e):
        if e[0] == "reduce":
            loops = sum(moves(lo, hi) and v not in unit.linear for v, lo, hi in e[2])
            return loops + max(map(depth, (*e[3], e[4])), default=0)
        return max(map(depth, children(e)), default=0)
    most = 0
    for s in unit.steps:
        if isinstance(s, tuple):
            most = max(most, depth(s[1]))
        elif s.kind == "sorted":
            most = max(most, 1)
        elif s.body is not None:
            most = max(most, s.loops or len(s.vars) + depth(s.body))
    return max([most, *(depth(r[0]) for r in unit.results if not isinstance(r, Array))])


def flat(lines):
    for l in lines:
        if isinstance(l, list):
            yield from flat(l)
        else:
            yield l


__all__ = ["Gen"]
