"""Python source -> core expressions.

naiv accepts the pure part of Python: numbers, lists, comprehensions, sum/min/max/any/all, conditionals and functions. Types are
known when a function is called, so the front end is told them and picks whole-number or floating-point arithmetic at once.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

from .core import FALSE, ONE, TRUE, ZERO, NaivError, conjuncts, free, substitute, tables, tidy, walk
from .loops import Loops

INT, FLOAT, BOOL, TEXT = "int", "float", "bool", "text"  # text: one character or one word, compared by rank


@dataclass
class Array:
    name: str
    type: str
    sizes: list  # expressions, one for each dimension
    kind: str = "input"  # input, list (a comprehension), function (a recursive function) or sorted
    vars: tuple = ()
    body: object = None
    lows: tuple = ()  # smallest index of each dimension; negative for functions called below 0
    shown: str = ""  # what the program calls it
    line: int = 0
    loops: int | None = None  # how many loops deep the program fills it, if not one for each element


@dataclass
class Unit:
    """A program after the front end: arrays and scalars in the order they are needed, then the results."""

    params: list  # (name, "int" | "float" | "bool" | "text" | Array)
    steps: list = field(default_factory=list)  # Array, or (scalar name, expression, type)
    results: list = field(default_factory=list)  # (expression, type) or Array
    shape: str = "one"  # one value, or a tuple
    arrays: dict = field(default_factory=dict)
    written: set = field(default_factory=set)  # (loop variable, condition): which loop a condition is written in


OPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}
COMPARE = {ast.Lt: ("lt", False), ast.LtE: ("le", False), ast.Gt: ("lt", True), ast.GtE: ("le", True), ast.Eq: ("eq", False), ast.NotEq: ("ne", False)}


class Front(Loops):
    def __init__(self, params, lookup=None, naturals=()):
        self.unit = Unit(params)
        self.count = 0
        self.functions = {}  # name -> (ast.FunctionDef, scope)
        self.active = []  # functions being expanded: (name, parameters)
        self.recursive = {}  # name -> Array
        self.lookup = lookup or (lambda name: None)
        self.scope = {}
        self.scope_before_loop = {}  # list name -> the array it was before the loop that is changing it
        self.naturals = set(naturals)  # loop variables that start at 0 or above, and arguments that are not negative this time
        self.texts = {}  # string constant -> name of the scalar that holds its rank
        for name, kind in params:
            if isinstance(kind, Array):
                self.unit.arrays[name] = kind
                self.scope[name] = ("array", name)
            else:
                self.scope[name] = (("var", name), kind)

    # --- helpers ------------------------------------------------------------------------------------------------------

    def fail(self, node, message, hint=None):
        raise NaivError(message, getattr(node, "lineno", None), hint)

    def fresh(self, base="t"):
        self.count += 1
        return f"{base}_{self.count}"

    def number(self, value, node):
        e, t = value
        if t == BOOL:
            return ("if", e, ONE, ZERO), INT
        if t not in (INT, FLOAT):
            self.fail(node, "text used as a number")
        return e, t

    def pair(self, x, y, node):
        """Two operands brought to one type."""
        (a, s), (b, t) = self.number(x, node), self.number(y, node)
        if s == t:
            return a, b, s
        return (a if s == FLOAT else ("float_", a)), (b if t == FLOAT else ("float_", b)), FLOAT

    def arithmetic(self, op, x, y, node):
        a, b, t = self.pair(x, y, node)
        return (("f" if t == FLOAT else "") + op, a, b), t

    def truth(self, value, node):
        e, t = value
        if t == BOOL:
            return e
        if t == INT:
            return ("ne", e, ZERO)
        if t == FLOAT:
            return ("fne", e, ("float", 0.0))
        self.fail(node, "text used as a condition")

    # --- expressions --------------------------------------------------------------------------------------------------

    def expr(self, n, scope):
        """(core expression, type) of a scalar expression."""
        method = getattr(self, "on_" + type(n).__name__, None)
        if method is None:
            self.fail(n, f"{type(n).__name__} is not part of the language", "use numbers, lists, comprehensions, sum/min/max/any/all, if-else and functions")
        return method(n, scope)

    def on_Constant(self, n, scope):
        v = n.value
        if isinstance(v, bool):
            return (TRUE if v else FALSE), BOOL
        if isinstance(v, int):
            if abs(v) >= 1 << 63:
                self.fail(n, "a number above 64 bits")
            return ("int", v), INT
        if isinstance(v, float):
            return ("float", v), FLOAT
        if isinstance(v, str):
            if v not in self.texts:
                self.texts[v] = self.fresh("text")
            return ("var", self.texts[v]), TEXT
        self.fail(n, f"the constant {v!r}")

    def on_Name(self, n, scope):
        found = scope.get(n.id)
        if found is None:
            value = self.lookup(n.id)
            if isinstance(value, (bool, int, float)):
                return self.on_Constant(ast.copy_location(ast.Constant(value), n), scope)
            self.fail(n, f"unknown name {n.id}")
        if found[0] == "array":
            self.fail(n, f"the list {n.id} used as a number", "index it, or reduce it with sum, min or max")
        if found[0] == "range":
            self.fail(n, f"the range {n.id} used as a number")
        if found[0] == "busy":
            self.fail(n, f"{n.id} is read in the loop that changes it", "a loop can add up, or take the min or max; for anything else write a function that calls itself")
        return found

    def on_BinOp(self, n, scope):
        x, y = self.expr(n.left, scope), self.expr(n.right, scope)
        if type(n.op) in OPS:
            return self.arithmetic(OPS[type(n.op)], x, y, n)
        if isinstance(n.op, ast.Div):
            a, b = (v[0] if v[1] == FLOAT else ("float_", v[0]) for v in (self.number(x, n), self.number(y, n)))
            return ("div", a, b), FLOAT
        if isinstance(n.op, (ast.FloorDiv, ast.Mod)):
            a, b, t = self.pair(x, y, n)
            if t == FLOAT:
                self.fail(n, "// and % on floats")
            return ("floordiv" if isinstance(n.op, ast.FloorDiv) else "mod", a, b), INT
        if isinstance(n.op, ast.Pow):
            power = n.right.value if isinstance(n.right, ast.Constant) else None
            if not isinstance(power, int) or not 0 <= power <= 64:
                self.fail(n, "a power that is not a small whole constant")
            out = (ONE, INT)
            for _ in range(power):
                out = self.arithmetic("mul", out, x, n) if out[0] != ONE else self.number(x, n)
            return out
        self.fail(n, f"the operator {type(n.op).__name__}")

    def on_UnaryOp(self, n, scope):
        if isinstance(n.op, ast.Not):
            return ("not", self.truth(self.expr(n.operand, scope), n)), BOOL
        e, t = self.number(self.expr(n.operand, scope), n)
        if isinstance(n.op, ast.UAdd):
            return e, t
        if isinstance(n.op, ast.USub):
            return (("int", -e[1]) if e[0] == "int" else ("float", -e[1]) if e[0] == "float" else ("fneg" if t == FLOAT else "neg", e)), t
        self.fail(n, "the operator ~")

    def on_BoolOp(self, n, scope):
        parts = [self.truth(self.expr(v, scope), v) for v in n.values]
        out = parts[-1]
        for p in reversed(parts[:-1]):
            out = ("and" if isinstance(n.op, ast.And) else "or", p, out)
        return out, BOOL

    def on_Compare(self, n, scope):
        out, left = None, n.left
        for op, right in zip(n.ops, n.comparators):
            if isinstance(op, (ast.In, ast.NotIn)):
                x = self.expr(left, scope)
                v, low, high, item, conditions, _ = self.source(right, scope)
                test = self.compare("eq", False, (item[0], item[1]), x, n)
                one = ("reduce", "any", ((v, low, high),), tuple(conditions), test, None)
                one = one if isinstance(op, ast.In) else ("not", one)
            else:
                if type(op) not in COMPARE:
                    self.fail(n, "this comparison")
                name, swap = COMPARE[type(op)]
                one = self.compare(name, swap, self.expr(left, scope), self.expr(right, scope), n)
            out = one if out is None else ("and", out, one)
            left = right
        return out, BOOL

    def compare(self, name, swap, x, y, node):
        if TEXT in (x[1], y[1]):
            if x[1] != y[1]:
                self.fail(node, "text compared with a number")
            a, b, t = x[0], y[0], INT
        elif x[1] == y[1] == BOOL and name in ("eq", "ne"):
            a, b, t = self.number(x, node)[0], self.number(y, node)[0], INT
        else:
            a, b, t = self.pair(x, y, node)
        if swap:
            a, b = b, a
        return ("f" if t == FLOAT else "") + name, a, b

    def on_IfExp(self, n, scope):
        return self.choose(self.truth(self.expr(n.test, scope), n), self.expr(n.body, scope), self.expr(n.orelse, scope), n)

    def choose(self, test, yes, no, node):
        if yes[1] == no[1]:
            a, b, t = yes[0], no[0], yes[1]
        else:
            a, b, t = self.pair(yes, no, node)
        if test in (TRUE, FALSE):
            return (a if test == TRUE else b), t
        return ("if", test, a, b), t

    def on_Subscript(self, n, scope):
        index, base = [], n
        while isinstance(base, ast.Subscript):
            if isinstance(base.slice, ast.Slice):
                self.fail(n, "a slice used as a number", "reduce it with sum, min or max")
            index.insert(0, base.slice)
            base = base.value
        busy = isinstance(base, ast.Name) and scope.get(base.id, ("",))[0] == "busy"
        if busy and len(index) == 1:  # a table that is being filled: `loops` decides whether this entry is final
            e, t = self.expr(index[0], scope)
            if t != INT:
                self.fail(n, "an index that is not a whole number")
            return ("busy_get", base.id, e), self.busy_type(base.id)
        name, row = self.array(base, scope)
        a = self.unit.arrays[name]
        at = [*row]
        for i in index:
            e, t = self.expr(i, scope)
            if t != INT:
                self.fail(i, "an index that is not a whole number")
            at.append(e)
        if len(at) != len(a.sizes):
            self.fail(n, f"{len(at)} indices for a list with {len(a.sizes)} dimensions")
        return ("get", name, *at), a.type

    def array(self, n, scope):
        """(name, indices already fixed) of an expression that denotes a list."""
        if isinstance(n, ast.Name):
            found = scope.get(n.id)
            if found and found[0] == "array":
                return found[1], ()
            if found and found[0] == "row":
                return found[1], found[2]
            self.fail(n, f"{n.id} is not a list")
        if isinstance(n, (ast.ListComp, ast.List)) or isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("sorted", "list"):
            return self.define(n, scope, self.fresh("list")), ()
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            return self.define(n, scope, self.fresh("list")), ()
        if isinstance(n, ast.Subscript):
            name, at = self.array(n.value, scope)
            e, t = self.expr(n.slice, scope)
            if t != INT or len(at) + 1 >= len(self.unit.arrays[name].sizes):
                self.fail(n, "a number used as a list")
            return name, (*at, e)
        self.fail(n, "a list was expected here")

    # --- lists --------------------------------------------------------------------------------------------------------

    def define(self, n, scope, name, shown=""):
        """Add a list defined by an expression to the program and return its name."""
        if isinstance(n, ast.Call) and n.func.id == "list" and len(n.args) == 1:
            n = n.args[0]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "sorted":
            if len(n.args) != 1 or n.keywords:
                self.fail(n, "sorted with a key", "sort plain numbers only")
            base = self.define(n.args[0], scope, self.fresh("list")) if not isinstance(n.args[0], ast.Name) else self.array(n.args[0], scope)[0]
            source = self.unit.arrays[base]
            if len(source.sizes) != 1:
                self.fail(n, "sorting rows")
            made = Array(name, source.type, source.sizes, "sorted", body=base, lows=(ZERO,), shown=shown, line=n.lineno)
        elif isinstance(n, ast.BinOp):  # [0] * n
            one, many = (n.left, n.right) if isinstance(n.left, ast.List) else (n.right, n.left)
            if not isinstance(n.op, ast.Mult) or len(one.elts) != 1:
                self.fail(n, "this list", "write [0] * n or [... for i in range(n)]")
            (body, t), (size, st) = self.expr(one.elts[0], scope), self.expr(many, scope)
            if st != INT:
                self.fail(n, "the length of this list")
            made = Array(name, t, [tidy(size if self.natural(size) else ("max2", ZERO, size))], "list", (self.fresh("i"),), body, (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.List) and not n.elts:
            made = Array(name, INT, [ZERO], "list", (self.fresh("i"),), ZERO, (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.List):
            values = [self.expr(v, scope) for v in n.elts]
            i, body, t = self.fresh("i"), *values[-1]
            for k in range(len(values) - 2, -1, -1):
                body, t = self.choose(("eq", ("var", i), ("int", k)), values[k], (body, t), n)
            made = Array(name, t, [("int", len(values))], "list", (i,), body, (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.ListComp):
            if len(n.generators) != 1:
                self.fail(n, "a list with two loops", "write a list of lists, or reduce with sum, min or max")
            g = n.generators[0]
            inner, binders, conditions = self.bind(g, dict(scope))
            if conditions or len(binders) != 1:
                self.fail(n, "a list with a condition", "keep the list whole and put the condition in the sum, min or max that reads it")
            v, low, high = binders[0]
            place = ("sub", ("sub", high, ONE), ("var", v)) if v.endswith("_down") else ("add", ("var", v), low)
            if isinstance(n.elt, ast.ListComp):
                h = n.elt.generators[0]
                inner, more, conditions = self.bind(h, inner)
                if conditions or len(more) != 1 or len(n.elt.generators) != 1 or v in free(more[0][2]):
                    self.fail(n, "a list whose rows differ in length")
                w, low2, high2 = more[0]
                body, t = self.expr(n.elt.elt, inner)
                other = ("sub", ("sub", high2, ONE), ("var", w)) if w.endswith("_down") else ("add", ("var", w), low2)
                body = tidy(substitute(body, {v: place, w: other}))
                made = Array(name, t, [tidy(("max2", ZERO, ("sub", high, low))), tidy(("max2", ZERO, ("sub", high2, low2)))], "list", (v, w), body, (ZERO, ZERO), shown, n.lineno)
            else:
                body, t = self.expr(n.elt, inner)
                body = tidy(substitute(body, {v: place})) if place != ("add", ("var", v), ZERO) else body
                size = ("max2", ZERO, ("sub", high, low)) if low != ZERO or high[0] not in ("var", "int") or high[0] == "int" and high[1] < 0 else high
                made = Array(name, t, [tidy(size)], "list", (v,), body, (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            v, low, high, (body, t), conditions, _ = self.source(n, scope)
            i = self.fresh("i")
            made = Array(name, t, [tidy(("max2", ZERO, ("sub", high, low)))], "list", (i,), substitute(body, {v: ("add", ("var", i), low)}), (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.Name):
            return self.array(n, scope)[0]
        else:
            self.fail(n, "a list was expected here")
        if any(free(e) - set(made.vars) - self.scalars() for e in (*made.sizes, made.body) if isinstance(e, tuple)):
            self.fail(n, "a list built inside a loop", "define it before the loop, or as a function")
        self.unit.arrays[name] = made
        self.unit.steps.append(made)
        return name

    def scalars(self):
        sizes = {s[1] for a in self.unit.arrays.values() for s in a.sizes if s[0] == "var"}
        return sizes | {n for n, k in self.unit.params if not isinstance(k, Array)} | {s[0] for s in self.unit.steps if isinstance(s, tuple)} | set(self.texts.values())

    # --- loops inside sum, min, max, any, all -------------------------------------------------------------------------

    def bind(self, g, scope):
        """One `for ... in ... if ...`: the scope inside it, its binders and its conditions."""
        if g.is_async:
            self.fail(g.target, "async")
        binders, conditions = [], []
        it = g.iter
        if isinstance(it, ast.Call) and self.called(it) == "combinations":
            size = it.args[1].value if len(it.args) == 2 and isinstance(it.args[1], ast.Constant) else 0
            names = g.target.elts if isinstance(g.target, ast.Tuple) else []
            if not 2 <= size <= 4 or len(names) != size:
                self.fail(it, "combinations of this kind", "use combinations(items, 2) with two names")
            last = None
            for t in names:
                v, low, high, item, extra, _ = self.source(it.args[0], scope, t.id if isinstance(t, ast.Name) else "i")
                binders.append((v, low if last is None else ("add", ("var", last), ONE), high))
                conditions += extra
                self.assign(t, item, scope)
                last = v
        else:
            v, low, high, item, extra, pieces = self.source(it, scope, self.name_of(g.target, it))
            if self.natural(low):
                self.naturals.add(v)
            binders.append((v, low, high))
            conditions += extra
            self.assign(g.target, item if pieces is None else pieces, scope)
        for test in g.ifs:
            conditions += conjuncts(self.truth(self.expr(test, scope), test))
        self.unit.written |= {(binders[-1][0], c) for c in conditions}
        return scope, binders, conditions

    def name_of(self, target, it):
        """What to call the position in a loop: its own name if it is one, else `at_x` for `for x in a`."""
        if isinstance(target, ast.Tuple) and isinstance(it, ast.Call) and self.called(it) == "enumerate":
            target, it = target.elts[0], None
        if not isinstance(target, ast.Name):
            return "at"
        return target.id if it is None or isinstance(it, ast.Call) and self.called(it) in ("range", "reversed") else f"at_{target.id}"

    def assign(self, target, item, scope):
        if isinstance(target, ast.Name):
            if isinstance(item, list):
                self.fail(target, "a pair kept in one name", "unpack it: for i, x in enumerate(a)")
            scope[target.id] = item
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(item, list):
                if len(item) != len(target.elts):
                    self.fail(target, "the wrong number of names")
                for t, x in zip(target.elts, item):
                    self.assign(t, x, scope)
            elif item[0] == "row":
                a = self.unit.arrays[item[1]]
                for k, t in enumerate(target.elts):
                    at = (*item[2], ("int", k))
                    self.assign(t, (("get", item[1], *at), a.type) if len(at) == len(a.sizes) else ("row", item[1], at), scope)
            else:
                self.fail(target, "unpacking a number")
        else:
            self.fail(target, "this loop variable")

    def called(self, n):
        f = n.func
        return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ("itertools", "math") else None

    def source(self, n, scope, name="i"):
        """What a loop runs over: index variable, low, high, the item, extra conditions, and several items for enumerate and zip."""
        if isinstance(n, ast.Name) and scope.get(n.id, ("",))[0] == "range":
            return self.source(scope[n.id][1], scope[n.id][2], name)
        v = self.fresh(name)
        i = ("var", v)
        if isinstance(n, ast.Call):
            f = self.called(n)
            if f == "range":
                args = [self.number(self.expr(a, scope), a) for a in n.args]
                if any(t != INT for _, t in args) or not 1 <= len(args) <= 3:
                    self.fail(n, "a range of this kind")
                args = [a for a, _ in args]
                low, high = (ZERO, args[0]) if len(args) == 1 else args[:2]
                extra = []
                if len(args) == 3:
                    step = args[2]
                    if step[0] != "int" or not step[1]:
                        self.fail(n, "a range with a changing step")
                    if step[1] < 0:  # the same numbers, from the other end; the name says that Python goes downwards
                        first, stop, by = low, high, -step[1]
                        v = v if v.endswith("_down") else v + "_down"
                        i = ("var", v)
                        low, high = ("add", stop, ONE), ("add", first, ONE)
                        extra = [("eq", ("mod", ("sub", first, i), ("int", by)), ZERO)] if by > 1 else []
                    elif step[1] > 1:
                        extra = [("eq", ("mod", ("sub", i, low), step), ZERO)]
                return v, tidy(low), tidy(high), (i, INT), extra, None
            if f == "reversed" and len(n.args) == 1:
                v, *rest = self.source(n.args[0], scope, name)
                w = v[:-5] if v.endswith("_down") else v + "_down"
                turn = {v: ("var", w)}
                low, high, item, extra, more = rest
                if more is not None:
                    self.fail(n, "reversed over this")
                item = ("row", item[1], tuple(substitute(x, turn) for x in item[2])) if item[0] == "row" else (substitute(item[0], turn), item[1])
                return w, low, high, item, [substitute(x, turn) for x in extra], None
            if f == "enumerate" and 1 <= len(n.args) <= 2:
                v, low, high, item, extra, more = self.source(n.args[0], scope, name)
                start = self.expr(n.args[1], scope)[0] if len(n.args) == 2 else ZERO
                return v, low, high, item, extra, [(tidy(("add", ("sub", ("var", v), low), start)), INT), item if more is None else more]
            if f == "zip" and len(n.args) >= 2:
                parts = [self.source(a, scope) for a in n.args]
                v, low, high = parts[0][:3]
                items = []
                for w, lo, hi, item, extra, more in parts:
                    if extra or more is not None:
                        self.fail(n, "zip over this")
                    shift = {w: tidy(("add", ("sub", ("var", v), low), lo))}
                    items.append(("row", item[1], tuple(substitute(x, shift) for x in item[2])) if item[0] == "row" else (substitute(item[0], shift), item[1]))
                    if w != v:
                        high = tidy(("min2", high, ("add", low, ("sub", hi, lo))))
                return v, low, high, None, [], items
            if f == "combinations":
                self.fail(n, "combinations here")
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            name, at = self.array(n.value, scope)
            size = self.unit.arrays[name].sizes[len(at)]
            if n.slice.step is not None:
                step = n.slice.step
                if n.slice.lower or n.slice.upper or not (isinstance(step, ast.UnaryOp) and isinstance(step.operand, ast.Constant) and step.operand.value == 1):
                    self.fail(n, "a slice with a step")
                return v, ZERO, size, self.item(name, (*at, tidy(("sub", ("sub", size, ONE), i)))), [], None
            low = self.edge(n.slice.lower, ZERO, size, scope)
            high = self.edge(n.slice.upper, size, size, scope)
            return v, low, high, self.item(name, (*at, i)), [], None
        name, at = self.array(n, scope)
        return v, ZERO, self.unit.arrays[name].sizes[len(at)], self.item(name, (*at, i)), [], None

    def item(self, name, at):
        a = self.unit.arrays[name]
        return (("get", name, *at), a.type) if len(at) == len(a.sizes) else ("row", name, at)

    def edge(self, n, default, size, scope):
        """A slice bound: negative ones count from the end, and both stay inside the list."""
        if n is None:
            return default
        e, t = self.expr(n, scope)
        if t != INT:
            self.fail(n, "a slice bound that is not a whole number")
        if e == ZERO:
            return e
        if e[0] == "int":
            return tidy(("min2", e, size)) if e[1] > 0 else tidy(("max2", ZERO, ("add", size, e)))
        if self.natural(e):
            return tidy(("min2", e, size))
        return tidy(("if", ("lt", e, ZERO), ("max2", ZERO, ("add", size, e)), ("min2", e, size)))

    def natural(self, e):
        """Is this certainly not negative?"""
        k = e[0]
        if k == "int":
            return e[1] >= 0
        if k == "var":
            return e[1] in self.naturals or e[1].endswith("_n0")
        if k in ("add", "mul"):
            return self.natural(e[1]) and self.natural(e[2])
        if k == "max2":
            return self.natural(e[1]) or self.natural(e[2])
        return k == "min2" and self.natural(e[1]) and self.natural(e[2])

    def reduction(self, kind, n, scope, default=None):
        """sum/min/max/any/all over a generator, a list or a slice."""
        if isinstance(n, (ast.GeneratorExp, ast.ListComp)) or isinstance(n, ast.SetComp) and kind in ("min", "max", "any", "all"):
            inner, binders, conditions = dict(scope), [], []
            for g in n.generators:
                inner, b, c = self.bind(g, inner)
                binders += b
                conditions += c
            body = self.expr(n.elt, inner)
        else:
            v, low, high, body, conditions, more = self.source(n, scope)
            if more is not None or body[0] == "row":
                self.fail(n, f"{kind} of rows")
            binders = [(v, low, high)]
        if kind in ("any", "all"):
            test = self.truth(body, n)
            if kind == "all":
                return ("not", ("reduce", "any", tuple(binders), tuple(conditions), ("not", test), None)), BOOL
            return ("reduce", "any", tuple(binders), tuple(conditions), test, None), BOOL
        if kind == "sum" and body[1] == BOOL:
            return ("reduce", "sum", tuple(binders), (*conditions, *conjuncts(body[0])), ONE, None), INT
        e, t = self.number(body, n) if body[1] != TEXT else body
        if t == TEXT:
            self.fail(n, f"{kind} of text")
        if default is not None:
            d, s = self.number(default, n)
            if s != t:
                if t == INT:
                    self.fail(n, "a whole-number min or max with a float default", "use a whole number that is large or small enough")
                d = ("float_", d)
            default = d
        return ("reduce", kind, tuple(binders), tuple(conditions), e, default), t

    def on_Call(self, n, scope):
        name = self.called(n)
        if isinstance(n.func, ast.Attribute) and n.func.attr == "count" and len(n.args) == 1:
            v, low, high, item, extra, _ = self.source(n.func.value, scope)
            return ("reduce", "sum", ((v, low, high),), (*extra, self.compare("eq", False, item, self.expr(n.args[0], scope), n)), ONE, None), INT
        if name is None:
            self.fail(n, "this call", "only plain functions can be called")
        user = self.functions.get(name)
        if user is None and name not in scope and name not in BUILTINS:
            found = self.lookup(name)
            if isinstance(found, ast.FunctionDef):
                user = self.functions[name] = (found, {})
        if user:
            return self.apply(n, name, *user, scope)
        if name not in BUILTINS:
            self.fail(n, f"unknown function {name}", "naiv knows " + ", ".join(sorted(BUILTINS)))
        extra = {k.arg: k.value for k in n.keywords}
        if name in ("sum", "min", "max", "any", "all") and len(n.args) == 1 and extra.keys() <= ({"default"} if name in ("min", "max") else set()):
            return self.reduction(name, n.args[0], scope, self.expr(extra["default"], scope) if extra else None)
        if extra:
            self.fail(n, f"{name} with {next(iter(extra))}=")
        if name in ("min", "max") and len(n.args) >= 2:
            out = self.expr(n.args[0], scope)
            for a in n.args[1:]:
                x, y, t = self.pair(out, self.expr(a, scope), n)
                out = (("f" if t == FLOAT else "") + name + "2", x, y), t
            return out
        if name == "len" and len(n.args) == 1:
            if isinstance(n.args[0], ast.Call) and self.called(n.args[0]) == "set" and len(n.args[0].args) == 1:
                return self.distinct(n.args[0].args[0], scope), INT
            a, at = self.array(n.args[0], scope)
            return self.unit.arrays[a].sizes[len(at)], INT
        if len(n.args) != 1:
            self.fail(n, f"{name} with {len(n.args)} arguments")
        e, t = self.expr(n.args[0], scope)
        if name == "ord" and t == TEXT:
            self.fail(n, "ord", "compare characters directly")
        e, t = self.number((e, t), n)
        if name == "abs":
            return ("fabs" if t == FLOAT else "abs", e), t
        if name == "float":
            return (e if t == FLOAT else ("float_", e)), FLOAT
        if name in ("int", "bool") and t == INT:
            return (e, INT) if name == "int" else (("ne", e, ZERO), BOOL)
        if name == "sqrt":
            return ("sqrt", e if t == FLOAT else ("float_", e)), FLOAT
        self.fail(n, f"{name} of a float")

    def distinct(self, n, scope):
        """len(set(items)): the items that have no equal before them."""
        def run(low_of=None):
            if isinstance(n, (ast.GeneratorExp, ast.SetComp, ast.ListComp)):
                inner, binders, conditions = self.bind(n.generators[0], dict(scope))
                if len(n.generators) != 1 or len(binders) != 1:
                    self.fail(n, "a set with two loops")
                return binders[0], conditions, self.expr(n.elt, inner)
            v, low, high, item, extra, _ = self.source(n, scope)
            return (v, low, high), extra, item
        (v, low, high), first, x = run()
        (w, _, _), second, y = run()
        before = ("reduce", "any", ((w, low, ("var", v)),), tuple(second), self.compare("eq", False, y, x, n), None)
        return "reduce", "sum", ((v, low, high),), (*first, ("not", before)), ONE, None

    # --- functions ----------------------------------------------------------------------------------------------------

    def apply(self, n, name, f, home, scope):
        names = [a.arg for a in f.args.args]
        if n.keywords or len(n.args) != len(names) or f.args.vararg or f.args.kwarg or f.args.kwonlyargs or f.args.defaults:
            self.fail(n, f"{name} called with other arguments than it is defined with")
        if name in self.recursive:
            args = [self.number(self.expr(a, scope), a) for a in n.args]
            if any(t != INT for _, t in args):
                self.fail(n, f"{name} calls itself, so its arguments must be whole numbers")
            return ("call", name, *(tidy(e) for e, _ in args)), self.recursive[name].type
        if self.calls_itself(f, name):
            self.tabulate(n, name, f, home)
            return self.apply(n, name, f, home, scope)
        if len(self.active) > 40:
            self.fail(n, "functions nested too deeply")
        inner = {**self.scope, **home}
        for a, p in zip(n.args, names):
            inner[p] = self.argument(a, scope)
        self.active.append(name)
        try:
            return self.body(f.body, inner, f)
        finally:
            self.active.pop()

    def argument(self, n, scope):
        try:
            name, at = self.array(n, scope) if isinstance(n, (ast.Name, ast.Subscript)) else (None, None)
        except NaivError:
            name = None
        if name:
            return ("array", name) if not at else ("row", name, at)
        return self.expr(n, scope)

    def calls_itself(self, f, name, seen=()):
        for x in ast.walk(f):
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name):
                if x.func.id == name:
                    return True
                g = self.functions.get(x.func.id)
                if g and x.func.id not in seen and x.func.id != f.name and self.calls_itself(g[0], name, (*seen, x.func.id)):
                    self.fail(x, f"{name} and {x.func.id} call each other", "write them as one function")
        return False

    def tabulate(self, n, name, f, home):
        """A function that calls itself becomes a table with one entry for each argument."""
        variables = tuple(self.fresh(a.arg) for a in f.args.args)
        table = Array(name, INT, [], "function", variables, shown=name, line=f.lineno)
        self.recursive[name] = self.unit.arrays[name] = table
        inner = {**self.scope, **home, **{a.arg: (("var", v), INT) for a, v in zip(f.args.args, variables)}}
        for attempt in (INT, FLOAT):
            table.type = attempt
            steps = len(self.unit.steps)
            body, t = self.body(f.body, inner, f)
            if t == attempt or t == BOOL and attempt == INT:
                break
            del self.unit.steps[steps:]
        else:
            self.fail(f, f"{name} gives different types")
        if t == BOOL:
            body = ("if", body, ONE, ZERO)
        table.body = body
        self.unit.steps.append(table)

    def body(self, statements, scope, f):
        """The value of a function body: local names, then returns that may sit under ifs."""
        for k, s in enumerate(statements):
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue
            if isinstance(s, ast.FunctionDef):
                self.functions[s.name] = (s, scope)
            elif isinstance(s, (ast.Assign, ast.AnnAssign)):
                target = s.targets[0] if isinstance(s, ast.Assign) and len(s.targets) == 1 else getattr(s, "target", None)
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and scope.get(target.value.id, ("",))[0] == "array" and s.value is not None:
                    self.set_one(target, s, scope)
                    continue
                if isinstance(s.value, ast.Call) and self.called(s.value) == "range" and isinstance(target, ast.Name):
                    scope[target.id] = ("range", s.value, dict(scope))
                    continue
                if isinstance(target, ast.Tuple) and isinstance(s.value, ast.Tuple) and len(target.elts) == len(s.value.elts):
                    values = [self.argument(v, scope) for v in s.value.elts]
                    for t, v in zip(target.elts, values):
                        self.assign(t, v, scope)
                    continue
                if not isinstance(target, ast.Name) or s.value is None:
                    self.fail(s, "this assignment")
                if self.is_list(s.value, scope):
                    scope[target.id] = ("array", self.define(s.value, scope, self.fresh(target.id), target.id))
                else:
                    scope[target.id] = self.keep(target.id, self.expr(s.value, scope))
            elif isinstance(s, ast.Return):
                if s.value is None:
                    self.fail(s, "return without a value")
                return self.expr(s.value, scope)
            elif isinstance(s, ast.If):
                test = self.truth(self.expr(s.test, scope), s)
                rest = statements[k + 1:]
                yes = self.body([*s.body, *rest], dict(scope), f)
                no = self.body([*s.orelse, *rest], dict(scope), f)
                return self.choose(test, yes, no, s)
            elif isinstance(s, (ast.Import, ast.ImportFrom, ast.Pass)):
                continue
            elif isinstance(s, ast.For):
                back = self.for_statement(s, scope, f)
                if back:
                    return self.choose(back[0], back[1], self.body(statements[k + 1:], scope, f), s)
            elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                scope[s.target.id] = self.keep(s.target.id, self.expr(ast.copy_location(ast.BinOp(ast.copy_location(ast.Name(s.target.id, ast.Load()), s), s.op, s.value), s), scope))
            else:
                self.fail(s, f"{type(s).__name__.lower()} statements are not part of the language",
                          "use for loops that count or collect, sum, min, max, any, all, and functions that call themselves")
        self.fail(f, f"{f.name} can end without returning a value")

    def busy_type(self, name):
        found = self.scope_before_loop.get(name)
        return self.unit.arrays[found].type if found else INT

    def set_one(self, target, s, scope):
        """table[0] = x, outside any loop: the same list with one entry changed."""
        name = target.value.id
        old = self.unit.arrays[scope[name][1]]
        (at, t), value = self.expr(target.slice, scope), self.expr(s.value, scope)
        if t != INT or len(old.sizes) != 1 or value[1] != old.type:
            self.fail(s, "this assignment", "a list entry can be set to a value of the type of the list")
        i = self.fresh("i")
        before = ("get", old.name, ("var", i)) if free(old.body or ZERO) or old.kind != "list" else old.body
        at = at if self.natural(at) else ("if", ("lt", at, ZERO), ("add", at, old.sizes[0]), at)
        made = Array(self.fresh(name), old.type, old.sizes, "list", (i,), ("if", ("eq", ("var", i), at), value[0], before), (ZERO,), name, s.lineno)
        self.unit.arrays[made.name] = made
        self.unit.steps.append(made)
        scope[name] = ("array", made.name)

    def is_list(self, n, scope):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult) and (isinstance(n.left, ast.List) or isinstance(n.right, ast.List)):
            return True
        if isinstance(n, (ast.ListComp, ast.List)) or isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("sorted", "list"):
            return True
        return isinstance(n, ast.Name) and scope.get(n.id, ("",))[0] == "array"

    def keep(self, shown, value):
        """A local name: computed once if it takes a loop, else simply its expression."""
        e, t = value
        if not any(x[0] in ("reduce", "call") for x in walk(e)) or free(e) - self.scalars():
            return value
        name = self.fresh(shown)
        self.unit.steps.append((name, e, t))
        return ("var", name), t

    # --- whole programs -----------------------------------------------------------------------------------------------

    def function(self, f):
        """Compile a function whose parameters are the unit's parameters."""
        body = list(f.body)
        while body:
            s = body.pop(0)
            if isinstance(s, ast.Return) and s.value is not None:
                self.result(s.value, self.scope)
                return self.finish()
            returns = isinstance(s, (ast.If, ast.For)) and any(isinstance(x, ast.Return) for x in ast.walk(s))
            if isinstance(s, ast.If) or returns:
                self.unit.results.append(self.body([s, *body], self.scope, f))
                return self.finish()
            self.body([s, ast.copy_location(ast.Return(ast.Constant(0)), s)], self.scope, f)
        self.fail(f, f"{f.name} can end without returning a value")

    def result(self, n, scope):
        parts = n.elts if isinstance(n, ast.Tuple) else [n]
        self.unit.shape = "tuple" if isinstance(n, ast.Tuple) else "one"
        for p in parts:
            if self.is_list(p, scope):
                self.unit.results.append(self.unit.arrays[self.define(p, scope, self.fresh("result"))])
            else:
                self.unit.results.append(self.expr(p, scope))

    def finish(self):
        for text, name in self.texts.items():
            self.unit.params.append((name, ("constant", text)))
        return self.unit


BUILTINS = {"sum", "min", "max", "any", "all", "len", "abs", "int", "float", "bool", "range", "enumerate", "zip", "reversed", "sorted", "set", "combinations", "sqrt", "ord"}

__all__ = ["Array", "Front", "Unit", "tables"]
