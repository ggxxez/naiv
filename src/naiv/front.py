"""Python source -> core expressions.

naiv accepts the pure part of Python: numbers, lists, comprehensions, sum/min/max/any/all, conditionals and functions. Types are
known when a function is called, so the front end is told them and picks whole-number or floating-point arithmetic at once.
"""
from __future__ import annotations

import ast
import builtins
import itertools
import math
from dataclasses import dataclass, field

from .core import FALSE, ONE, TRUE, ZERO, NaivError, conjuncts, free, neat, size, substitute, tables, tidy, walk
from .loops import INSTEAD, Loops, at

INT, FLOAT, BOOL, TEXT = "int", "float", "bool", "text"  # text: one character or one word, compared by rank


LARGEST = 4000  # operations in one value; more means that the program repeats itself


@dataclass
class Array:
    name: str
    type: str
    sizes: list  # expressions, one for each dimension
    kind: str = "input"  # input, list (one entry for each index), collected (what a loop puts in, in order), sorted, or function (a recursive one)
    vars: tuple = ()
    body: object = None
    lows: tuple = ()  # smallest index of each dimension; negative for functions called below 0
    shown: str = ""  # what the program calls it
    line: int = 0
    loops: int | None = None  # how many loops deep the program fills it, if not one for each element
    puts: tuple = ()  # list that a loop changes here and there: (an entry before that, the changes as (sum, min or max, the loops that make them))
    letters: bool = False  # one text, seen as the list of its characters
    frozen: bool = False  # may be another list of the program under a second name, so it must not be changed
    remembers: bool = True  # function: Python keeps its results, too
    more: tuple = ()  # function: variables of the loops around the call that it reads, passed on as further arguments
    forms: tuple = ("list", "list")  # input: what kinds of sequence Python was given, for the list itself and for its rows
    whole: bool = False  # input: floats, some of which are whole numbers in Python


@dataclass
class Unit:
    """A program after the front end: arrays and scalars in the order they are needed, then the results."""

    params: list  # (name, "int" | "float" | "bool" | "text" | Array)
    steps: list = field(default_factory=list)  # Array, or (scalar name, expression, type)
    results: list = field(default_factory=list)  # (expression, type) or Array
    shape: str = "one"  # one value, or a tuple
    arrays: dict = field(default_factory=dict)
    given: dict = field(default_factory=dict)  # lists from outside the function: name -> value
    linear: set = field(default_factory=set)  # loop variables that Python has no loop for, as in len(set(a))


OPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul"}
COMPARE = {ast.Lt: ("lt", False), ast.LtE: ("le", False), ast.Gt: ("lt", True), ast.GtE: ("le", True), ast.Eq: ("eq", False), ast.NotEq: ("ne", False)}


class Front(Loops):
    def __init__(self, params, outside=None, naturals=(), odd=0):
        self.unit = Unit([(inner_name(n), k) for n, k in params])
        self.count = self.clock = 0
        self.active = []  # functions being expanded
        self.recursive = {}  # id of a FunctionDef -> [(what it reads from around it, table)]
        self.before_loop = {}  # key of a name that a loop is changing -> the array it was before
        self.foreign = frozenset()  # the arrays that were there when the function being expanded was called
        self.overwritten = set()
        self.copies = 0
        self.making = set()  # recursive functions that are being read
        self.naturals = {inner_name(n) for n in naturals}  # loop variables that start at 0 or above, and arguments that are not negative this time
        self.texts = {}  # string constant -> name of the scalar that holds its rank
        self.words = {}  # text parameter -> name of the scalar that holds the rank of the whole text
        self.odd = odd  # the data holds an infinity (1) or a nan (2), so nothing may be rearranged
        # A scope maps names to ("array", name), ("row", name, indices), ("range", arguments), ("function", tree, level),
        # ("busy", key) while a loop changes it, ("gone", name) when it has no value that naiv knows, or (expression, type).
        # "#levels" are the scopes of the functions around this place, "#local" the names those functions assign, "#outside" the module.
        self.scope = {"#outside": outside or Nothing(), "#local": frozenset()}
        self.scope["#levels"] = (self.scope,)
        for (name, kind), (inner, _) in zip(params, self.unit.params):
            if isinstance(kind, Array):
                self.unit.arrays[inner] = kind
                self.scope[name] = ("array", inner)
            else:
                self.scope[name] = (("var", inner), kind)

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

    def pair(self, x, y, node, exact=False):
        """Two operands brought to one type. Arithmetic rounds a whole number to a float, as Python does; anything else must be exact."""
        (a, s), (b, t) = self.number(x, node), self.number(y, node)
        if s == t:
            return a, b, s
        to = "exact" if exact else "float_"
        return (a if s == FLOAT else (to, a)), (b if t == FLOAT else (to, b)), FLOAT

    @staticmethod
    def scalar(entry):
        """Is this what a scope says about a number, a truth value or a text?"""
        return entry is not None and isinstance(entry[0], tuple)

    def sized(self, e, node=None):
        if size(e) > LARGEST:
            self.fail(node, "a value that uses earlier ones too many times",
                      "inside a loop every value is written out in full: add up rules as (x > 10) * 1 + (x > 20) * 2, or compute the value outside the loop")
        return e

    def shared(self, name, value, node=None):
        """The value of a local name. A long one is computed once, if it does not depend on a loop variable."""
        e, t = value
        if size(e) > 40 and not free(e) - self.scalars() and not self.unfinished(e):
            v = self.fresh(name)
            self.unit.steps.append((v, e, t))
            return ("var", v), t
        return self.sized(e, node), t

    def unfinished(self, e):
        """Does a value read a table that a loop is still filling, or call a function that is still being read?"""
        return any(x[0] == "busy_get" or x[0] == "call" and x[1] in self.making for x in walk(e))

    def branch(self, scope):
        """A copy of a scope for one branch of an if. Functions defined in it see what the branch changes."""
        new = dict(scope)
        if scope["#levels"][-1] is scope:
            new["#levels"] = (*scope["#levels"][:-1], new)
        return new

    def only_name(self, name, scope, node):
        """A list may change only if it is the program's own and has no second name."""
        array = scope[name][1]
        if self.unit.arrays[array].kind == "input" or array in self.foreign:
            self.fail(node, f"{name} was given to the function and may not be changed", f"work on a copy: {name}2 = list({name})")
        if self.unit.arrays[array].frozen or sum(1 for n, x in scope.items() if n[0] != "#" and x[0] in ("array", "row") and x[1] == array) > 1:
            self.fail(node, f"{name} is changed while it has a second name", f"make a copy: list({name})")

    @staticmethod
    def length(low, high):
        """How many whole numbers there are from low up to high."""
        return tidy(("max2", ZERO, ("sub", high, low)))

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

    def holds(self, n, scope):
        """An expression used as a condition. A list or a text holds if there is something in it."""
        if isinstance(n, ast.BoolOp):
            parts = [self.holds(v, scope) for v in n.values]
            out = parts.pop()
            while parts:
                out = ("and" if isinstance(n.op, ast.And) else "or", parts.pop(), out)
            return out
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return ("not", self.holds(n.operand, scope))
        if isinstance(n, ast.Name) and (self.is_list(n, scope) or scope.get(n.id, ("",))[0] in ("array", "row")):
            name, at = self.array(n, scope)
            return ("ne", self.unit.arrays[name].sizes[len(at)], ZERO)
        return self.truth(self.expr(n, scope), n)

    def settled(self, node, *found):
        """Something that is computed once, on its own, cannot read a table that a loop is still filling."""
        for e in found:
            for x in walk(e):
                if x[0] == "call" and x[1] in self.making:
                    self.fail(node, f"a list or a loop inside {self.unit.arrays[x[1]].shown} that uses results of {self.unit.arrays[x[1]].shown} itself", "write the value as one expression")
                if x[0] == "busy_get":
                    self.fail(node, f"{x[1][0].partition('@')[0]} is read while the loop is still filling it",
                              "write the value as one expression, without a list, a sort or a function that calls itself around that entry")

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
            return ("int", int(v)), INT
        if isinstance(v, float):
            return ("float", float(v)), FLOAT
        if isinstance(v, str):
            v = str(v)
            if v not in self.texts:
                self.texts[v] = self.fresh("text")
            return ("var", self.texts[v]), TEXT
        self.fail(n, f"the constant {v!r}")

    def on_Name(self, n, scope):
        found = scope.get(n.id)
        if found is None:
            value = self.outside(n, scope)
            if isinstance(value, (bool, int, float, str)):
                return self.on_Constant(ast.copy_location(ast.Constant(value), n), scope)
            if isinstance(value, (list, tuple)):
                self.fail(n, f"the list {n.id} used as a number", "index it, or reduce it with sum, min or max")
            self.fail(n, f"unknown name {n.id}")
        if self.scalar(found):
            return found
        if found[0] == "array" and self.unit.arrays[found[1]].letters and self.unit.arrays[found[1]].kind == "input":
            word = self.words.setdefault(found[1], f"{found[1]}_word")
            return ("var", word), TEXT
        hint = None
        if found[0] in ("array", "row"):
            message, hint = f"the list {n.id} used as a number", "index it, or reduce it with sum, min or max"
        elif found[0] == "busy":
            message, hint = f"{n.id} is read in the loop that changes it", "a loop can add up, or take the min or max; for anything else write a function that calls itself"
        elif found[0] == "gone":
            message, hint = f"what {n.id} holds here depends on how a loop or an if went", "give it a value on every path, and do not use loop variables after their loop"
        else:
            message = f"the {found[0]} {n.id} used as a number"
        self.fail(n, message, hint)

    def outside(self, n, scope):
        """What a name means that the function does not define. A name it assigns somewhere is never looked up outside."""
        if n.id in scope["#local"]:
            self.fail(n, f"{n.id} may not have a value here", "give it one before the loop or the if, on every path")
        value = scope["#outside"].find(n.id)
        if isinstance(value, Unread):
            self.fail(n, f"the value of {n.id} (line {value.line}) is only known when the file runs", "naiv check, ask and c do not run a file: write the value out as numbers, texts and lists")
        return value.tolist() if hasattr(value, "tolist") and hasattr(value, "dtype") else value  # numpy

    def on_Attribute(self, n, scope):
        if isinstance(n.value, ast.Name) and n.value.id == "math" and self.means("math", scope) and n.attr in ("inf", "pi", "e", "tau"):
            return ("float", getattr(math, n.attr)), FLOAT
        self.fail(n, f"{ast.unparse(n)}")

    def on_BinOp(self, n, scope):
        x, y = self.expr(n.left, scope), self.expr(n.right, scope)
        if type(n.op) in OPS:
            return self.arithmetic(OPS[type(n.op)], x, y, n)
        if isinstance(n.op, ast.Div):
            a, b, t = self.pair(x, y, n)
            return ("div" if t == FLOAT else "ratio", a, b), FLOAT
        if isinstance(n.op, (ast.FloorDiv, ast.Mod)):
            a, b, t = self.pair(x, y, n)
            if t == FLOAT:
                self.fail(n, "// and % on floats")
            return ("floordiv" if isinstance(n.op, ast.FloorDiv) else "mod", a, b), INT
        if isinstance(n.op, ast.Pow) and FLOAT in (self.number(x, n)[1], self.number(y, n)[1]):
            a, b, _ = self.pair(x, y, n)
            return ("fpow", a, b), FLOAT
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
            return ("not", self.holds(n.operand, scope)), BOOL
        e, t = self.number(self.expr(n.operand, scope), n)
        if isinstance(n.op, ast.UAdd):
            return e, t
        if isinstance(n.op, ast.USub):
            return (("int", -e[1]) if e[0] == "int" else ("float", -e[1]) if e[0] == "float" else ("fneg" if t == FLOAT else "neg", e)), t
        self.fail(n, "the operator ~")

    def on_BoolOp(self, n, scope):
        parts = [self.expr(v, scope) for v in n.values]
        both = isinstance(n.op, ast.And)
        if all(t == BOOL for _, t in parts):
            out = parts[-1][0]
            for p, _ in reversed(parts[:-1]):
                out = ("and" if both else "or", p, out)
            return out, BOOL
        out = parts[-1]  # `n or 1` is n itself unless that is 0
        for p, v in zip(reversed(parts[:-1]), reversed(n.values[:-1])):
            out = self.choose(self.truth(p, v), out, p, n) if both else self.choose(self.truth(p, v), p, out, n)
        self.sized(out[0], n)
        return out

    def on_Compare(self, n, scope):
        out, left = None, n.left
        for op, right in zip(n.ops, n.comparators):
            if isinstance(op, (ast.In, ast.NotIn)) and self.few(right, scope) is not None:
                x, one = self.expr(left, scope), FALSE
                if isinstance(self.few(right, scope), str) and not self.letter(x[0]):
                    self.fail(n, "looking for a word inside a text", "only single characters can be looked for in a text")
                for y in reversed([ast.copy_location(ast.Constant(c), n) for c in self.few(right, scope)] if isinstance(self.few(right, scope), str) else self.few(right, scope)):
                    item = self.expr(y, scope)
                    if FLOAT in (x[1], item[1]) and self.odd == 2:
                        self.fail(n, "a search in data that holds a nan", "test x != x to find a nan")
                    test = self.compare("eq", False, x, item, n)
                    one = test if one == FALSE else ("or", test, one)
                one = one if isinstance(op, ast.In) else ("not", one)
            elif isinstance(op, (ast.In, ast.NotIn)):
                x = self.expr(left, scope)
                v, low, high, item, conditions, more, _, _ = self.source(right, scope)
                if more is not None or item[0] == "row":
                    self.fail(n, "a search among pairs or rows")
                x = self.searched(item, x, n)
                test = self.compare("eq", False, item, x, n)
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
            a, b, t = self.pair(x, y, node, exact=True)
        if swap:
            a, b = b, a
        return ("f" if t == FLOAT else "") + name, a, b

    def searched(self, item, x, node):
        """Checks before looking for x among items: `"rent" in text` looks for a piece of text, not for one character."""
        if item[1] == FLOAT and self.odd == 2:
            self.fail(node, "a search in data that holds a nan", "test x != x to find a nan")
        if self.letter(item[0]) and not self.letter(x[0]):
            self.fail(node, "looking for a word inside a text", "only single characters can be looked for in a text")
        # Python finds a nan in a list if it is the very same object, which nobody can tell here.
        return (("sure", x[0]), FLOAT) if x[1] == FLOAT and x[0][0] not in ("float", "sure") else x

    def letter(self, e):
        """Is this certainly a single character?"""
        if e[0] == "get":
            return self.unit.arrays[e[1]].letters
        return e[0] == "var" and any(v == e[1] and len(t) == 1 for t, v in self.texts.items())

    def few(self, n, scope):
        """The items of a list, tuple or set written out in the program, or a text constant to look for a character in. Otherwise None."""
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            return None if any(isinstance(x, ast.Starred) for x in n.elts) else n.elts
        if isinstance(n, ast.Name) and n.id not in scope and n.id not in scope["#local"] and isinstance(scope["#outside"].find(n.id), str):
            return scope["#outside"].find(n.id)
        return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None

    def on_IfExp(self, n, scope):
        if self.is_list(n.body, scope) or self.is_list(n.orelse, scope):
            self.fail(n, "a list chosen by a condition, used as a number", "index it, or reduce it with sum, min or max")
        return self.choose(self.holds(n.test, scope), self.expr(n.body, scope), self.expr(n.orelse, scope), n)

    def choose(self, test, yes, no, node):
        if yes[1] == no[1]:
            a, b, t = yes[0], no[0], yes[1]
        else:
            a, b, t = self.pair(yes, no, node, exact=True)
        if test in (TRUE, FALSE):
            return (a if test == TRUE else b), t
        if t in (INT, FLOAT):  # x + 5 if test else x is x + (5 if test else 0), which does not write out x twice
            plus, none = ("add", ZERO) if t == INT else ("fadd", ("float", 0.0))
            for base in (b, a, a[1] if a[0] == plus else None):
                more = [none if x == base else x[2] if x[0] == plus and x[1] == base else None for x in (a, b)] if base is not None and size(base) > 3 else [None]
                if None not in more:
                    return (plus, base, ("if", test, *more)), t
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
            key = scope[base.id][1]
            return ("busy_get", (key, self.clock), e), self.busy_type(key)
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
            if found is None:
                value = self.outside(n, scope)
                if isinstance(value, (list, tuple)) and value:
                    return self.given(n.id, value), ()
            elif not self.scalar(found) and found[0] in ("busy", "gone"):
                self.on_Name(n, scope)
            self.fail(n, f"{n.id} is not a list")
        if isinstance(n, (ast.ListComp, ast.List, ast.IfExp)) or isinstance(n, ast.Call) and self.called(n, scope) in ("sorted", "list"):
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

    def given(self, name, value):
        """A list from outside the function: one more argument that nobody has to pass."""
        for inner, known in self.unit.given.items():
            if known is value:
                return inner
        inner = inner_name(name) + "_given"
        while inner in self.unit.arrays:  # another list of the same name, seen by another function
            inner = inner_name(self.fresh(name)) + "_given"
        from .engine import kind_of
        self.unit.arrays[inner] = kind = kind_of(name, value)
        kind.name = inner
        kind.sizes = [("var", f"{inner}_n{d}") if s[0] == "var" else s for d, s in enumerate(kind.sizes)]
        self.unit.params.append((inner, kind))
        self.unit.given[inner] = value
        return inner

    # --- lists --------------------------------------------------------------------------------------------------------

    def define(self, n, scope, name, shown=""):
        """Add a list defined by an expression to the program and return its name."""
        if isinstance(n, ast.Name) and not self.is_row(n, scope):
            return self.array(n, scope)[0]
        letters = True  # is a part of a text a text?
        if isinstance(n, ast.IfExp):
            test = self.keep("test", (self.holds(n.test, scope), BOOL))[0]
            sides = [("array", self.define(x, scope, self.fresh("list"))) if self.is_list(x, scope) else None for x in (n.body, n.orelse)]
            made = self.one_list(test, *sides, n) if None not in sides else None
            if made is None:
                self.fail(n, "a choice between things that are not two lists of the same kind", "use an if statement")
            return made[1]
        if isinstance(n, ast.Call) and self.called(n, scope) == "list" and len(n.args) == 1 and not n.keywords:
            n, letters = n.args[0], False
            if isinstance(n, ast.Call) or isinstance(n, ast.GeneratorExp):
                item = ast.copy_location(ast.Name("item", ast.Load()), n)
                n = ast.copy_location(ast.ListComp(item, [ast.comprehension(ast.Name("item", ast.Store()), n, [], 0)]) if isinstance(n, ast.Call) else ast.ListComp(n.elt, n.generators), n)
        if isinstance(n, ast.Call) and self.called(n, scope) == "sorted":
            if len(n.args) != 1 or n.keywords:
                self.fail(n, "sorted with a key", "sort plain numbers only")
            inner = n.args[0]
            if isinstance(inner, ast.GeneratorExp) or isinstance(inner, ast.Call) and self.called(inner, scope) not in ("sorted", "list"):
                inner = own_call("list", inner)
            base = self.define(inner, scope, self.fresh("list"))
            source = self.unit.arrays[base]
            if len(source.sizes) != 1:
                self.fail(n, "sorting rows")
            if source.type == FLOAT and self.odd == 2:
                self.fail(n, "sorting data that holds a nan")
            made = Array(name, source.type, source.sizes, "sorted", body=base, lows=(ZERO,), shown=shown, line=n.lineno)
        elif isinstance(n, ast.BinOp):  # [0] * n
            one, many = (n.left, n.right) if isinstance(n.left, ast.List) else (n.right, n.left)
            if not isinstance(n.op, ast.Mult) or len(one.elts) != 1:
                self.fail(n, "this list", "write [0] * n or [... for i in range(n)]")
            (body, t), (size_, st) = self.expr(one.elts[0], scope), self.expr(many, scope)
            if st != INT:
                self.fail(n, "the length of this list")
            made = Array(name, t, [tidy(size_ if self.natural(size_) else ("max2", ZERO, size_))], "list", (self.fresh("i"),), body, (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.List) and not n.elts:
            made = Array(name, INT, [ZERO], "list", (self.fresh("i"),), ZERO, (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.List):
            values = [self.expr(v, scope) for v in n.elts]
            i, body, t = self.fresh("i"), *values[-1]
            for k in range(len(values) - 2, -1, -1):
                body, t = self.choose(("eq", ("var", i), ("int", k)), values[k], (body, t), n)
            made = Array(name, t, [("int", len(values))], "list", (i,), body, (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.ListComp):
            inner, binders, conditions = dict(scope), [], []
            for g in n.generators:
                inner, b, c = self.bind(g, inner)
                binders += b
                conditions += c
            if conditions or len(binders) != 1:
                if isinstance(n.elt, (ast.ListComp, ast.Tuple)):
                    self.fail(n, "a list of lists with a condition or a second loop")
                return self.collected(name, binders, conditions, self.expr(n.elt, inner), shown, n)
            v, low, high = binders[0]
            place = ("sub", ("sub", high, ONE), ("var", v)) if v.endswith("_down") else ("add", ("var", v), low)
            if isinstance(n.elt, ast.ListComp):
                h = n.elt.generators[0]
                inner, more, conditions = self.bind(h, inner)
                if conditions or len(more) != 1 or len(n.elt.generators) != 1 or v in free(more[0][1]) | free(more[0][2]):
                    self.fail(n, "a list whose rows differ in length")
                w, low2, high2 = more[0]
                body, t = self.expr(n.elt.elt, inner)
                other = ("sub", ("sub", high2, ONE), ("var", w)) if w.endswith("_down") else ("add", ("var", w), low2)
                body = neat(substitute(body, {v: place, w: other}))
                made = Array(name, t, [self.length(low, high), self.length(low2, high2)], "list", (v, w), body, (ZERO, ZERO), shown, n.lineno)
            else:
                body, t = self.expr(n.elt, inner)
                body = neat(substitute(body, {v: place})) if place != ("add", ("var", v), ZERO) else body
                made = Array(name, t, [high if low == ZERO and self.natural(high) else self.length(low, high)], "list", (v,), body, (ZERO,), shown, n.lineno)
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            v, low, high, item, *_ = self.source(n, scope)
            i, more = self.fresh("i"), []
            if item[0] == "row":
                rows = self.unit.arrays[item[1]]
                more = [self.fresh("j")]
                item = ("get", item[1], *item[2], ("var", more[0])), rows.type
            body, t = item
            sizes = [self.length(low, high), *(rows.sizes[1:] if more else [])]
            made = Array(name, t, sizes, "list", (i, *more), neat(substitute(body, {v: ("add", ("var", i), low)})), (ZERO,) * len(sizes), shown, n.lineno)
            made.letters = letters and t == TEXT and body[0] == "get" and self.unit.arrays[body[1]].letters and not more
            if letters and body[0] == "get":
                made.forms = (*self.unit.arrays[body[1]].forms[len(body) - 2 - len(sizes):], "list")[:2]
        elif isinstance(n, (ast.Name, ast.Subscript)):
            old, at_ = self.array(n, scope)
            old = self.unit.arrays[old]
            ns = [self.fresh("i") for _ in old.sizes[len(at_):]]
            made = Array(name, old.type, old.sizes[len(at_):], "list", tuple(ns), ("get", old.name, *at_, *(("var", v) for v in ns)), (ZERO,) * len(ns), shown, n.lineno)
            made.forms = ("list", *old.forms[1:]) if not letters else (*old.forms[len(at_):], "list")[:2]
        else:
            self.fail(n, "a list was expected here")
        parts = [e for e in (*made.sizes, made.body) if isinstance(e, tuple)]
        if any(free(e) - set(made.vars) - self.scalars() for e in parts):
            self.fail(n, "a list built inside a loop", INSTEAD)
        self.settled(n, *parts)
        self.unit.arrays[name] = made
        self.unit.steps.append(made)
        return name

    def collected(self, name, binders, conditions, value, shown, node):
        """A list of what a loop puts into it, in order."""
        e = ("reduce", "list", tuple(binders), tuple(conditions), value[0], None)
        if free(e) - self.scalars():
            self.fail(node, "a list built inside a loop", INSTEAD)
        self.settled(node, e)
        self.unit.arrays[name] = made = Array(name, value[1], [("var", f"{name}_n0")], "collected", (), e, (ZERO,), shown, node.lineno)
        self.unit.steps.append(made)
        return name

    def scalars(self):
        sizes = {s[1] for a in self.unit.arrays.values() for s in a.sizes if s[0] == "var"}
        return sizes | set(self.words.values()) | {n for n, k in self.unit.params if not isinstance(k, Array)} | {s[0] for s in self.unit.steps if isinstance(s, tuple)} | set(self.texts.values())

    # --- loops inside sum, min, max, any, all -------------------------------------------------------------------------

    def bind(self, g, scope):
        """One `for ... in ... if ...`: the scope inside it, its binders and its conditions."""
        if g.is_async:
            self.fail(g.target, "async")
        binders, conditions = [], []
        it = g.iter
        if isinstance(it, ast.Call) and self.called(it, scope) == "combinations":
            size = it.args[1].value if len(it.args) == 2 and isinstance(it.args[1], ast.Constant) else 0
            names = g.target.elts if isinstance(g.target, ast.Tuple) else []
            if not 2 <= size <= 4 or len(names) != size:
                self.fail(it, "combinations of this kind", "use combinations(items, 2) with two names")
            last = None
            for t in names:
                v, low, high, item, extra, more, _, _ = self.source(it.args[0], scope, t.id if isinstance(t, ast.Name) else "i")
                if more is not None or v.endswith("_down"):
                    self.fail(it, "combinations of pairs, or in reverse", "use two loops over positions")
                binders.append((v, low if last is None else ("add", ("var", last), ONE), high))
                conditions += extra
                self.assign(t, item, scope)
                last = v
        else:
            v, low, high, item, extra, pieces, _, _ = self.source(it, scope, self.name_of(g.target, it, scope))
            if self.natural(low):
                self.naturals.add(v)
            binders.append((v, low, high))
            conditions += extra
            self.assign(g.target, item if pieces is None else pieces, scope)
        for test in g.ifs:
            conditions += conjuncts(self.holds(test, scope))
        return scope, binders, [at(binders[-1][0], c) for c in conditions]

    def name_of(self, target, it, scope):
        """What to call the position in a loop: its own name if it is one, else `at_x` for `for x in a`."""
        if isinstance(target, ast.Tuple) and isinstance(it, ast.Call) and self.called(it, scope) == "enumerate":
            target, it = target.elts[0], None
        if not isinstance(target, ast.Name):
            return "at"
        return target.id if it is None or isinstance(it, ast.Call) and self.called(it, scope) in ("range", "reversed") else f"at_{target.id}"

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

    def called(self, n, scope):
        """The name of the function of Python that a call calls. None if the program gives that name another meaning."""
        f = n.func
        if isinstance(f, ast.Name):
            return f.id if hasattr(f, "own") or f.id in BUILTINS and self.means(f.id, scope) else None
        return f.attr if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ("itertools", "math") and self.means(f.value.id, scope) else None

    def means(self, name, scope):
        """Does a name still mean what it means in Python?"""
        if name in scope or name in scope["#local"]:
            return False
        value = scope["#outside"].find(name)
        return value is None or any(value is getattr(place, name, None) for place in (builtins, math, itertools)) or value is math or value is itertools

    def source(self, n, scope, name="i"):
        """What a loop runs over: index variable, low, high, the item, extra conditions, several items for enumerate and zip, and, for an
        item, its position in the loop and how many items there are."""
        if isinstance(n, ast.Name) and scope.get(n.id, ("",))[0] == "range":
            return self.counted(scope[n.id][1], self.fresh(name), n)
        v = self.fresh(name)
        i = ("var", v)
        if isinstance(n, ast.Call):
            f = self.called(n, scope)
            if f in ("range", "reversed", "zip", "enumerate") and (n.keywords and f != "enumerate" or any(isinstance(a, ast.Starred) for a in n.args)):
                self.fail(n, f"{f} with this argument")
            if f == "range":
                return self.counted(self.arguments(n, scope), v, n)
            if f == "reversed" and len(n.args) == 1:
                v, low, high, item, extra, more, at, many = self.source(n.args[0], scope, name)
                w = v.removesuffix("_down") if v.endswith("_down") else v + "_down"
                turn = {v: ("var", w)}
                if more is not None:
                    self.fail(n, "reversed over this")
                if extra:  # the steps now count from the last number that is in the range
                    last = ("mul", ("sub", many, ONE), next(c[1][2] for c in extra))
                    low, high = (tidy(("sub", ("sub", high, ONE), last)), high) if v.endswith("_down") else (low, tidy(("add", ("add", low, last), ONE)))
                item = ("row", item[1], tuple(substitute(x, turn) for x in item[2])) if item[0] == "row" else (substitute(item[0], turn), item[1])
                return w, low, high, item, [substitute(x, turn) for x in extra], None, tidy(("sub", ("sub", many, ONE), substitute(at, turn))), many
            if f == "enumerate" and 1 <= len(n.args) + len(n.keywords) <= 2 and n.args and all(k.arg == "start" for k in n.keywords):
                v, low, high, item, extra, more, at, many = self.source(n.args[0], scope, name)
                start = self.number(self.expr([*n.args[1:], *(k.value for k in n.keywords)][0], scope), n) if len(n.args) + len(n.keywords) == 2 else (ZERO, INT)
                if start[1] != INT:
                    self.fail(n, "enumerate from a float")
                return v, low, high, None, extra, [(tidy(("add", at, start[0])), INT), item if more is None else more], at, many
            if f == "zip" and len(n.args) >= 2:
                parts = [self.source(a, scope) for a in n.args]
                v, low, high, _, extra, _, at, many = parts[0]
                if extra:  # count positions instead
                    v, low, high, at = self.fresh("at"), ZERO, many, None
                    at = ("var", v)
                items = []
                for w, lo, hi, item, extra, more, _, count in parts:
                    step = next((c[1][2] for c in extra), ONE)
                    place = ("mul", at, step)
                    turn = {w: ("var", v) if w == v else tidy(("sub", ("sub", hi, ONE), place) if w.endswith("_down") else ("add", lo, place))}
                    items.append(self.moved(item if more is None else more, turn))
                    if w != v and v.endswith("_down"):
                        low = tidy(("max2", low, ("sub", high, count)))
                    elif w != v:
                        high = tidy(("min2", high, ("add", low, count)))
                return v, low, high, None, [], items, at if v.endswith("_down") else tidy(("sub", ("var", v), low)), self.length(low, high)
            if f == "combinations":
                self.fail(n, "combinations here")
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            name, at = self.array(n.value, scope)
            many = self.unit.arrays[name].sizes[len(at)]
            if n.slice.step is not None:
                step = n.slice.step
                if n.slice.lower or n.slice.upper or not (isinstance(step, ast.UnaryOp) and isinstance(step.op, ast.USub) and isinstance(step.operand, ast.Constant) and step.operand.value == 1):
                    self.fail(n, "a slice with a step")
                return v, ZERO, many, self.item(name, (*at, tidy(("sub", ("sub", many, ONE), i)))), [], None, i, many
            low = self.edge(n.slice.lower, ZERO, many, scope)
            high = self.edge(n.slice.upper, many, many, scope)
            return v, low, high, self.item(name, (*at, i)), [], None, tidy(("sub", i, low)), self.length(low, high)
        name, at = self.array(n, scope)
        many = self.unit.arrays[name].sizes[len(at)]
        return v, ZERO, many, self.item(name, (*at, i)), [], None, i, many

    def arguments(self, n, scope):
        """The numbers given to a range."""
        args = [self.number(self.expr(a, scope), a) for a in n.args]
        if any(t != INT for _, t in args) or not 1 <= len(args) <= 3 or n.keywords:
            self.fail(n, "a range of this kind")
        return tuple(a for a, _ in args)

    def counted(self, args, v, n):
        """What `source` says about a range."""
        low, high = (ZERO, args[0]) if len(args) == 1 else args[:2]
        extra, by, down, i = [], 1, False, ("var", v)
        if len(args) == 3:
            step = tidy(args[2])
            if step[0] != "int" or not step[1]:
                self.fail(n, "a range with a changing step")
            by, down = abs(step[1]), step[1] < 0
            if down:  # the same numbers, from the other end; the name says that Python goes downwards
                first, stop = low, high
                v = v if v.endswith("_down") else v + "_down"
                i = ("var", v)
                low, high = ("add", stop, ONE), ("add", first, ONE)
                extra = [("eq", ("mod", ("sub", first, i), ("int", by)), ZERO)] if by > 1 else []
            elif by > 1:
                extra = [("eq", ("mod", ("sub", i, low), ("int", by)), ZERO)]
        low, high = tidy(low), tidy(high)
        at, many = tidy(("sub", ("sub", high, ONE), i) if down else ("sub", i, low)), self.length(low, high)
        if by > 1:
            at, many = ("floordiv", at, ("int", by)), ("floordiv", ("add", many, ("int", by - 1)), ("int", by))
        return v, low, high, (i, INT), extra, None, at, many

    def moved(self, item, turn):
        """An item, or several, with other index variables."""
        if isinstance(item, list):
            return [self.moved(x, turn) for x in item]
        return ("row", item[1], tuple(tidy(substitute(x, turn)) for x in item[2])) if item[0] == "row" else (neat(substitute(item[0], turn)), item[1])

    def item(self, name, at):
        a = self.unit.arrays[name]
        return (("get", name, *at), a.type) if len(at) == len(a.sizes) else ("row", name, at)

    def edge(self, n, default, many, scope):
        """A slice bound: negative ones count from the end, and both stay inside the list."""
        if n is None:
            return default
        e, t = self.expr(n, scope)
        if t != INT:
            self.fail(n, "a slice bound that is not a whole number")
        if e == ZERO:
            return e
        if e[0] == "int":
            return tidy(("min2", e, many)) if e[1] > 0 else tidy(("max2", ZERO, ("add", many, e)))
        if self.natural(e):
            return tidy(("min2", e, many))
        return tidy(("if", ("lt", e, ZERO), ("max2", ZERO, ("add", many, e)), ("min2", e, many)))

    def natural(self, e):
        """Is this certainly not negative?"""
        k = e[0]
        if k == "int":
            return e[1] >= 0
        if k == "var":
            return e[1] in self.naturals or e[1].endswith(("_n0", "_n1"))
        if k in ("add", "mul"):
            return self.natural(e[1]) and self.natural(e[2])
        if k == "max2":
            return self.natural(e[1]) or self.natural(e[2])
        return k == "min2" and self.natural(e[1]) and self.natural(e[2])

    def reduction(self, kind, n, scope, default=None):
        """sum/min/max/any/all over a generator, a list or a slice."""
        few = self.few(n, scope)
        if few and not isinstance(few, str) and kind in ("any", "all"):
            return self.holds(ast.copy_location(ast.BoolOp(ast.Or() if kind == "any" else ast.And(), few), n), scope), BOOL
        if few and not isinstance(few, str) and default is None and not (isinstance(n, ast.Set) and kind == "sum"):
            if kind == "sum":  # a list written out in the program
                out = self.number(self.expr(few[0], scope), few[0])
                for x in few[1:]:
                    out = self.arithmetic("add", out, self.number(self.expr(x, scope), x), n)
                return out
            return self.extreme(kind, few, scope, n)
        if isinstance(n, (ast.GeneratorExp, ast.ListComp)) or isinstance(n, ast.SetComp) and kind in ("min", "max", "any", "all"):
            inner, binders, conditions = dict(scope), [], []
            for g in n.generators:
                inner, b, c = self.bind(g, inner)
                binders += b
                conditions += c
            body = self.expr(n.elt, inner)
        else:
            v, low, high, body, conditions, more, _, _ = self.source(n, scope)
            if more is not None or body[0] == "row":
                self.fail(n, f"{kind} of rows")
            binders = [(v, low, high)]
        if kind in ("any", "all"):
            test = self.truth(body, n)
            if kind == "all":
                return ("not", ("reduce", "any", tuple(binders), tuple(conditions), ("not", test), None)), BOOL
            return ("reduce", "any", tuple(binders), tuple(conditions), test, None), BOOL
        if kind == "sum" and body[1] == BOOL:
            return ("reduce", "sum", tuple(binders), (*conditions, *(at(binders[-1][0], c) for c in conjuncts(body[0]))), ONE, None), INT
        if body[1] == TEXT:
            self.fail(n, f"{kind} of text")
        e, t = self.number(body, n)
        if body[1] == BOOL and (default is None or default[1] == BOOL):  # the largest of some truth values is a truth value
            default = None if default is None else self.number(default, n)[0]
            return ("ne", ("reduce", kind, tuple(binders), tuple(conditions), e, default), ZERO), BOOL
        if default is not None:
            d, s = self.number(default, n)
            if s != t:
                if t == INT:
                    self.fail(n, "a whole-number min or max with a float default", "use a whole number that is large or small enough")
                d = ("exact", d)
            default = d
        return ("reduce", kind, tuple(binders), tuple(conditions), e, default), t

    def extreme(self, kind, items, scope, node):
        """min or max of a few values."""
        values = [self.expr(x, scope) for x in items]
        out = self.number(values[0], node)
        for v in values[1:]:
            x, y, t = self.pair(out, v, node, exact=True)
            out = (("f" if t == FLOAT else "") + kind + "2", x, y), t
        return (("ne", out[0], ZERO), BOOL) if all(t == BOOL for _, t in values) else out

    def on_Call(self, n, scope):
        if isinstance(n.func, ast.Attribute) and n.func.attr == "count" and len(n.args) == 1:
            v, low, high, item, extra, more, _, _ = self.source(n.func.value, scope)
            x = self.expr(n.args[0], scope)
            if more is not None or item[0] == "row":
                self.fail(n, "counting rows")
            x = self.searched(item, x, n)
            return ("reduce", "sum", ((v, low, high),), (*extra, self.compare("eq", False, item, x, n)), ONE, None), INT
        user = self.function_named(n.func.id, scope) if isinstance(n.func, ast.Name) else None
        if user:
            return self.apply(n, n.func.id, *user, scope)
        name = self.called(n, scope)
        if name is None and isinstance(n.func, ast.Name) and self.means(n.func.id, scope):
            self.fail(n, f"unknown function {n.func.id}", "naiv knows " + ", ".join(sorted(BUILTINS)))
        if name is None:
            self.fail(n, f"{ast.unparse(n.func)} is not a function that naiv can read", "only functions written in Python with def can be called, and the ones built into Python that naiv knows")
        if name == "float" and len(n.args) == 1 and isinstance(n.args[0], ast.Constant) and n.args[0].value in ("inf", "-inf", "+inf", "infinity", "-infinity"):
            return ("float", float(n.args[0].value)), FLOAT
        if name not in BUILTINS:
            self.fail(n, f"unknown function {name}", "naiv knows " + ", ".join(sorted(BUILTINS)))
        extra = {k.arg: k.value for k in n.keywords}
        if name in ("sum", "min", "max", "any", "all") and len(n.args) == 1 and extra.keys() <= ({"default"} if name in ("min", "max") else set()):
            return self.reduction(name, n.args[0], scope, self.expr(extra["default"], scope) if extra else None)
        if extra:
            self.fail(n, f"{name} with {next(iter(extra))}=")
        if name in ("list", "sorted", "set", "range", "zip", "enumerate", "reversed", "combinations"):
            self.fail(n, f"{ast.unparse(n)} used as a number", "loop over it, or reduce it with sum, min or max")
        if name in ("min", "max") and len(n.args) >= 2:
            return self.extreme(name, n.args, scope, n)
        if name == "len" and len(n.args) == 1:
            if isinstance(n.args[0], ast.SetComp):
                return self.distinct(n.args[0], scope), INT
            if isinstance(n.args[0], ast.Call) and self.called(n.args[0], scope) == "set" and len(n.args[0].args) == 1:
                return self.distinct(n.args[0].args[0], scope), INT
            if isinstance(n.args[0], ast.Name) and scope.get(n.args[0].id, ("",))[0] == "range":
                return self.source(n.args[0], scope)[7], INT
            a, at = self.array(n.args[0], scope)
            return self.unit.arrays[a].sizes[len(at)], INT
        if len(n.args) != 1:
            self.fail(n, f"{name} with {len(n.args)} arguments")
        if name == "bool":
            return self.holds(n.args[0], scope), BOOL
        e, t = self.expr(n.args[0], scope)
        if name == "ord" and t == TEXT:
            self.fail(n, "ord", "compare characters directly")
        e, t = self.number((e, t), n)
        if name == "abs":
            return ("fabs" if t == FLOAT else "abs", e), t
        if name == "float":
            return (e if t == FLOAT else ("float_", e)), FLOAT
        if name == "int" and t == INT:
            return e, INT
        if name == "sqrt":
            return ("sqrt", e if t == FLOAT else ("float_", e)), FLOAT
        self.fail(n, f"{name} of a float")

    def distinct(self, n, scope):
        """len(set(items)): the items that have no equal before them."""
        def run():
            if isinstance(n, (ast.GeneratorExp, ast.SetComp, ast.ListComp)):
                inner, binders, conditions = self.bind(n.generators[0], dict(scope))
                if len(n.generators) != 1 or len(binders) != 1:
                    self.fail(n, "a set with two loops")
                return binders[0], conditions, self.expr(n.elt, inner)
            v, low, high, item, extra, more, _, _ = self.source(n, scope)
            if more is not None or item[0] == "row":
                self.fail(n, "a set of pairs")
            return (v, low, high), extra, item
        (v, low, high), first, x = run()
        (w, _, _), second, y = run()
        if x[1] == FLOAT and self.odd == 2:
            self.fail(n, "a set of data that holds a nan")
        plain = x[0] == ("get", x[0][1], ("var", v)) and not first and not second
        x = (("sure", x[0]), FLOAT) if x[1] == FLOAT else x
        self.unit.linear.add(w)
        if plain and low != ZERO and not self.odd:
            # A slice: an item is new in it if the last one equal to it, anywhere before it, lies before the slice.
            back = self.fresh("w") + "_down"
            same = self.compare("eq", False, (substitute(y[0], {w: ("var", back)}), y[1]), x, n)
            last = ("reduce", "max", ((back, ZERO, ("var", v)),), (same,), ("var", back), ("int", -1))
            self.unit.linear.add(back)
            return "reduce", "sum", ((v, low, high),), (("lt", last, low),), ONE, None
        before = ("reduce", "any", ((w, low, ("var", v)),), tuple(second), self.compare("eq", False, y, x, n), None)
        return "reduce", "sum", ((v, low, high),), (*first, ("not", before)), ONE, None

    # --- functions ----------------------------------------------------------------------------------------------------

    def function_named(self, name, scope):
        """(definition, the scope it is defined in) of a function of the program, or None."""
        found = scope.get(name)
        if found is not None:
            return (found[1], scope["#levels"][found[2]]) if found[0] == "function" else None
        if name in scope["#local"]:
            return None
        tree = scope["#outside"].find(name)
        if not isinstance(tree, ast.FunctionDef):
            return None
        home = {"#outside": tree.outside, "#local": frozenset()}
        home["#levels"] = (home,)
        return tree, home

    def apply(self, n, name, f, home, scope):
        names = [a.arg for a in f.args.args]
        if n.keywords or len(n.args) != len(names) or f.args.vararg or f.args.kwarg or f.args.kwonlyargs or f.args.defaults or f.args.posonlyargs:
            self.fail(n, f"{name} called with other arguments than it is defined with")
        if len(self.active) > 40:
            self.fail(n, "functions nested too deeply")
        foreign = self.foreign
        self.active.append(name)
        try:
            if self.calls_itself(f, home):
                args = [self.number(self.expr(a, scope), a) for a in n.args]
                if any(t != INT for _, t in args):
                    self.fail(n, f"{name} calls itself, so its arguments must be whole numbers")
                self.foreign = frozenset(self.unit.arrays)
                table = self.tabulate(name, f, home)
                return ("call", table.name, *(tidy(e) for e, _ in args), *(("var", v) for v in table.more)), table.type
            inner = self.enter(f, home)
            for a, p in zip(n.args, names):
                inner[p] = self.argument(a, scope)
                if self.scalar(inner[p]):  # it may be used many times
                    inner[p] = self.shared(p, self.keep(p, inner[p]), a)
            self.foreign = frozenset(self.unit.arrays)  # changing one of these would change it for the caller too
            out = self.value(f.body, inner, f)
            if not self.scalar(out):
                self.fail(n, f"{name} returns a list or several values", "a function that another one calls must return one number, text or truth value")
            return out
        finally:
            self.active.pop()
            self.foreign = foreign

    @staticmethod
    def enter(f, home):
        """The scope at the start of a function that is defined in `home`."""
        local = assigned(f)
        inner = {n: x for n, x in home.items() if n not in local}
        inner["#levels"], inner["#local"] = (*home["#levels"], inner), home["#local"] | local
        return inner

    def argument(self, n, scope):
        if not isinstance(n, ast.Name) and self.is_list(n, scope):
            return "array", self.define(n, scope, self.fresh("list"))
        try:
            name, at = self.array(n, scope) if isinstance(n, (ast.Name, ast.Subscript)) else (None, None)
        except NaivError:
            name = None
        if name:
            return ("array", name) if not at else ("row", name, at)
        return self.expr(n, scope)

    def calls_itself(self, f, home, seen=()):
        """Does a function call itself? Two that call each other are refused."""
        inner = self.enter(f, home)
        inner |= {s.name: ("function", s, len(inner["#levels"]) - 1) for s in ast.walk(f) if isinstance(s, ast.FunctionDef) and s is not f}
        for x in ast.walk(f):
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id not in {a.arg for a in f.args.args}:
                g = self.function_named(x.func.id, inner)
                if g is None:
                    continue
                if g[0] is f:
                    return True
                if g[0] in seen:
                    self.fail(x, f"{f.name} and {x.func.id} call each other", "write them as one function")
                if not any(y is g[0] for y in ast.walk(f)):
                    self.calls_itself(*g, (*seen, f))
        return False

    def reads(self, f, home, seen=()):
        """What a function and those it calls use from around it, by name."""
        out = {}
        for x in ast.walk(f):
            if isinstance(x, ast.Name) and x.id in home and x.id not in assigned(f):
                found = out[x.id] = home[x.id]
                if found[0] == "function" and found[1] is not f and found[1] not in seen:
                    out |= {(x.id, n): v for n, v in self.reads(found[1], home["#levels"][found[2]], (*seen, f)).items()}
        return out

    def mark(self):
        """Where the program stands, to go back to when a first attempt does not work out."""
        return len(self.unit.steps), {f: list(found) for f, found in self.recursive.items()}

    def back_to(self, mark):
        del self.unit.steps[mark[0]:]
        self.recursive = {f: list(found) for f, found in mark[1].items()}

    def tabulate(self, name, f, home):
        """A function that calls itself becomes a table with one entry for each argument."""
        around = self.reads(f, home)
        for before, table in self.recursive.get(id(f), []):
            if before == around:
                return table
        variables = tuple(self.fresh(a.arg) for a in f.args.args)
        # Loop variables around the call that it reads are further arguments, which never change.
        more = {v for x in around.values() for e in (x[2] if x[0] == "row" else x[1] if x[0] == "range" else x[:1] if self.scalar(x) else ()) for v in free(e)} - self.scalars()
        variables, more = (*variables, *sorted(more)), tuple(sorted(more))
        table = Array(self.fresh(name), BOOL, [], "function", variables, shown=name, line=f.lineno, more=more)
        table.remembers = getattr(f, "remembers", False) or any(ast.unparse(d).split("(")[0].rpartition(".")[2] in ("cache", "lru_cache") for d in f.decorator_list)
        self.unit.arrays[table.name] = table
        # What it returns may depend on what it returns: a truth value if that fits, else a whole number, else a float; or a text.
        refused, left = None, [INT, FLOAT, TEXT]
        for _ in range(8):
            mark = self.mark()
            self.recursive.setdefault(id(f), []).append((around, table))
            inner = self.enter(f, home)
            inner |= {a.arg: (("var", v), INT) for a, v in zip(f.args.args, variables)}
            inner["#levels"] = (*home["#levels"], inner)
            making, self.making = self.making, self.making | {table.name}
            try:
                out = self.value(f.body, inner, f)
                if not self.scalar(out):
                    self.fail(f, f"{name} calls itself and returns a list or several values", "it must return one number, text or truth value")
                if free(out[0]) - set(variables) - self.scalars():
                    self.fail(f, f"{name} uses a value of the loop in which it is called", "pass it on as an argument")
            except NaivError as e:
                self.back_to(mark)
                refused = refused or e
                if not left:
                    raise refused from None
                table.type = left.pop(0)
                continue
            finally:
                self.making = making
            body, t = out
            if t == table.type:
                break
            self.back_to(mark)
            table.type = t
            left = [x for x in left if x != t]
        else:
            self.fail(f, f"{name} gives different types")
        table.body = body
        self.unit.steps.append(table)
        return table

    def value(self, statements, scope, f):
        """What a function returns: (expression, type), ("array", name) or ("tuple", values)."""
        out = self.body(statements, scope, f)
        if out is None or out[0] != TRUE:
            self.fail(f, f"{f.name} can end without returning a value")
        return out[1]

    def either(self, test, a, b, node):
        """One of two values that a function may return."""
        if self.scalar(a) and self.scalar(b):
            if (a[1] == TEXT) != (b[1] == TEXT):
                self.fail(node, "a text returned in one place and a number in another")
            e, t = self.choose(test, a, b, node)
            return self.sized(e, node), t
        texts = {word: name for name, word in self.words.items()}
        a, b = (("array", texts[x[0][1]]) if self.scalar(x) and x[0][0] == "var" and x[0][1] in texts and y[0] == "array" else x for x, y in ((a, b), (b, a)))
        if a[0] == b[0] == "tuple" and len(a[1]) == len(b[1]):
            return "tuple", tuple(self.either(test, x, y, node) for x, y in zip(a[1], b[1]))
        made = self.one_list(test, a, b, node) if a[0] == b[0] == "array" else None
        if made is None:
            self.fail(node, "values of different kinds returned in different places")
        return made

    def one_list(self, test, a, b, node, shown="", frozen=True):
        """The list that is a if the test holds and b if not. None if naiv cannot say it."""
        if a == b:
            return a
        x, y = self.unit.arrays[a[1]], self.unit.arrays[b[1]]
        empty = [z.kind == "list" and z.sizes == [ZERO] for z in (x, y)]
        like = y if empty[0] else x
        if not any(empty) and (x.type != y.type or len(x.sizes) != len(y.sizes)) or x.letters != y.letters or (free(test) - self.scalars()) or any(e[0] == "busy_get" for e in walk(test)):
            return None
        ns = tuple(self.fresh("i") for _ in like.sizes)
        sizes = [tidy(("if", test, ZERO if empty[0] else p, ZERO if empty[1] else q)) for p, q in zip(like.sizes if empty[0] else x.sizes, like.sizes if empty[1] else y.sizes)]
        places = tuple(("var", v) for v in ns)
        body = ("if", test, *(("stop",) if none else ("get", z.name, *places) for z, none in ((x, empty[0]), (y, empty[1]))))
        forms = tuple(p if p == q else "mixed" for p, q in zip(x.forms, y.forms))
        made = Array(self.fresh(shown or "list"), like.type, sizes, "list", ns, body, (ZERO,) * len(ns), shown, getattr(node, "lineno", 0), letters=x.letters, frozen=frozen, forms=forms)
        self.unit.arrays[made.name] = made
        self.unit.steps.append(made)
        return "array", made.name

    def chain(self, found, last, node):
        """The first of some returns whose test holds, or else the last one: (when anything is returned, what)."""
        when, value = last or (FALSE, None)
        for test, v in reversed(found):
            value = v if value is None else self.either(test, v, value, node)
            when = TRUE if when == TRUE else test if when == FALSE else ("or", test, when)
        return None if value is None else (when, value)

    def body(self, statements, scope, f):
        """(when it returns, what it returns) for some statements of a function, or None if they never return."""
        found = []  # (test, value) of the returns under an if so far
        for k, s in enumerate(statements):
            self.clock += 1
            if isinstance(s, (ast.Import, ast.ImportFrom, ast.Pass)) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue
            if isinstance(s, ast.FunctionDef):
                if any(ast.unparse(d).split("(")[0].removeprefix("functools.") not in ("cache", "lru_cache") for d in s.decorator_list):
                    self.fail(s, "a decorator", "only cache and lru_cache are known")
                scope[s.name] = ("function", s, len(scope["#levels"]) - 1)
            elif isinstance(s, (ast.Assign, ast.AnnAssign)):
                self.assign_statement(s, scope)
            elif isinstance(s, ast.Return):
                return self.chain(found, (TRUE, self.returned(s.value, scope, s)), s)
            elif isinstance(s, ast.If):
                test = self.keep("test", (self.holds(s.test, scope), BOOL))[0]
                one, other, mark = self.branch(scope), self.branch(scope), self.mark()
                yes, no = self.body(s.body, one, f), self.body(s.orelse, other, f)
                ends = yes is not None and yes[0] == TRUE, no is not None and no[0] == TRUE
                if ends == (True, True):
                    return self.chain(found, (TRUE, self.either(test, yes[1], no[1], s)), s)
                rest = statements[k + 1:]
                later = {x.id for y in rest for x in ast.walk(y) if isinstance(x, ast.Name)}
                if not any(ends) and any(self.clash(one[n], other[n]) for n in one.keys() & other.keys() & later):
                    # A name stands for two different things from here on: go on separately.
                    self.copies += 1
                    if self.copies > 64:
                        self.fail(s, "too many ways through this function", "give each way a function of its own")
                    self.back_to(mark)
                    yes, no = self.body([*s.body, *rest], self.branch(scope), f), self.body([*s.orelse, *rest], self.branch(scope), f)
                    if yes is None or no is None or yes[0] != TRUE or no[0] != TRUE:
                        names = sorted(n for n in one.keys() & other.keys() & later if self.clash(one[n], other[n]))
                        self.fail(s, f"{', '.join(names)} holds things of different kinds after this if", "give it the same kind of value on every path")
                    return self.chain(found, (TRUE, self.either(test, yes[1], no[1], s)), s)
                for way, t in ((yes, test), (no, ("not", test))):
                    if way is not None:
                        found.append((t if way[0] == TRUE else ("and", t, way[0]), way[1]))
                self.join(scope, test, None if ends[0] else one, None if ends[1] else other, s)
            elif isinstance(s, ast.For):
                back = self.for_statement(s, scope)
                if back:
                    found.append(back)
            elif isinstance(s, ast.AugAssign) and isinstance(s.target, (ast.Name, ast.Subscript)):
                plain = ast.copy_location(ast.Assign([s.target], ast.copy_location(ast.BinOp(load(s.target), s.op, s.value), s)), s)
                if isinstance(s.target, ast.Name) and scope.get(s.target.id, ("",))[0] == "array":
                    self.fail(s, "adding to a list", "build the list in one expression")
                self.assign_statement(plain, scope)
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "sort" and isinstance(s.value.func.value, ast.Name) \
                    and not s.value.args and not s.value.keywords and scope.get(s.value.func.value.id, ("",))[0] == "array":
                name = s.value.func.value.id
                self.only_name(name, scope, s)
                scope[name] = ("array", self.define(own_call("sorted", ast.copy_location(ast.Name(name, ast.Load()), s)), scope, self.fresh(name), name))
            else:
                self.fail(s, f"{type(s).__name__.lower()} statements are not part of the language",
                          "use for loops that count or collect, sum, min, max, any, all, and functions that call themselves")
        return self.chain(found, None, statements[-1] if statements else f)

    def returned(self, n, scope, node):
        if n is None:
            self.fail(node, "return without a value")
        if isinstance(n, ast.Tuple):
            if any(isinstance(x, ast.Tuple) for x in n.elts):
                self.fail(node, "a tuple inside a result")
            return "tuple", tuple(self.returned(x, scope, node) for x in n.elts)
        return ("array", self.define(n, scope, self.fresh("result"))) if self.is_list(n, scope) or self.is_row(n, scope) else self.expr(n, scope)

    def clash(self, a, b):
        """Do the two branches of an if leave a name with meanings that `join` cannot bring together?"""
        if a == b or self.scalar(a) and self.scalar(b) or "gone" in (a[0], b[0]):
            return False
        if a[0] == b[0] == "array":
            x, y = self.unit.arrays[a[1]], self.unit.arrays[b[1]]
            return not any(z.kind == "list" and z.sizes == [ZERO] for z in (x, y)) and (x.type != y.type or len(x.sizes) != len(y.sizes)) or x.letters != y.letters
        return True

    def assign_statement(self, s, scope):
        """name = value outside any loop."""
        if s.value is None:
            self.fail(s, "this assignment")
        targets = s.targets if isinstance(s, ast.Assign) else [s.target]
        if len(targets) > 1:
            if self.is_list(s.value, scope) or not all(isinstance(t, ast.Name) for t in targets):
                self.fail(s, "a chained assignment of a list", "write one assignment for each name")
            value = self.keep(targets[0].id, self.expr(s.value, scope))
            for t in targets:
                scope[t.id] = value
            return
        target, = targets
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and scope.get(target.value.id, ("",))[0] == "array":
            self.set_one(target, s, scope)
        elif isinstance(s.value, ast.Call) and self.called(s.value, scope) == "range" and isinstance(target, ast.Name):
            scope[target.id] = ("range", tuple(self.keep("end", (a, INT))[0] for a in self.arguments(s.value, scope)))
        elif isinstance(target, ast.Tuple) and isinstance(s.value, ast.Tuple) and len(target.elts) == len(s.value.elts):
            for t, v in zip(target.elts, [self.argument(v, scope) for v in s.value.elts]):
                self.assign(t, self.shared("value", self.keep("value", v), s) if self.scalar(v) else v, scope)
        elif not isinstance(target, ast.Name):
            self.fail(s, "this assignment")
        elif self.is_list(s.value, scope):
            scope[target.id] = ("array", self.define(s.value, scope, self.fresh(target.id), target.id))
        elif isinstance(s.value, ast.Subscript) and self.argument(s.value, scope)[0] == "row":
            scope[target.id] = self.argument(s.value, scope)
        else:
            scope[target.id] = self.shared(target.id, self.keep(target.id, self.expr(s.value, scope)), s)

    def busy_type(self, key):
        found = self.before_loop.get(key)
        return self.unit.arrays[found].type if found else INT

    def set_one(self, target, s, scope):
        """table[0] = x, outside any loop: the same list with one entry changed."""
        name = target.value.id
        self.only_name(name, scope, s)
        old = self.unit.arrays[scope[name][1]]
        (at, t), value = self.expr(target.slice, scope), self.expr(s.value, scope)
        if old.type == FLOAT and value[1] == INT:
            value = ("exact", value[0]), FLOAT
        if t != INT or len(old.sizes) != 1 or value[1] != old.type:
            self.fail(s, "this assignment", "a list entry can be set to a value of the type of the list")
        i = self.fresh("i")
        before = ("get", old.name, ("var", i)) if free(old.body or ZERO) or old.kind != "list" else old.body
        at = at if self.natural(at) else ("if", ("lt", at, ZERO), ("add", at, old.sizes[0]), at)
        made = Array(self.fresh(name), old.type, old.sizes, "list", (i,), ("if", ("eq", ("var", i), at), value[0], before), (ZERO,), name, s.lineno)
        if (free(made.body) | free(made.sizes[0])) - {i} - self.scalars():
            self.fail(s, f"{name} is changed inside a loop here", INSTEAD)
        self.settled(s, made.body)
        self.unit.arrays[made.name] = made
        self.unit.steps.append(made)
        scope[name] = ("array", made.name)

    def is_list(self, n, scope):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult) and (isinstance(n.left, ast.List) or isinstance(n.right, ast.List)):
            return True
        if isinstance(n, (ast.ListComp, ast.List)) or isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            return True
        if isinstance(n, ast.IfExp):
            return self.is_list(n.body, scope) or self.is_list(n.orelse, scope)
        if isinstance(n, ast.Call) and self.called(n, scope) in ("sorted", "list"):
            return True
        if not isinstance(n, ast.Name):
            return False
        found = scope.get(n.id)
        if found is None:
            return n.id not in scope["#local"] and isinstance(scope["#outside"].find(n.id), (list, tuple))
        return found[0] == "array" and not (self.unit.arrays[found[1]].letters and self.unit.arrays[found[1]].kind == "input")

    def is_row(self, n, scope):
        """Does an expression denote a row of a list of rows?"""
        depth = 0
        while isinstance(n, ast.Subscript) and not isinstance(n.slice, ast.Slice):
            n, depth = n.value, depth + 1
        found = scope.get(n.id) if isinstance(n, ast.Name) else None
        if found is None or found[0] not in ("array", "row"):
            return False
        fixed = depth + (len(found[2]) if found[0] == "row" else 0)
        return 0 < fixed < len(self.unit.arrays[found[1]].sizes)

    def keep(self, shown, value):
        """A local name: computed once if it takes a loop, else simply its expression."""
        e, t = value
        if not any(x[0] in ("reduce", "call") for x in walk(e)) or free(e) - self.scalars() or self.unfinished(e):
            return value
        name = self.fresh(shown)
        self.unit.steps.append((name, e, t))
        return ("var", name), t

    # --- whole programs -----------------------------------------------------------------------------------------------

    def function(self, f):
        """Compile a function whose parameters are the unit's parameters."""
        module = {"#outside": self.scope["#outside"], "#local": frozenset()}
        module["#levels"] = (module,)
        local = assigned(f) | {a.arg for a in (*f.args.args, *f.args.kwonlyargs, *f.args.posonlyargs)}
        self.scope["#levels"], self.scope["#local"] = (module, self.scope), frozenset(local)
        body = list(f.body)
        while body:
            s = body.pop(0)
            if isinstance(s, ast.Return) and s.value is not None:
                self.result(s.value, self.scope)
                return self.finish()
            if isinstance(s, (ast.If, ast.For)) and any(isinstance(x, ast.Return) for x in ast.walk(s)):
                self.deliver(self.value([s, *body], self.scope, f), s)
                return self.finish()
            self.body([s], self.scope, f)
        self.fail(f, f"{f.name} can end without returning a value")

    def deliver(self, value, node):
        """Make what `value` found the result."""
        self.unit.shape = "tuple" if value[0] == "tuple" else "one"
        for v in value[1] if value[0] == "tuple" else [value]:
            self.unit.results.append(self.handed_out(v[1], node) if v[0] == "array" else v)

    def handed_out(self, name, node):
        """A list that Python gets back: a copy if it is one of the arguments."""
        array = self.unit.arrays[name]
        if array.forms[0] not in ("list", "tuple") or len(array.sizes) == 2 and array.forms[1] not in ("list", "tuple"):
            self.fail(node, "a result that is not a list or a tuple", "return list(...) of it")
        if array.kind == "input":
            self.scope["#result"] = "array", name
            copy = self.define(own_call("list", ast.copy_location(ast.Name("#result", ast.Load()), node)), self.scope, self.fresh("result"))
            self.unit.arrays[copy].forms, self.unit.arrays[copy].letters = array.forms, array.letters
            return self.unit.arrays[copy]
        return array

    def result(self, n, scope):
        parts = n.elts if isinstance(n, ast.Tuple) else [n]
        self.unit.shape = "tuple" if isinstance(n, ast.Tuple) else "one"
        for p in parts:
            if self.is_list(p, scope) or self.is_row(p, scope):
                self.unit.results.append(self.handed_out(self.define(p, scope, self.fresh("result")), p))
            elif isinstance(p, ast.Tuple):
                self.fail(p, "a tuple inside a result")
            else:
                self.unit.results.append(self.expr(p, scope))

    def finish(self):
        for text, name in self.texts.items():
            self.unit.params.append((name, ("constant", text)))
        for text, name in self.words.items():
            self.unit.params.append((name, ("word", text)))
        return self.unit


@dataclass
class Unread:
    """A name of a file that was read without running it, whose value nobody knows yet."""

    line: int


class Nothing:
    """The outside of a program that has none."""

    def find(self, name):
        return None


def own_call(name, argument):
    """A call of one of Python's functions that the compiler makes itself, whatever the program calls that name."""
    f = ast.copy_location(ast.Name(name, ast.Load()), argument)
    f.own = True
    return ast.copy_location(ast.Call(f, [argument], []), argument)


def inner_name(name):
    """What a parameter is called in C. No name of the run-time library or of the compiler ends like this."""
    return f"{name}_p"


def assigned(f):
    """The names a function gives a value to, its parameters included. In Python these are never looked up anywhere else."""
    out = {a.arg for a in (*f.args.args, *f.args.kwonlyargs, *f.args.posonlyargs)}

    def visit(n):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp, ast.Lambda)):
            for x in ast.walk(n):
                if isinstance(x, ast.NamedExpr):
                    out.add(x.target.id)
        else:
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                out.add(n.id)
            for x in ast.iter_child_nodes(n):
                visit(x)
    for s in f.body:
        visit(s)
    return frozenset(out)


def load(n):
    """The expression that reads what an assignment writes to."""
    return ast.parse(ast.unparse(n), mode="eval").body if not hasattr(n, "lineno") else ast.copy_location(ast.fix_missing_locations(ast.copy_location(
        ast.Name(n.id, ast.Load()) if isinstance(n, ast.Name) else ast.Subscript(n.value, n.slice, ast.Load()), n)), n)


BUILTINS = {"sum", "min", "max", "any", "all", "len", "abs", "int", "float", "bool", "range", "enumerate", "zip", "reversed", "sorted", "list", "set", "combinations", "sqrt", "ord"}

__all__ = ["Array", "Front", "Unit", "tables"]
