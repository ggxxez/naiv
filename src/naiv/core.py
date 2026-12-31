"""The core language: every naiv program becomes a few kinds of expression.

An expression is a nested tuple, so it can be compared, hashed and used as a dictionary key.

    ("int", 3)  ("float", 0.5)  ("bool", True)
    ("var", "i")                     an index, a scalar or the length of a list
    ("get", "a", index, ...)         an element; negative indices count from the end, as in Python
    ("add", x, y) ("sub", x, y) ("mul", x, y) ("div", x, y) ("floordiv", x, y) ("mod", x, y) ("neg", x)
    ("abs", x) ("min2", x, y) ("max2", x, y) ("float_", x)
    ("lt", x, y) ("le", x, y) ("eq", x, y) ("ne", x, y)
    ("and", x, y) ("or", x, y) ("not", x) ("if", test, yes, no)
    fadd fsub fmul fneg fabs fmin2 fmax2 sqrt flt fle feq fne        the same on floating-point numbers
    ("reduce", kind, ((var, low, high), ...), (condition, ...), body, default)     kind: sum, min, max, any. The default of a sum of
                                     floats is what they are added to, one by one; without one it is Python's sum(), which rounds better
    ("call", "f", argument, ...)     a recursive function, whose results are kept in a table
    ("exact", x)  ("ratio", x, y)    a whole number as a float, which must be exact; x / y of two whole numbers, rounded once
    ("fpow", x, y)                   a float to a power
    ("stop",)                        a value that Python has but naiv does not: reading it ends the program with a message
    ("at", "i", x)                   the condition x of a reduction, which the program tests in its loop over i, or outside of all its loops if
                                     the reduction has no loop over i. It must not be tested before that loop starts or after the next one does
    ("sure", x)                      a float that must not be a nan
"""
from __future__ import annotations

from functools import lru_cache


class NaivError(Exception):
    """The program cannot be compiled. `line` is where, `hint` says what to write instead."""

    def __init__(self, message, line=None, hint=None):
        super().__init__(message)
        self.message, self.line, self.hint = message, line, hint

    def __str__(self):
        at = f"line {self.line}: " if self.line else ""
        return f"{at}{self.message}" + (f"\n  hint: {self.hint}" if self.hint else "")


TRUE, FALSE, ZERO, ONE = ("bool", True), ("bool", False), ("int", 0), ("int", 1)
LEAVES = {"int", "float", "bool", "var"}


def children(e):
    """The direct sub-expressions, not looking into what a reduction binds."""
    k = e[0]
    if k in LEAVES:
        return ()
    if k in ("get", "call", "busy_get", "at"):
        return e[2:]
    if k == "reduce":
        _, _, binders, conditions, body, default = e
        return (*(x for b in binders for x in b[1:]), *conditions, body, *([default] if default else []))
    return e[1:]


def rebuild(e, f):
    """The same expression with f applied to each direct sub-expression."""
    k = e[0]
    if k in LEAVES:
        return e
    if k in ("get", "call", "busy_get", "at"):
        return (k, e[1], *map(f, e[2:]))
    if k == "reduce":
        _, kind, binders, conditions, body, default = e
        return (k, kind, tuple((v, f(lo), f(hi)) for v, lo, hi in binders), tuple(map(f, conditions)), f(body), f(default) if default else None)
    return (k, *map(f, e[1:]))


@lru_cache(maxsize=200_000)
def free(e) -> frozenset:
    """Names of the variables an expression depends on."""
    if e[0] == "var":
        return frozenset([e[1]])
    if e[0] == "reduce":
        _, _, binders, conditions, body, default = e
        inside = free(body).union(*map(free, conditions)) if conditions else free(body)
        for v, lo, hi in reversed(binders):
            inside = (inside - {v}) | free(lo) | free(hi)
        return inside | (free(default) if default else frozenset())
    return frozenset().union(*map(free, children(e))) if children(e) else frozenset()


@lru_cache(maxsize=200_000)
def tables(e) -> frozenset:
    """Names of the arrays and functions an expression reads."""
    own = frozenset([e[1]]) if e[0] in ("get", "call") else frozenset()
    return own.union(*map(tables, children(e))) if children(e) else own


def substitute(e, names: dict):
    """Replace variables by expressions. Bound names are unique in a program, so nothing can be captured."""
    if e[0] == "var":
        return names.get(e[1], e)
    if not free(e) & names.keys():
        return e
    return rebuild(e, lambda x: substitute(x, names))


def walk(e):
    yield e
    for c in children(e):
        yield from walk(c)


def alike(x, y, names):
    """Are two expressions the same, apart from what their variables are called? names: variable of x -> variable of y."""
    x, y = bare(x), bare(y)
    if x[0] == "var" or y[0] == "var":
        return x[0] == y[0] and names.get(x[1], x[1]) == y[1]
    if x[0] == "reduce" == y[0]:
        if len(x[2]) != len(y[2]) or len(x[3]) != len(y[3]) or x[1] != y[1] or bool(x[5]) != bool(y[5]):
            return False
        inner = dict(names)
        for (v, *ends), (w, *others) in zip(x[2], y[2]):
            if not all(alike(a, b, inner) for a, b in zip(ends, others)):
                return False
            inner[v] = w
        return all(alike(a, b, inner) for a, b in zip((*x[3], x[4]), (*y[3], y[4]))) and (not x[5] or alike(x[5], y[5], names))
    if x[0] != y[0] or x[0] in LEAVES or x[0] in ("get", "call", "busy_get") and x[1] != y[1]:
        return x == y
    inside = children(x), children(y)
    return len(inside[0]) == len(inside[1]) and all(alike(a, b, names) for a, b in zip(*inside))


@lru_cache(maxsize=200_000)
def neat(e):
    """The same expression with its indices in canonical form. The arithmetic stays as it is written, so that it cannot overflow where
    Python's would not."""
    return rebuild(e, tidy if e[0] in ("get", "call", "busy_get") else neat)


@lru_cache(maxsize=200_000)
def size(e):
    """How many operations it takes to write an expression out."""
    return 1 + sum(map(size, children(e)))


def bare(condition):
    """A condition without the note about where it is tested."""
    return condition[2] if condition[0] == "at" else condition


def home(condition):
    """The loop variable in whose loop the program tests a condition, if that is known."""
    return condition[1] if condition[0] == "at" else None


def fold_and(conditions):
    """One condition that says the same as all of these."""
    out = None
    for c in reversed(list(map(bare, conditions))):
        out = c if out is None else ("and", c, out)
    return out or TRUE


def fold_or(tests):
    """One test that holds when any of these does."""
    out = None
    for t in reversed(list(tests)):
        out = t if out is None else ("or", t, out)
    return out or FALSE


def conjuncts(e):
    """The conditions joined by `and` in e, in order."""
    return [*conjuncts(e[1]), *conjuncts(e[2])] if e[0] == "and" else [e]


# --- integer arithmetic as polynomials ----------------------------------------------------------------------------------
# A polynomial is a dict from a sorted tuple of atoms (expressions that are not sums or products) to a whole number.


def poly(e) -> dict:
    k = e[0]
    if k == "int":
        return {(): e[1]} if e[1] else {}
    if k == "bool":
        return {(): 1} if e[1] else {}
    if k in ("add", "sub"):
        return combine(poly(e[1]), poly(e[2]), 1 if k == "add" else -1)
    if k == "neg":
        return scale(poly(e[1]), -1)
    if k == "mul":
        return product(poly(e[1]), poly(e[2]))
    return {(rebuild(e, tidy),): 1}


def combine(p: dict, q: dict, sign=1) -> dict:
    out = dict(p)
    for m, c in q.items():
        out[m] = out.get(m, 0) + sign * c
        if not out[m]:
            del out[m]
    return out


def scale(p: dict, by: int) -> dict:
    return {m: c * by for m, c in p.items()} if by else {}


def product(p: dict, q: dict) -> dict:
    out = {}
    for m, c in p.items():
        for n, d in q.items():
            key = tuple(sorted((*m, *n), key=repr))
            out[key] = out.get(key, 0) + c * d
    return {m: c for m, c in out.items() if c}


def expression(p: dict):
    """A polynomial written out again, positive terms first."""
    out = None
    for m, c in sorted(p.items(), key=lambda t: (t[1] < 0, len(t[0]) == 0, repr(t[0]))):
        term = None
        for atom in m:
            term = atom if term is None else ("mul", term, atom)
        size = abs(c)
        if term is None:
            term = ("int", size)
        elif size != 1:
            term = ("mul", ("int", size), term)
        if out is None:
            out = term if c > 0 else ("int", c) if not m else ("neg", term)
        else:
            out = ("add" if c > 0 else "sub", out, term)
    return out or ZERO


def constant(p: dict):
    """The value of a polynomial without atoms, else None."""
    return p.get((), 0) if not p.keys() - {()} else None


@lru_cache(maxsize=200_000)
def tidy(e):
    """A canonical form for whole-number arithmetic, so that i+1+j and j+(1+i) are the same expression."""
    if e[0] in ("add", "sub", "neg", "mul"):
        return expression(poly(e))
    return rebuild(e, tidy)


def first_hit(kind, binders, body):
    """Is this the smallest or largest position that qualifies, so that the loop can stop at the first one it meets?"""
    return kind in ("min", "max") and len(binders) == 1 and (kind == "max") == binders[0][0].endswith("_down") and body[0] in ("var", "add") \
        and constant(combine(poly(body), poly(("var", binders[0][0])), -1)) is not None


def moves(lo, hi):
    """Does the length of this range grow with the data? range(max(0, i - 5), i) has five items at most."""
    lows, highs = (lo[1:] if lo[0] == "max2" else (lo,)), (hi[1:] if hi[0] == "min2" else (hi,))
    return all(constant(combine(poly(h), poly(l), -1)) is None for h in highs for l in lows)


# --- bounds -------------------------------------------------------------------------------------------------------------


def bound(e, ranges: dict, top: bool):
    """The largest (or smallest) value e can take while each variable v of `ranges` runs over ranges[v] = (low, high).

    `ranges` lists the outer variables first. The result no longer mentions any of them. None if it cannot be told.
    """
    p = poly(e)
    for v in reversed(ranges):
        for m, c in list(p.items()):
            if m == (("var", v),):
                low, high = ranges[v]
                p = combine(combine(p, {m: c}, -1), scale(poly(("sub", high, ONE) if top == (c > 0) else low), c))
            elif any(v in free(a) for a in m):
                inner = _bound_atom(m[0], ranges, top == (c > 0)) if len(m) == 1 else None
                if inner is None:
                    return None
                p = combine(combine(p, {m: c}, -1), scale(poly(inner), c))
    out = expression(p)
    return None if free(out) & ranges.keys() else out


def trim(e, ranges: dict):
    """Drop min, max and if where the ranges of the variables already decide them."""
    if e[0] == "reduce":
        _, kind, binders, conditions, body, default = e
        inner, loops = dict(ranges), []
        for v, lo, hi in binders:
            lo, hi = trim(lo, inner), trim(hi, inner)
            loops.append((v, lo, hi))
            inner[v] = (lo, hi)
        return "reduce", kind, tuple(loops), tuple(trim(c, inner) for c in conditions), trim(body, inner), trim(default, ranges) if default else None
    if e[0] in LEAVES:
        return e
    e = rebuild(e, lambda x: trim(x, ranges))
    if e[0] in ("min2", "max2"):
        for x, y in ((e[1], e[2]), (e[2], e[1])):
            gap = bound(("sub", x, y) if e[0] == "min2" else ("sub", y, x), ranges, True)
            if gap is not None and (constant(poly(gap)) or 0) <= 0 and constant(poly(gap)) is not None:
                return x
    if e[0] == "if" and e[1][0] in ("lt", "le"):
        gap = ("sub", e[1][1], e[1][2]) if e[1][0] == "lt" else ("sub", ("sub", e[1][1], e[1][2]), ONE)
        most, least = bound(gap, ranges, True), bound(gap, ranges, False)
        if most is not None and constant(poly(most)) is not None and constant(poly(most)) < 0:
            return e[2]
        if least is not None and constant(poly(least)) is not None and constant(poly(least)) >= 0:
            return e[3]
    return e


def _bound_atom(atom, ranges, top):
    k = atom[0]
    if k == "var":
        low, high = ranges[atom[1]]
        outer = {v: r for v, r in ranges.items() if v != atom[1]}
        return bound(("sub", high, ONE) if top else low, outer, top)
    if k == "if" and atom[1][0] == "lt" and atom[1][2] == ZERO and atom[2][0] == "max2" and atom[3][0] == "min2" and ZERO in atom[2]:
        # A slice bound that may count from the end stays inside the list whatever it is.
        size = next((x for x in atom[3][1:] if x != atom[1][1]), None)
        if size is not None and not free(size) & ranges.keys() and tidy(atom[2]) == tidy(("max2", ZERO, ("add", size, atom[1][1]))):
            return size if top else ZERO
    if k in ("min2", "max2", "if"):
        parts = [bound(x, ranges, top) for x in atom[-2:]]
        if None in parts:
            known = [x for x in parts if x is not None]
            return known[0] if known and (k == "min2") == top and k != "if" else None
        if parts[0] == parts[1]:
            return parts[0]
        return ("max2" if top else "min2", *parts) if k == "if" else (k, *parts)
    if k == "mod" and atom[2][0] == "int" and atom[2][1] > 0:
        return ("int", atom[2][1] - 1) if top else ZERO
    if k == "floordiv" and atom[2][0] == "int" and atom[2][1] > 0:
        inner = bound(atom[1], ranges, top)
        return inner and ("floordiv", inner, atom[2])
    return None
