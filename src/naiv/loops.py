"""`for` statements -> reductions.

A loop that only collects (count += 1, best = max(best, x), table[i] += x, out.append(x), found = True) says the same as a sum, a
maximum or a list, so that is what it becomes. A loop where one step depends on the last in another way is refused, not guessed at.
"""
from __future__ import annotations

import ast
from collections import namedtuple

from .core import FALSE, ONE, TRUE, ZERO, bound, conjuncts, constant, fold_and, fold_or, free, neat, poly, rebuild, substitute, tables, tidy, walk

Update = namedtuple("Update", "kind binders conditions value index node when")  # kind: sum, min, max, any, set, append

INSTEAD = "a list of its own for each step of a loop is not possible: reduce the items directly, as in min(a[i:i + 2]) or sum(1 for x in a[:i] if x == d)"
ORDER = "fill the table in order, each entry from earlier ones: for i in range(n): for j in range(i): t[i] = max(t[i], t[j] + 1)"


class Loop:
    """One `for` statement while it is being read."""

    def __init__(self, node, binders, outside):
        self.node, self.binders, self.outside = node, binders, outside
        self.updates = {}  # name from outside the loop -> what happens to it
        self.mine = set()  # names that live inside one step
        self.stops = []  # the conditions under which each `break` is reached


class Retype(Exception):
    """A list that starts empty turns out to hold something else than whole numbers."""

    def __init__(self, array, type_):
        self.array, self.type = array, type_


def said(key):
    """What the program calls the name behind a key."""
    return key.partition("@")[0]


class Loops:
    """Mixed into the front end."""

    def for_statement(self, s, scope):
        """Run a loop outside any other loop: its results go into the scope. Returns a test and value if it can return."""
        mark, before, overwritten = self.mark(), dict(scope), self.overwritten
        for _ in range(4):
            self.overwritten = set()  # names that some inner loop uses for values of its own
            try:
                return self.whole_loop(s, scope, before)
            except Retype as found:
                self.back_to(mark)
                scope.clear()
                scope.update(before)
                self.unit.arrays[found.array].type = found.type
            finally:
                self.overwritten = overwritten
        self.fail(s, "a list that holds different types")

    def whole_loop(self, s, scope, before):
        updates = self.collect(s, scope, True).updates
        back = updates.pop("return", None)
        keys = {n: scope[n][1] for n in updates if before[n][0] == "array"}
        done = self.settle_tables({keys[n]: updates[n] for n in keys}, {keys[n]: before[n] for n in keys})

        def final(found):
            return [self.with_tables(u, done) for u in found]
        for n in scope.keys() & before.keys():
            if n[0] != "#" and scope[n][0] == "busy" and scope[n] != before[n] and n not in updates:  # the loop never gets to the line that changes it
                scope[n] = ("gone", n) if n in self.overwritten else before[n]
        for name, found in updates.items():
            scope[name] = done[keys[name]][0] if name in keys else self.settle_update(name, final(found), before[name])
        return self.leaves(final(back), s) if back else None

    def leaves(self, back, node):
        """(when a loop returns, what) for all the places where it does."""
        values = {u.value for u in back}
        if len(values) == 1 and self.scalar(back[0].value) and not free(back[0].value[0]) - self.scalars():
            out = None
            for u in back:
                one = ("reduce", "any", u.binders, u.conditions, TRUE, None)
                out = one if out is None else ("or", out, one)
            return self.keep("test", (out, "bool"))[0], values.pop()
        if len(back) > 1 and any(len(u.binders) != 1 for u in back):
            self.fail(node, "a loop that returns different values in different places", "return from one place, or compute the value with min or max")
        # The first step that returns, loop by loop from the outside in.
        turn, test = {}, None
        binders = back[0].binders
        for k, (v, lo, hi) in enumerate(binders):
            down = v.endswith("_down")
            w = self.fresh(v.removesuffix("_down").rpartition("_")[0] or "i") + ("_down" if down else "")
            if v in self.naturals:
                self.naturals.add(w)
            here = {**turn, v: ("var", w)}
            if k + 1 < len(binders):
                tests = (("reduce", "any", binders[k + 1:], back[0].conditions, TRUE, None),)
            elif len(back) == 1:
                tests = back[0].conditions
            else:
                tests = (fold_or([fold_and(u.conditions) for u in back]),)
            tests = tuple(substitute(c, here) for c in tests)
            self.unit.written |= {(w, c) for c in tests}
            lo, hi = substitute(lo, turn), substitute(hi, turn)
            first = ("reduce", "max" if down else "min", ((w, lo, hi),), tests, ("var", w), ("sub", lo, ONE) if down else hi)
            turn[v] = self.keep("first", (first, "int"))[0]
            test = test or (("le", lo, turn[v]) if down else ("lt", turn[v], hi))

        def moved(x):
            if x[0] == "tuple":
                return "tuple", tuple(map(moved, x[1]))
            return x if x[0] == "array" else (self.sized(neat(substitute(x[0], turn)), node), x[1])
        out = moved(back[-1].value)
        for u in reversed(back[:-1]):
            out = self.either(neat(substitute(fold_and(u.conditions), turn)), moved(u.value), out, node)
        return test, out

    def collect(self, s, scope, outermost=False):
        """What one `for` statement does to names from outside it. Afterwards the scope no longer knows what the loop has touched."""
        if s.orelse:
            self.fail(s, "for ... else")
        inner, binders, conditions = self.bind(ast.comprehension(s.target, s.iter, [], 0), dict(scope))
        changed = {n for x in ast.walk(ast.Module(s.body, [])) for n in self.targets(x)}
        loop = Loop(s, tuple(binders), {})
        mine = {n.id for n in ast.walk(s.target) if isinstance(n, ast.Name)}
        loop.mine |= mine
        seen = set().union(*map(tables, conditions), *((tables(x[0]) if self.scalar(x) else {x[1]}) for x in map(inner.get, mine) if x))
        for name in sorted(changed & scope.keys()):
            loop.outside[name] = scope[name]
            if scope[name][0] == "array":
                self.only_name(name, scope, s)
                if scope[name][1] in seen:
                    self.fail(s, f"a loop over {name} that changes {name}", "loop over a copy, or over positions: for i in range(len(a))")
            if scope[name][0] != "busy":
                key = f"{name}@{self.fresh()}"  # another list of this name may be filled at the same time, in a function that the loop calls
                if scope[name][0] == "array":
                    self.before_loop[key] = scope[name][1]
                scope[name] = ("busy", key) if scope[name][0] == "array" or self.scalar(scope[name]) else ("gone", name)
            if inner.get(name) == loop.outside[name]:
                inner[name] = scope[name]
        # The loop variable keeps its last value in Python; so do the names set inside. Nothing may rely on that here.
        own = {n.id for x in ast.walk(s) if isinstance(x, ast.For) for n in ast.walk(x.target) if isinstance(n, ast.Name)}
        for name in own | {n for n in loop.outside if self.set_first(n, s.body)}:
            loop.outside.pop(name, None)
            scope[name] = ("gone", name)
            self.overwritten.add(name)
        self.steps(s.body, inner, tuple(conditions), loop)
        if loop.stops:
            self.cut(loop, outermost)
        return loop

    @staticmethod
    def set_first(name, body):
        """Does each step of a loop give the name a new value before anything else happens to it?"""
        for s in body:
            if any(isinstance(x, ast.Name) and x.id == name for x in ast.walk(s)):
                return isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name) and s.targets[0].id == name \
                    and not any(isinstance(x, ast.Name) and x.id == name for x in ast.walk(s.value)) \
                    and not (isinstance(s.value, ast.Constant) and isinstance(s.value.value, bool))
        return False

    def cut(self, loop, outermost):
        """`break`: the loop runs up to and including the first step that reaches one."""
        found = [u for us in loop.updates.values() for u in us]
        depth = len(loop.binders)
        flags = len(loop.updates) == 1 and all(u.kind == "any" for u in found) and len({u.value for u in found}) == 1
        if flags and all(any(u.conditions == c and len(u.binders) == depth for u in found) for c in loop.stops):
            return  # `found = True; break`: later steps could only say the same again
        if len(loop.binders) != 1:
            self.fail(loop.node, "break in a loop over combinations")
        ways = [fold_and(c) for c in loop.stops]
        for u in loop.updates.get("return", []):  # a return ends the loop too
            ways.append(fold_and(u.conditions) if len(u.binders) == depth else ("reduce", "any", u.binders[depth:], u.conditions, TRUE, None))
        test = ways[0]
        for w in ways[1:]:
            test = ("or", test, w)
        (v, lo, hi), = loop.binders
        down = v.endswith("_down")
        w = self.fresh(v.removesuffix("_down").rpartition("_")[0] or "i") + ("_down" if down else "")
        turn = {v: ("var", w)}
        if self.natural(lo):
            self.naturals.add(w)
        if any(x[0] == "busy_get" for x in walk(test)) and outermost:
            self.fail(loop.node, "break that depends on a table the loop is filling", "write it as a function that calls itself")
        tests = tuple(conjuncts(substitute(test, turn)))
        self.unit.written |= {(w, c) for c in tests}
        end = ("reduce", "max" if down else "min", ((w, lo, hi),), tests, ("var", w) if down else ("add", ("var", w), ONE), lo if down else hi)
        new = (v, end, hi) if down else (v, lo, end)
        for name, us in loop.updates.items():
            loop.updates[name] = [u._replace(binders=(new, *u.binders[1:])) for u in us]

    @staticmethod
    def targets(x):
        """Names that a statement gives a new value or changes."""
        if isinstance(x, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for t in x.targets if isinstance(x, ast.Assign) else [x.target]:
                for y in t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]:
                    while isinstance(y, ast.Subscript):
                        y = y.value
                    if isinstance(y, ast.Name):
                        yield y.id
        elif isinstance(x, ast.Expr) and isinstance(x.value, ast.Call) and isinstance(x.value.func, ast.Attribute) and isinstance(x.value.func.value, ast.Name):
            yield x.value.func.value.id
        elif isinstance(x, ast.For):
            for y in ast.walk(x.target):
                if isinstance(y, ast.Name):
                    yield y.id

    def steps(self, body, scope, conditions, loop):
        """Read the statements of one step. Returns what must hold for the statement after them to run, or None if it never does."""
        go = []

        def note(name, kind, value, node, index=None):
            self.clock += 1
            loop.updates.setdefault(name, []).append(Update(kind, loop.binders, tuple(conditions), value, index, node, self.clock))
        for s in body:
            self.clock += 1
            if isinstance(s, ast.Pass) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue
            if isinstance(s, ast.Continue):
                return None
            if isinstance(s, ast.Break):
                loop.stops.append(tuple(conditions))
                return None
            if isinstance(s, ast.Return):
                note("return", "any", self.returned(s.value, scope, s), s)
                return None
            if isinstance(s, ast.If):
                extreme = self.extreme_if(s, scope)
                if extreme:
                    note(*extreme, s)
                    continue
                test = self.holds(s.test, scope)
                yes, no = conjuncts(test), conjuncts(("not", test))
                last = loop.binders[-1][0]
                self.unit.written |= {(last, c) for c in (*yes, *no)}
                one, other = dict(scope), dict(scope)
                after = self.steps(s.body, one, (*conditions, *yes), loop), self.steps(s.orelse, other, (*conditions, *no), loop)
                if after == (None, None):
                    return None
                if after[0] is None:
                    extra = [*no, *after[1]]
                elif after[1] is None:
                    extra = [*yes, *after[0]]
                else:
                    extra = [("or", fold_and([*yes, *after[0]]), fold_and([*no, *after[1]]))] if after[0] or after[1] else []
                self.unit.written |= {(last, c) for c in extra}
                self.join(scope, test, one if after[0] is not None else None, other if after[1] is not None else None, s)
                conditions = (*conditions, *extra)
                go += extra
                continue
            if isinstance(s, ast.For):
                deeper = self.collect(s, scope)
                for name, value in deeper.outside.items():
                    if name not in deeper.updates:  # never reached
                        scope[name] = ("gone", name) if name in self.overwritten else value
                for name, found in deeper.updates.items():
                    if name in loop.mine:
                        scope[name] = self.shared(name, self.settle_update(name, found, deeper.outside[name], False))
                    else:
                        loop.updates.setdefault(name, []).extend(u._replace(binders=(*loop.binders, *u.binders), conditions=(*conditions, *u.conditions)) for u in found)
                continue
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "append" and len(s.value.args) == 1:
                name = s.value.func.value.id if isinstance(s.value.func.value, ast.Name) else None
                if name not in loop.outside:
                    self.fail(s, f"append to {name}, which this loop makes itself", "make the list before the loop")
                note(name, "append", self.expr(s.value.args[0], scope), s)
                continue
            if isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                self.assignment(s, scope, loop, note)
                continue
            self.fail(s, f"{type(s).__name__.lower()} inside a loop", "a loop may count, collect, and compare; anything else has to be a function")
        return go

    def join(self, scope, test, one, other, node):
        """The scope after an if: `one` and `other` are the scopes at the end of its branches, None for a branch that leaves."""
        for name in {n for n in (*(one or {}), *(other or {})) if n[0] != "#"}:
            a, b = (one if one is not None else other).get(name), (other if other is not None else one).get(name)
            if a == b:
                scope[name] = a
            elif a is not None and b is not None and self.scalar(a) and self.scalar(b) and ("text" in (a[1], b[1])) == (a[1] == b[1] == "text"):
                scope[name] = self.shared(name, self.choose(test, a, b, node))
            elif a is not None and b is not None and a[0] == b[0] == "array":
                frozen = any(self.second_name(place, x) for place, x in ((one, a), (other, b)))
                scope[name] = self.one_list(test, a, b, node, name, frozen) or ("gone", name)
            else:
                scope[name] = ("gone", name)

    def second_name(self, scope, x):
        """Can a list be reached in some other way than by this one name?"""
        array = self.unit.arrays[x[1]]
        return array.kind == "input" or array.frozen or x[1] in self.foreign or sum(1 for n, y in scope.items() if n[0] != "#" and y[0] in ("array", "row") and y[1] == x[1]) > 1

    def assignment(self, s, scope, loop, note):
        outside, mine = loop.outside, loop.mine
        if isinstance(s, ast.Assign) and len(s.targets) > 1:
            self.fail(s, "a chained assignment inside a loop", "write one assignment for each name")
        target = s.target if not isinstance(s, ast.Assign) else s.targets[0]
        if isinstance(target, ast.Tuple) and isinstance(s.value, ast.Tuple) and len(target.elts) == len(s.value.elts) and not any(n in outside for n in self.targets(s)):
            for t, v in zip(target.elts, [self.argument(v, scope) for v in s.value.elts]):
                self.assign(t, v, scope)
                mine.add(t.id)
            return
        name, index = (target.id, None) if isinstance(target, ast.Name) else (None, None)
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            name = target.value.id
            index, t = self.expr(target.slice, scope)
            if t != "int":
                self.fail(s, "an index that is not a whole number")
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Subscript) and isinstance(target.value.value, ast.Name):
            self.fail(s, "a table with two indices filled by a loop", "write it as a function of two arguments that calls itself")
        if name is None or s.value is None:
            self.fail(s, "this assignment")
        if name not in outside:  # a name that lives inside one step of the loop
            if index is not None:
                self.fail(s, f"{name} filled inside the loop that makes it", "give it a function of its own")
            if isinstance(s, ast.AugAssign):
                scope[name] = self.shared(name, self.expr(ast.copy_location(ast.BinOp(ast.copy_location(ast.Name(name, ast.Load()), s), s.op, s.value), s), scope))
            elif self.is_list(s.value, scope):
                self.fail(s, f"the list {name} made inside a loop", INSTEAD)
            else:
                scope[name] = self.shared(name, self.expr(s.value, scope))
            mine.add(name)
            return
        same = ast.dump(ast.parse(ast.unparse(target), mode="eval").body)

        def is_target(n):
            return ast.dump(ast.parse(ast.unparse(n), mode="eval").body) == same
        v = s.value
        if isinstance(s, ast.AugAssign):
            if not isinstance(s.op, (ast.Add, ast.Sub)):
                self.fail(s, f"{ast.unparse(s)}", "loops can add up, or take the min or max")
            value = self.number(self.expr(v, scope), s)
            return note(name, "sum", value if isinstance(s.op, ast.Add) else (("fneg" if value[1] == "float" else "neg", value[0]), value[1]), s, index)
        if isinstance(v, ast.BinOp) and isinstance(v.op, ast.Add) and (is_target(v.left) or is_target(v.right)):
            return note(name, "sum", self.number(self.expr(v.right if is_target(v.left) else v.left, scope), s), s, index)
        if isinstance(v, ast.BinOp) and isinstance(v.op, ast.Sub) and is_target(v.left):
            e, t = self.number(self.expr(v.right, scope), s)
            return note(name, "sum", (("fneg" if t == "float" else "neg", e), t), s, index)
        if isinstance(v, ast.Call) and self.called(v, scope) in ("min", "max") and len(v.args) == 2 and not v.keywords and any(map(is_target, v.args)):
            if self.odd == 2 and not is_target(v.args[0]):
                self.fail(s, "nan in the data, and a min or max whose first argument is the new value", f"write {v.func.id}({ast.unparse(target)}, ...)")
            value = self.expr(v.args[1] if is_target(v.args[0]) else v.args[0], scope)
            return note(name, v.func.id, value if value[1] == "bool" else self.number(value, s), s, index)
        if isinstance(v, ast.Constant) and isinstance(v.value, bool) and index is None:
            return note(name, "any", (TRUE if v.value else FALSE, "bool"), s)
        if index is not None:
            return note(name, "set", self.expr(v, scope), s, index)
        self.fail(s, f"{name} takes a new value in every step", "a loop can add up, or take the min or max; for anything else write a function that calls itself")

    def extreme_if(self, s, scope):
        """if x > best: best = x"""
        if s.orelse or len(s.body) != 1 or not isinstance(s.body[0], ast.Assign) or not isinstance(s.test, ast.Compare) or len(s.test.ops) != 1:
            return None
        t, (target,), v = s.test, s.body[0].targets[:1], s.body[0].value
        if len(s.body[0].targets) != 1 or not isinstance(target, ast.Name) or scope.get(target.id, ("",))[0] != "busy":
            return None
        left, right = ast.dump(t.left), ast.dump(t.comparators[0])
        best = ast.dump(ast.Name(target.id, ast.Load()))
        up = isinstance(t.ops[0], (ast.Gt, ast.GtE))
        if not up and not isinstance(t.ops[0], (ast.Lt, ast.LtE)) or ast.dump(v) not in (left, right) or best not in (left, right) or left == right or ast.dump(v) == best:
            return None
        if left == best:
            up = not up
        return target.id, "max" if up else "min", self.number(self.expr(v, scope), s)

    # --- what a name holds after the loop -----------------------------------------------------------------------------

    def settle_update(self, name, found, before, outermost=True):
        """The value of a plain name after a loop."""
        first = found[0]
        kinds = {u.kind for u in found}
        if before[0] == "gone":
            self.on_Name(ast.copy_location(ast.Name(name, ast.Load()), first.node), {name: before})
        if not self.scalar(before) or any(u.index is not None for u in found) or len(kinds) > 1 or "append" in kinds:
            self.fail(first.node, f"{name} is changed in more than one way", "use a second name, or write a function that calls itself")
        for u in found:
            if any(x[0] == "busy_get" for e in (*u.conditions, u.value[0], *(y for b in u.binders for y in b[1:])) for x in walk(e)) and outermost:
                self.fail(u.node, "a table is read while the loop is still filling it", ORDER)
        kind = first.kind
        if kind == "any":
            values = {u.value[0] for u in found}
            if before[1] != "bool":
                self.fail(first.node, f"{name} starts as something else than True or False", "set a flag to False before the loop and to True inside it")
            if len(values) > 1:
                self.fail(first.node, f"{name} is set to True in one place and to False in another", "set a flag to False before the loop and to True inside it")
            value = values.pop()
            out = before[0]
            for u in found:
                out = ("if", ("reduce", "any", u.binders, u.conditions, TRUE, None), value, out)
            if value == TRUE and before[0] == FALSE and len(found) == 1:
                out = out[1]
            return self.keep(name, (out, "bool")) if outermost else (out, "bool")
        out = self.number(before, first.node)
        truths = before[1] == "bool" and all(u.value[1] == "bool" for u in found)
        for u in found:
            u = u._replace(value=self.number(u.value, u.node))
            e, t = u.value
            if kind == "sum" and t == "float":
                out = ("reduce", "sum", u.binders, u.conditions, e, out[0] if out[1] == "float" else ("float_", out[0])), t  # added to what was there, one by one
            elif kind == "sum":
                out = self.arithmetic("add", out, (("reduce", "sum", u.binders, u.conditions, e, None), t), u.node)
            else:
                start, new, t2 = self.pair(out, u.value, u.node, exact=True)
                if t2 != out[1]:
                    self.fail(u.node, f"{name} mixes whole numbers and floats", "start it with a number of the same type")
                # A nan is never less or more than anything, so it never replaces what was found before.
                tests = (*u.conditions, ("feq", new, new)) if self.odd == 2 and t2 == "float" else u.conditions
                best = ("reduce", kind, u.binders, tests, new, start)
                out = (("f" if t2 == "float" else "") + kind + "2", start, best), t2
        out = (("ne", out[0], ZERO), "bool") if truths and kind != "sum" else out
        return self.keep(name, out) if outermost else out

    def with_tables(self, u, done, leave=()):
        """An update in which entries of tables filled by the same loop are read from the finished tables."""
        def turn(e, ranges):
            if e[0] == "reduce":
                _, kind, binders, conditions, value, default = e
                inner, loops = dict(ranges), []
                for x, a, b in binders:
                    loops.append((x, turn(a, inner), turn(b, inner)))
                    inner[x] = (a, b)
                return "reduce", kind, tuple(loops), tuple(turn(c, inner) for c in conditions), turn(value, inner), default and turn(default, ranges)
            if e[0] != "busy_get":
                return rebuild(e, lambda x: turn(x, ranges))
            name, when = e[1]
            at = turn(e[2], ranges)
            if name in leave:
                return e[0], e[1], at
            made, ready = done.get(name, (None, None))
            if made is None or ready is None:
                self.fail(u.node, f"{said(name)} is read while the loop is still filling it", ORDER)
            array, (v, last, inner) = self.unit.arrays[made[1]], ready
            got = ("get", array.name, at)
            if at == ("var", v):
                if when < last or len(u.binders) > 1 and u.binders[1][0] in inner:  # an inner loop is still changing it
                    self.fail(u.node, f"{said(name)} is read before its entry is final", ORDER)
                return got
            gap, least = bound(tidy(("sub", at, ("var", v))), ranges, True), bound(at, ranges, False)
            tests = []
            if least is None or not self.natural(least):
                tests.append(("le", ZERO, at))
            if gap is None or constant(poly(gap)) is None or constant(poly(gap)) >= 0:
                tests.append(("lt", at, ("var", v)))
            return ("if", fold_and(tests), got, ("stop",)) if tests else got
        if not any(x[0] == "busy_get" for e in (*u.conditions, u.value[0], *([u.index] if u.index else []), *(y for b in u.binders for y in b[1:])) for x in walk(e)):
            return u
        ranges, binders = {}, []
        for x, a, b in u.binders:
            binders.append((x, turn(a, ranges), turn(b, ranges)))
            ranges[x] = (a, b)
        conditions = tuple(turn(c, ranges) for c in u.conditions)
        last = u.binders[-1][0]
        self.unit.written |= {(last, c) for c, old in zip(conditions, u.conditions) if (last, old) in self.unit.written}
        return u._replace(binders=tuple(binders), conditions=conditions, value=(turn(u.value[0], ranges), u.value[1]), index=u.index and turn(u.index, ranges))

    def settle_tables(self, updates, before):
        """Lists changed by one loop: key -> (the new list, (loop variable, when an entry is final, the inner loops that change it) if later
        steps may read it)."""
        done, left = {}, dict(updates)

        def reads(found):
            return {x[1][0] for u in found for e in (*u.conditions, u.value[0], *([u.index] if u.index else []), *(y for b in u.binders for y in b[1:])) for x in walk(e) if x[0] == "busy_get"}
        while left:
            free_ = [n for n, found in left.items() if not (reads(found) - {n}) & left.keys()]
            names = free_[:1] or list(left)
            for n in names:
                left[n] = [self.with_tables(u, done, names) for u in left[n]]
            if len(names) > 1:
                done |= self.fill(names, left, before)
            else:
                done[names[0]] = self.settle_list(names[0], left[names[0]], before[names[0]])
            for n in names:
                del left[n]
        return done

    def settle_list(self, key, found, before):
        old, name = self.unit.arrays[before[1]], said(key)
        found = [w._replace(value=self.number(w.value, w.node)) if w.value[1] == "bool" and w.kind in ("min", "max") else w for w in found]
        u = found[0]
        if len(old.sizes) != 1:
            self.fail(u.node, f"{name} has two dimensions")
        (v, lo, hi), kinds = u.binders[0], {w.kind for w in found}
        reads = any(x[0] == "busy_get" for w in found for e in (*w.conditions, w.value[0], *([w.index] if w.index else []), *(y for b in w.binders for y in b[1:])) for x in walk(e))
        if "append" in kinds:
            if len(found) > 1:
                self.fail(u.node, f"{name} grows in more than one place", "append in one place, or build the list as [... for ...]")
            empty = constant(poly(old.sizes[0])) == 0
            varying = u.conditions or len(u.binders) > 1 or any(x[0] == "reduce" for y in (lo, hi) for x in walk(y))
            if varying and (reads or not empty):
                self.fail(u.node, f"append to {name} here", "start with an empty list that the loop does not read, or append exactly once in each step")
            if varying:
                return ("array", self.collected(self.fresh(name), u.binders, u.conditions, u.value, name, u.node)), None
            if not reads and empty:
                return self.new_list(name, v, lo, hi, u.value, u.node), None
            return self.append(key, u, old), None
        if reads or "set" in kinds or len(kinds) > 1:
            return self.fill([key], {key: found}, {key: before})[key]
        k = self.fresh("at")
        me = ("var", k)
        out = self.start_of(old, me)
        for w in found:
            e, t = w.value
            if t == "int" and old.type == "float":
                e, t = ("float_" if w.kind == "sum" else "exact", e), "float"
            if t != old.type:
                self.fail(w.node, f"{name} mixes values of different types", "start it with [0.0] * n if it holds floats")
            hit = (*w.conditions, ("eq", self.wrapped(w.index, old.sizes[0]), me))
            if w.kind == "sum" and t == "float":
                out = ("reduce", "sum", w.binders, hit, e, out[0]), t
            elif w.kind == "sum":
                out = self.arithmetic("add", out, (("reduce", "sum", w.binders, hit, e, None), t), w.node)
            else:
                tests = (*hit, ("feq", e, e)) if self.odd == 2 and t == "float" else hit
                out = (("f" if t == "float" else "") + w.kind + "2", out[0], ("reduce", w.kind, w.binders, tests, e, out[0])), t
        self.naturals.add(k)
        made = self.add_list(name, k, old.sizes[0], out, u.node)
        self.unit.arrays[made[1]].loops = max(len(w.binders) for w in found)
        same = all(w.binders[0] == (v, lo, hi) and w.index == ("var", v) for w in found) and not v.endswith("_down") and self.natural(lo)
        return made, (v, max(w.when for w in found), self.inner_loops(found)) if same else None

    @staticmethod
    def inner_loops(found):
        """The loops right inside the outermost one in which updates happen."""
        return {w.binders[1][0] for w in found if len(w.binders) > 1}

    def start_of(self, old, at):
        """An entry of a list as it was before the loop."""
        return (("get", old.name, at), old.type) if not (old.kind == "list" and not free(old.body)) else (old.body, old.type)

    def wrapped(self, index, size):
        return index if self.natural(index) else ("if", ("lt", index, ZERO), ("add", index, size), index)

    def fill(self, names, updates, before):
        """table[i] = ... table[j] ... with j < i: a recursive function in disguise. Several tables that read each other become one function
        with the number of the table as a second argument."""
        first = updates[names[0]][0]
        v, lo, hi = first.binders[0]
        if any(x[0] == "busy_get" for y in (lo, hi) for x in walk(y)):
            self.fail(first.node, "a loop whose length depends on the table it fills", ORDER)
        olds = [self.unit.arrays[before[n][1]] for n in names]
        t, size = olds[0].type, {n: old.sizes[0] for n, old in zip(names, olds)}
        updates = {n: [w._replace(value=self.number(w.value, w.node)) if w.value[1] == "bool" and w.kind in ("min", "max") else w for w in updates[n]] for n in names}
        inside = {n: self.inner_loops(updates[n]) for n in names}
        if constant(poly(lo)) is not None and constant(poly(lo)) < 0:
            self.fail(first.node, f"{said(names[0])} is filled from a negative index on", ORDER)
        for n, old in zip(names, olds):
            if len(old.sizes) != 1:
                self.fail(first.node, f"{said(n)} has two dimensions")
            if old.type != t:
                self.fail(first.node, f"{', '.join(map(said, names))} read each other but hold different types")
            if len({w.kind for w in updates[n]}) > 1 and any(w.index != ("var", v) for w in updates[n]):
                self.fail(first.node, f"{said(n)} is changed in more than one way", "give each kind of change a list of its own")
            for w in updates[n]:
                if w.binders[0] != (v, lo, hi) or w.index != ("var", v) or v.endswith("_down"):
                    self.fail(w.node, f"{said(n)} is filled in an order that naiv does not follow", ORDER)
            inner = {}
            for w in updates[n]:
                for b in w.binders[1:]:
                    inner.setdefault(b[0], set()).add(w.kind)
            if any(len(kinds) > 1 for kinds in inner.values()):
                self.fail(first.node, f"{said(n)} is changed in more than one way in one inner loop", "give each kind of change a loop of its own")
        table, k, which = self.fresh(said(names[0])), self.fresh("at"), self.fresh("table")
        final = {n: max(w.when for w in updates[n]) for n in names}
        values = {n: [(0, self.start_of(old, ("var", v))[0])] for n, old in zip(names, olds)}  # an entry after each change made to it in its step

        def call(n, at):
            return ("call", table, at, ("int", names.index(n))) if len(names) > 1 else ("call", table, at)

        def turn(e, ranges, node, alone):
            if e[0] == "reduce":
                _, kind, binders, conditions, value, default = e
                inner, loops = dict(ranges), []
                for x, a, b in binders:
                    loops.append((x, turn(a, inner, node, False), turn(b, inner, node, False)))
                    inner[x] = (a, b)
                return ("reduce", kind, tuple(loops), tuple(turn(c, inner, node, False) for c in conditions), turn(value, inner, node, False),
                        default and turn(default, ranges, node, alone))
            if e[0] != "busy_get":
                return rebuild(e, lambda x: turn(x, ranges, node, alone))
            (n, when), at = e[1], turn(e[2], ranges, node, alone)
            if n not in names:
                self.fail(node, f"{said(n)} is read while the loop is still filling it", ORDER)
            if at == ("var", v):  # this step's own entry, as it is at that moment
                if when > final[n] and n != name and not (len(w.binders) > 1 and w.binders[1][0] in inside[n]):
                    return call(n, at)
                if n != name or not alone:
                    self.fail(node, f"{said(n)} is read where it may not be final yet", ORDER)
                return [x for made, x in values[n] if made < when][-1]
            gap, least = bound(tidy(("sub", at, ("var", v))), ranges, True), bound(at, ranges, False)
            c = constant(poly(gap)) if gap is not None else None
            if c is None or c >= 0:
                self.fail(node, f"{said(n)} is read where it may not be final yet", ORDER)
            if least is not None and self.natural(least):
                return call(n, at)
            # A negative index counts from the end, where the entries still are as they were before the loop.
            end = tidy(("add", at, size[n]))
            return ("if", ("le", ZERO, at), call(n, at), ("if", ("lt", ("var", v), end), self.start_of(olds[names.index(n)], end)[0], ("stop",)))
        bodies = []
        for name in names:
            for w in updates[name]:
                alone = len(w.binders) == 1
                ranges, inner = {v: (lo, hi)}, []
                for x, a, b in w.binders[1:]:
                    inner.append((x, turn(a, ranges, w.node, False), turn(b, ranges, w.node, False)))
                    ranges[x] = (a, b)
                value, s = w.value
                if s == "int" and t == "float":
                    value, s = ("float_" if w.kind == "sum" else "exact", value), t
                if s != t:
                    self.fail(w.node, f"{said(name)} mixes values of different types", "start it with [0.0] * n if it holds floats")
                tests = [turn(c, ranges, w.node, alone) for c in w.conditions]
                value, out = turn(value, ranges, w.node, alone), values[name][-1][1]
                plus = ("f" if t == "float" else "") + ("add" if w.kind == "sum" else w.kind + "2")
                if not alone:
                    if w.kind == "set":
                        self.fail(w.node, f"{said(name)} is overwritten in an inner loop", ORDER)
                    if self.odd == 2 and t == "float" and w.kind != "sum":
                        tests.append(("feq", value, value))
                    if w.kind == "sum" and t == "float":
                        new = ("reduce", "sum", tuple(inner), tuple(tests), value, out)
                    else:
                        new = (plus, out, ("reduce", w.kind, tuple(inner), tuple(tests), value, None if w.kind == "sum" else out))
                else:
                    new = value if w.kind == "set" else (plus, out, value)
                    for c in reversed(tests):
                        new = ("if", c, new, out)
                values[name].append((w.when, self.sized(neat(new), w.node)))
            bodies.append(values[name][-1][1])
        body, start = bodies[-1], self.start_of(olds[-1], ("var", k))[0]
        for n in reversed(range(len(names) - 1)):
            one = ("eq", ("var", which), ("int", n))
            body, start = ("if", one, bodies[n], body), ("if", one, self.start_of(olds[n], ("var", k))[0], start)
        from .front import Array
        body = ("if", ("and", ("le", lo, ("var", k)), ("lt", ("var", k), hi)), substitute(body, {v: ("var", k)}), start)
        if not self.natural(lo):
            body = ("if", ("le", ZERO, lo), body, ("stop",))
        made = Array(table, t, [], "function", (k,) if len(names) == 1 else (k, which), body, shown=said(names[0]), line=first.node.lineno)
        if free(body) - {k, which} - self.scalars():
            self.fail(first.node, f"{said(names[0])} is built inside another loop", INSTEAD)
        self.settled(first.node, body)
        self.unit.arrays[table] = made
        self.unit.steps.append(made)
        out = {}
        for n in names:
            i = self.fresh("i")
            out[n] = self.add_list(said(n), i, size[n], (call(n, ("var", i)), t), first.node), (v, final[n], inside[n])
        return out

    def append(self, key, u, old):
        """out.append(...) to a list that is not empty, or with entries computed from earlier ones."""
        (v, lo, hi), (value, t), name = u.binders[0], u.value, said(key)
        if v.endswith("_down"):
            self.fail(u.node, "append in a loop that runs backwards, to a list that is read or not empty")
        length = old.sizes[0]
        empty = constant(poly(length)) == 0
        if t == "int" and old.type == "float":
            value, t = ("exact", value), "float"
        if t != old.type and empty and any(x[0] == "busy_get" for x in walk(value)):
            raise Retype(old.name, t)
        if t != old.type and not empty:
            self.fail(u.node, f"{name} mixes values of different types", "start it with [0.0] if it holds floats")
        table, k = self.fresh(name), self.fresh("at")
        me = ("var", k)  # the length of the list just before this append

        def turn(e):
            if e[0] != "busy_get":
                return rebuild(e, turn)
            at = turn(e[2])
            c = constant(poly(at))
            if e[1][0] != key:
                self.fail(u.node, f"{said(e[1][0])} is read while the loop is still filling it", ORDER)
            if c is not None and c < 0:
                at = tidy(("add", me, at))
                return ("if", ("le", ZERO, at), ("call", table, at), ("stop",))
            return ("if", ("and", ("le", ZERO, at), ("lt", at, me)), ("call", table, at), ("stop",))
        if any(x[0] == "reduce" and any(y[0] == "busy_get" for y in walk(x)) for x in walk(value)):
            self.fail(u.node, f"{name} is read in an inner loop while it grows", "write it as a function that calls itself")
        place = {v: tidy(("add", ("sub", me, length), lo))}
        body = turn(neat(substitute(value, place)))
        if not empty:
            body = ("if", ("lt", me, length), self.start_of(old, me)[0], body)
        from .front import Array
        self.naturals.add(k)
        made = Array(table, t, [], "function", (k,), body, shown=name, line=u.node.lineno)
        if free(body) - {k} - self.scalars():
            self.fail(u.node, f"{name} is built inside another loop", INSTEAD)
        self.unit.arrays[table] = made
        self.unit.steps.append(made)
        i = self.fresh("i")
        return self.add_list(name, i, tidy(("add", length, ("max2", ZERO, ("sub", hi, lo)))), (("call", table, ("var", i)), t), u.node)

    def new_list(self, name, v, lo, hi, value, node):
        place = ("sub", ("sub", hi, ONE), ("var", v)) if v.endswith("_down") else ("add", ("var", v), lo)
        body = neat(substitute(value[0], {v: place})) if place != ("add", ("var", v), ZERO) else value[0]
        return self.add_list(name, v, self.length(lo, hi), (body, value[1]), node)

    def add_list(self, name, v, size, value, node):
        from .front import Array
        made = Array(self.fresh(name), value[1], [size], "list", (v,), value[0], (ZERO,), name, node.lineno)
        if (free(value[0]) | free(size)) - {v} - self.scalars():
            self.fail(node, f"{name} is built inside another loop", INSTEAD)
        self.settled(node, value[0], size)
        self.unit.arrays[made.name] = made
        self.unit.steps.append(made)
        return "array", made.name
