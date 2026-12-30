"""`for` statements -> reductions.

A loop that only collects (count += 1, best = max(best, x), table[i] += x, out.append(x), found = True) says the same as a sum, a
maximum or a list, so that is what it becomes. A loop where one step depends on the last in another way is refused, not guessed at.
"""
from __future__ import annotations

import ast
from collections import namedtuple

from .core import FALSE, ONE, TRUE, ZERO, bound, conjuncts, constant, free, poly, rebuild, substitute, tidy, walk

Update = namedtuple("Update", "kind binders conditions value index node")  # kind: sum, min, max, any, set, append


class Loops:
    """Mixed into the front end."""

    def for_statement(self, s, scope, f):
        """Run a loop outside any other loop: its results go into the scope. Returns a test and value if it can return."""
        updates = self.collect(s, scope)
        back = updates.pop("return", None)
        for name, found in updates.items():
            scope[name] = self.settle_update(name, found, scope, scope[name])
        if back:
            values = {u.value for u in back}
            if len(values) != 1:
                self.fail(s, "a loop that returns different values", "return True or False from the loop, or compute the value with min or max")
            tests = [("reduce", "any", u.binders, u.conditions, TRUE, None) for u in back]
            out = tests[0]
            for t in tests[1:]:
                out = ("or", out, t)
            return out, (values.pop(), "bool")
        return None

    def collect(self, s, scope):
        """What one `for` statement does to names from outside it."""
        if s.orelse:
            self.fail(s, "for ... else")
        inner, binders, conditions = self.bind(ast.comprehension(s.target, s.iter, [], 0), dict(scope))
        changed = {n for x in ast.walk(ast.Module(s.body, [])) for n in self.targets(x)}
        outside = {}
        for name in changed & scope.keys():
            outside[name] = scope[name]
            if scope[name][0] == "array":
                self.scope_before_loop[name] = scope[name][1]
            inner[name] = ("busy", name)
        updates = {}
        self.steps(s.body, inner, tuple(binders), tuple(conditions), updates, outside, set(), s)
        return updates

    @staticmethod
    def targets(x):
        if isinstance(x, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for t in x.targets if isinstance(x, ast.Assign) else [x.target]:
                for y in t.elts if isinstance(t, ast.Tuple) else [t]:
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

    def steps(self, body, scope, binders, conditions, updates, outside, mine, loop):
        def note(name, kind, value, node, index=None, extra=()):
            updates.setdefault(name, []).append(Update(kind, binders, (*conditions, *extra), value, index, node))
        for s in body:
            if isinstance(s, ast.Pass) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue
            if isinstance(s, ast.Continue):
                return
            if isinstance(s, ast.Break):
                if any(u.kind != "any" for us in updates.values() for u in us):
                    self.fail(s, "break in a loop that also counts or collects", "write the search as any(...) or min(...)")
                return
            if isinstance(s, ast.Return):
                v = self.expr(s.value, scope) if s.value else (None, None)
                if v[0] not in (TRUE, FALSE):
                    self.fail(s, "return of a value from inside a loop", "return True or False, or compute the value with min or max")
                note("return", "any", v[0], s)
                return
            if isinstance(s, ast.If):
                extreme = self.extreme_if(s, scope)
                if extreme:
                    note(*extreme, s)
                    continue
                test = self.truth(self.expr(s.test, scope), s)
                yes, no = conjuncts(test), conjuncts(("not", test))
                self.unit.written |= {(binders[-1][0], c) for c in (*yes, *no)}
                self.steps(s.body, dict(scope), binders, (*conditions, *yes), updates, outside, mine, loop)
                self.steps(s.orelse, dict(scope), binders, (*conditions, *no), updates, outside, mine, loop)
                for name in {n for x in ast.walk(ast.Module([*s.body, *s.orelse], [])) for n in self.targets(x)} & mine:
                    scope.pop(name, None)  # set in one branch only: not known afterwards
                if self.leaves(s.body):
                    conditions = (*conditions, *no)
                elif s.orelse and self.leaves(s.orelse):
                    conditions = (*conditions, *yes)
                continue
            if isinstance(s, ast.For):
                for name, found in self.collect(s, scope).items():
                    if name in mine:
                        scope[name] = self.settle_update(name, found, scope, scope[name], False)
                    else:
                        updates.setdefault(name, []).extend(u._replace(binders=(*binders, *u.binders), conditions=(*conditions, *u.conditions)) for u in found)
                continue
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) and s.value.func.attr == "append":
                name = s.value.func.value.id if isinstance(s.value.func.value, ast.Name) else None
                if name not in outside or conditions or len(binders) != 1:
                    self.fail(s, "append here", "append exactly once in each step of one loop, or build the list as [... for ...]")
                note(name, "append", self.expr(s.value.args[0], scope), s)
                continue
            if isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                self.assignment(s, scope, outside, mine, note)
                continue
            self.fail(s, f"{type(s).__name__.lower()} inside a loop", "a loop may count, collect, and compare; anything else has to be a function")

    @staticmethod
    def leaves(body):
        return bool(body) and isinstance(body[-1], (ast.Continue, ast.Break, ast.Return))

    def assignment(self, s, scope, outside, mine, note):
        target = s.target if not isinstance(s, ast.Assign) else s.targets[0] if len(s.targets) == 1 else None
        if isinstance(target, ast.Tuple) and isinstance(s.value, ast.Tuple) and len(target.elts) == len(s.value.elts) and not any(isinstance(t, ast.Name) and t.id in outside for t in target.elts):
            for t, v in zip(target.elts, [self.argument(v, scope) for v in s.value.elts]):
                self.assign(t, v, scope)
                mine.add(t.id)
            return
        name, index = (target.id, None) if isinstance(target, ast.Name) else (None, None)
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            name = target.value.id
            index = self.expr(target.slice, scope)[0]
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Subscript) and isinstance(target.value.value, ast.Name):
            self.fail(s, "a table with two indices filled by a loop", "write it as a function of two arguments that calls itself")
        if name is None or s.value is None:
            self.fail(s, "this assignment")
        if name not in outside:  # a name that lives inside one step of the loop
            if index is not None:
                self.fail(s, f"{name} filled inside the loop that makes it", "give it a function of its own")
            if isinstance(s, ast.AugAssign):
                scope[name] = self.expr(ast.copy_location(ast.BinOp(ast.copy_location(ast.Name(name, ast.Load()), s), s.op, s.value), s), scope)
            elif self.is_list(s.value, scope):
                self.fail(s, f"the list {name} made inside a loop", "define it before the loop, or as a function")
            else:
                scope[name] = self.expr(s.value, scope)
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
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in ("min", "max") and len(v.args) == 2 and any(map(is_target, v.args)):
            return note(name, v.func.id, self.number(self.expr(v.args[1] if is_target(v.args[0]) else v.args[0], scope), s), s, index)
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
        if not isinstance(target, ast.Name) or scope.get(target.id, ("",))[0] != "busy":
            return None
        left, right = ast.dump(t.left), ast.dump(t.comparators[0])
        best = ast.dump(ast.Name(target.id, ast.Load()))
        up = isinstance(t.ops[0], (ast.Gt, ast.GtE))
        if not up and not isinstance(t.ops[0], (ast.Lt, ast.LtE)) or ast.dump(v) not in (left, right) or best not in (left, right) or left == right:
            return None
        if left == best:
            up = not up
        return target.id, "max" if up else "min", self.number(self.expr(v, scope), s)

    def settle_update(self, name, found, scope, before, outermost=True):
        """The value of a name after a loop."""
        first = found[0]
        kinds = {u.kind for u in found}
        if before[0] == "array":
            return self.settle_list(name, found, before, scope)
        if before[0] in ("row", "busy") or any(u.index is not None for u in found) or len(kinds) > 1 or "append" in kinds:
            self.fail(first.node, f"{name} is changed in more than one way")
        kind = first.kind
        if kind == "any":
            values = {u.value[0] for u in found}
            if len(values) > 1 or before[0] not in (TRUE, FALSE):
                self.fail(first.node, f"{name} is set to different values", "set a flag to False before the loop and to True inside it")
            value = values.pop()
            out = before[0]
            for u in found:
                out = ("if", ("reduce", "any", u.binders, u.conditions, TRUE, None), value, out)
            if value == TRUE and before[0] == FALSE and len(found) == 1:
                out = out[1]
            return self.keep(name, (out, "bool")) if outermost else (out, "bool")
        out = self.number(before, first.node)
        for u in found:
            e, t = u.value
            if kind == "sum":
                out = self.arithmetic("add", out, (("reduce", "sum", u.binders, u.conditions, e, None), t), u.node)
            else:
                start, _, t2 = self.pair(out, u.value, u.node)
                if t2 != t:
                    self.fail(u.node, f"{name} mixes whole numbers and floats", "start it with a number of the same type")
                best = ("reduce", kind, u.binders, u.conditions, e, start)
                out = (("f" if t == "float" else "") + kind + "2", start, best), t
        return self.keep(name, out) if outermost else out

    def settle_list(self, name, found, before, scope):
        old = self.unit.arrays[before[1]]
        u = found[0]
        if len(old.sizes) != 1:
            self.fail(u.node, f"{name} has two dimensions")
        if u.kind == "append":
            if len(found) > 1 or constant(poly(old.sizes[0])) != 0:
                self.fail(u.node, "append here", "start with an empty list and append once in each step")
            (v, lo, hi), = u.binders
            return self.new_list(name, v, lo, hi, u.value, u.node)
        k = self.fresh("at")
        me = ("var", k)
        reads = any(x[0] == "busy_get" for w in found for e in (*w.conditions, w.value[0]) for x in walk(e))
        start = (("get", old.name, me), old.type) if not (old.kind == "list" and not free(old.body)) else (old.body, old.type)
        if reads or u.kind == "set":
            return self.dynamic(name, found, old, start, k)
        out = start
        for w in found:
            e, t = w.value
            if t != old.type:
                self.fail(w.node, f"{name} mixes whole numbers and floats")
            hit = (*w.conditions, ("eq", self.wrapped(w.index, old.sizes[0]), me))
            if w.kind == "sum":
                out = self.arithmetic("add", out, (("reduce", "sum", w.binders, hit, e, None), t), w.node)
            else:
                out = (("f" if t == "float" else "") + w.kind + "2", out[0], ("reduce", w.kind, w.binders, hit, e, out[0])), t
        self.naturals.add(k)
        made = self.add_list(name, k, old.sizes[0], out, u.node)
        self.unit.arrays[made[1]].loops = max(len(w.binders) for w in found)
        return made

    def wrapped(self, index, size):
        return index if self.natural(index) else ("if", ("lt", index, ZERO), ("add", index, size), index)

    def dynamic(self, name, found, old, start, k):
        """table[i] = ... table[j] ... with j < i: a recursive function in disguise."""
        u = found[0]
        v, lo, hi = u.binders[0]
        hint = "fill the table in order, each entry from earlier ones: for i in range(n): for j in range(i): t[i] = max(t[i], t[j] + 1)"
        for w in found:
            if w.binders[0] != (v, lo, hi) or w.index != ("var", v) or v.endswith("_down"):
                self.fail(w.node, f"{name} is filled in an order that naiv does not follow", hint)
        table = self.fresh(name)
        mine = {v: ("var", k)}

        def turn(e, ranges):
            if e[0] == "reduce":
                _, kind, binders, conditions, value, default = e
                inner, loops = dict(ranges), []
                for x, a, b in binders:
                    loops.append((x, turn(a, inner), turn(b, inner)))
                    inner[x] = (a, b)
                return "reduce", kind, tuple(loops), tuple(turn(c, inner) for c in conditions), turn(value, inner), default and turn(default, ranges)
            if e[0] == "busy_get":
                gap = bound(tidy(("sub", e[2], ("var", v))), ranges, True)
                if gap is None or constant(poly(gap)) is None or constant(poly(gap)) >= 0:
                    self.fail(u.node, f"{name} is read where it may not be final yet", hint)
                return ("call", table, turn(e[2], ranges))
            return rebuild(e, lambda x: turn(x, ranges))
        out, t = start
        for w in found:
            ranges = {x: (a, b) for x, a, b in w.binders[1:]}
            value, s = w.value
            if s != t:
                self.fail(w.node, f"{name} mixes whole numbers and floats")
            tests = [turn(c, ranges) for c in w.conditions]
            value = turn(value, ranges)
            if w.kind == "set":
                if len(w.binders) > 1:
                    self.fail(w.node, f"{name} is overwritten in an inner loop", hint)
                for c in reversed(tests):
                    value = ("if", c, value, out)
                out = value
            elif len(w.binders) == 1:
                new = ("add", out, value) if w.kind == "sum" and t == "int" else (("f" if t == "float" else "") + ("add" if w.kind == "sum" else w.kind + "2"), out, value)
                for c in reversed(tests):
                    new = ("if", c, new, out)
                out = new
            else:
                own = [c for c in tests]
                r = ("reduce", w.kind, w.binders[1:], tuple(own), value, None if w.kind == "sum" else out)
                out = (("f" if t == "float" else "") + ("add" if w.kind == "sum" else w.kind + "2"), out, r)
        out = substitute(tidy(out), mine)
        from .front import Array
        made = Array(table, t, [], "function", (k,), ("if", ("and", ("le", lo, ("var", k)), ("lt", ("var", k), hi)), out, start[0]), shown=name, line=u.node.lineno)
        self.unit.arrays[table] = made
        self.unit.steps.append(made)
        i = self.fresh("i")
        return self.add_list(name, i, old.sizes[0], (("call", table, ("var", i)), t), u.node)

    def new_list(self, name, v, lo, hi, value, node):
        place = ("sub", ("sub", hi, ONE), ("var", v)) if v.endswith("_down") else ("add", ("var", v), lo)
        body = tidy(substitute(value[0], {v: place})) if place != ("add", ("var", v), ZERO) else value[0]
        return self.add_list(name, v, tidy(("max2", ZERO, ("sub", hi, lo))) if lo != ZERO else hi, (body, value[1]), node)

    def add_list(self, name, v, size, value, node):
        from .front import Array
        made = Array(self.fresh(name), value[1], [size], "list", (v,), value[0], (ZERO,), name, node.lineno)
        if (free(value[0]) | free(size)) - {v} - self.scalars():
            self.fail(node, f"{name} is built inside another loop", "give it a function of its own")
        self.unit.arrays[made.name] = made
        self.unit.steps.append(made)
        return "array", made.name
