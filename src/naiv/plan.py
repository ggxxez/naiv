"""The optimiser: replace a loop over all items by a question to a data structure.

A reduction such as `max(best(j) for j in range(i) if a[j] < a[i])` runs over an inner variable j, inside loops over outer ones.
Algebra moves everything about j to one side. What is left is a list of constraints that decides the algorithm:

    f(j) == g(i)              group the points by f and look g up
    low(i) <= f(j) < high(i)  sort the points by f and search twice
    two such ranges           a wavelet matrix, or a sweep over one of them with a tree over the other
    j < i while i goes up     let points arrive one by one, which also allows values that are still being computed

and the values decide what is kept for each range: running sums, running or sparse extremes, or lines when the value is a product of
something about i and something about j. A sum over a[j] * b[i - j] is a convolution, done by number-theoretic transform.

Every plan has the original loop behind it: if anything goes wrong on the fast path, such as an error in a value Python would never
have looked at, that loop decides.
"""
from __future__ import annotations

from collections import namedtuple
from functools import lru_cache
from functools import reduce as fold
from math import gcd

from .core import FALSE, ONE, TRUE, ZERO, bare, bound, children, combine, constant, expression, free, moves, poly, product, rebuild, scale, substitute, tables, tidy, trim, walk
from .front import Array

# before: lines that run just before the loop starts. up is None for points that arrive one by one, which is no loop to build on.
# head: lines at the start of each step. single: it takes one step only.
Loop = namedtuple("Loop", "var low high up before head single", defaults=(None, False))
Piece = namedtuple("Piece", "filters guards groups keys body low high")
Plan = namedtuple("Plan", "cost how data")
MANY = 48  # alternatives a reduction may be split into
PIECEWISE = ("abs", "min2", "max2", "if")


class NoPlan(Exception):
    """Why a reduction has to stay a loop."""


def reduction(kind, binders, conditions, body, default=None):
    return "reduce", kind, tuple(binders), tuple(conditions), body, default


# --- conditions as disjoint alternatives of simple tests ------------------------------------------------------------------


def alternatives(e, want=True):
    """The ways a condition can hold, each a list of tests, no two of which hold together.

    A test is ("lt", p): p < 0, ("eq", p): p == 0, ("ne", p): p != 0 for whole-number polynomials p, or ("is", expression, truth).
    """
    k = e[0]
    if k == "at":
        return alternatives(e[2], want)
    if k == "bool":
        return [[]] if e[1] == want else []
    if k == "not":
        return alternatives(e[1], not want)
    if k in ("and", "or"):
        if (k == "and") == want:
            return _few([x + y for x in alternatives(e[1], want) for y in alternatives(e[2], want)])
        return _few(alternatives(e[1], want) + [x + y for x in alternatives(e[1], not want) for y in alternatives(e[2], want)])
    if k == "if":  # a truth value chosen by a condition
        return _few([x + y for truth, chosen in ((True, e[2]), (False, e[3])) for x in alternatives(e[1], truth) for y in alternatives(chosen, want)])
    if k in ("lt", "le", "eq", "ne"):
        p = combine(poly(e[1]), poly(e[2]), -1)
        return _order(k, p, want)
    if k in ("flt", "fle", "feq", "fne"):
        # A float is compared through a whole number that orders the same way.
        p = combine(poly(("fkey", e[1])), poly(("fkey", e[2])), -1)
        return _order(k[1:], p, want)
    return [[("is", e, want)]]


def _few(ways):
    if len(ways) > MANY:
        raise NoPlan("its conditions have too many cases")
    return ways


def positive(op, p):
    """The test p < 0 or p == 0 with a sum of positive terms on each side, which stays smaller than their difference."""
    return op, expression({m: c for m, c in p.items() if c > 0}), expression({m: -c for m, c in p.items() if c < 0})


def _order(k, p, want):
    less, more = ("lt", p), ("lt", scale(p, -1))
    if k == "lt":
        return [[less]] if want else [[("lt", combine(scale(p, -1), {(): 1}, -1))]]
    if k == "le":
        return [[("lt", combine(p, {(): 1}, -1))]] if want else [[more]]
    return [[("eq" if (k == "eq") == want else "ne", p)]]


def parts(test):
    """The expressions inside a test."""
    return [test[1]] if test[0] == "is" else [a for m in test[1] for a in m] if len(test) > 1 else []


def replace(test, atom, new):
    """A test or polynomial with one atom replaced by a polynomial."""
    if test[0] in ("is", "minus"):
        return test
    return test[0], _swap(test[1], atom, new)


def _swap(p, atom, new):
    out = {}
    for m, c in p.items():
        term = {(): c}
        for a in m:
            term = product(term, new if a == atom else {(a,): 1})
        out = combine(out, term)
    return out


def joined(exprs, op):
    return fold(lambda a, b: a if a == b else (op, a, b), exprs)


@lru_cache(maxsize=200_000)
def steps(e):
    """How many steps it takes at most to compute an expression, as far as that is known."""
    if e[0] == "call":
        return float("inf")
    if e[0] != "reduce":
        return sum(map(steps, children(e)))
    _, _, binders, conditions, body, default = e
    sizes = [constant(poly(tidy(("sub", hi, lo)))) for _, lo, hi in binders]
    own = float("inf") if None in sizes else fold(lambda a, b: a * max(b, 0), sizes, 1)
    return (own * (1 + sum(map(steps, (*conditions, body)))) if own else 0) + (steps(default) if default else 0)


@lru_cache(maxsize=20_000)
def repeated(found):
    """The reductions that take more than a few steps and are asked for more than once in these expressions."""
    seen, out = set(), set()
    for x in (x for e in found for x in walk(e) if x[0] == "reduce" and steps(x) > 16):
        (out if x[1:5] in seen else seen).add(x[1:5])
    return frozenset(out)


class Planner:
    def __init__(self, gen, counts=True):
        self.g, self.counts = gen, counts  # counts: whether the loops that are written with it tell how the running time grows
        self.made = {}  # structures that can be used again
        self.why = {}
        self.solved = set()  # reductions that did get a plan in some place
        self.kept = {}  # index -> what it stores for each point
        self.sums = {}  # running sums -> how many there are, as a C function
        self.parts = []  # what the reduction being replaced asks: (structure or None, how many points it looks at)
        self.gate = None  # the C variable that says whether these have been made
        self.questions = 0  # how many questions to structures have been written
        self.heavy = set()  # structures of which one point may take any number of steps

    # --- entry --------------------------------------------------------------------------------------------------------

    def outside(self, e):
        """The innermost loop that a reduction depends on, if computing it once for each step of that one saves anything. Else None."""
        loops = self.g.loops
        inside = free(reduction(*e[1:5]))
        level = max((k for k, l in enumerate(loops) if l.var in inside), default=-1)
        if steps(e) <= 16 or level >= 0 and loops[level].head is None:
            return None
        return level if (loops[level + 1].up is not None if level < len(loops) - 1 else e[1:5] in self.g.repeated) else None

    def into(self, e, context, total) -> bool:
        """Compute a reduction into the accumulator `total` with something better than its own loop, if there is anything."""
        _, kind, binders, conditions, body, _ = e
        level = self.outside(e)
        if level is not None:
            return self.hoist(e, context, total, level)
        better = trim(reduction(kind, binders, conditions, body), {v: (lo, hi) for v, lo, hi in context})
        better = self.solve(self.running_sums(better, context), context)
        plan = self.best(better, context)
        same = len(better[2]) == len(binders)
        if same and (plan.how == "loop" and len(binders) == 1 or plan.cost >= self.price(e) and plan.how != "split"):
            return False
        self.compare(e, better, plan, context, total)
        return True

    def compare(self, e, better, plan, context, total):
        """Write the loops as they are written, the better way, and what decides between them.

        A structure costs about as much as one look at each of its points. So the loops run until they have taken as many steps: if Python gets
        to little of them, or to nothing, no more is done here. The structure may then take a few times as many steps as they did. If it needs
        more, the loops go on until they have taken twice as many as before. Where the better way itself has loops that Python might not get
        to, it takes turns with the loops as they are written, each time for twice as long.
        """
        g, binders = self.g, e[2]
        gate, plain, again, back, done = (g.fresh(x) for x in ("gate", "plain", "again", "back", "done"))
        g.put("{", f"i64 {gate}_mark = n_blocks, {gate}_end, {gate}_from, {gate}_was, {gate}_skip = 0; int {gate}_turn = 0, {gate}_tight = 0;")
        opening = []
        g.put(f"{again}:;", opening)
        g.repeated |= repeated((*better[3], better[4]))
        saved, self.parts, self.gate = (self.parts, self.gate), [(x, self.sums[x]) for x in sorted(tables(better) & self.sums.keys())], gate
        strict, shuffled, meter = g.strict, g.shuffled, g.meter
        g.strict, g.shuffled, g.meter = True, True, None
        risky = self.risky(plan, better, binders[0][0])
        with g.branch():
            copy = g.accumulator(e)
            with g.Into(g, g.lines, back):
                self.run(plan, better, context, copy)
        parts, (self.parts, self.gate), g.strict, g.shuffled = list(dict.fromkeys(self.parts)), saved, strict, shuffled
        names = [p for p, _ in parts if p]
        heavy = bool(self.heavy & set(names))
        g.globals.append(f"static int {gate}, {gate}_late; static i64 {gate}_seen, {gate}_asked, {gate}_many, {gate}_size;")
        g.resets.append(f"{gate} = {int(not parts)}; {gate}_seen = {gate}_asked = {gate}_late = 0; {gate}_many = -1; {gate}_size = 256;")
        ended = [f"until = {gate}_was;"] if risky else []
        g.merge(total, copy)
        g.put(*ended, *([f"{gate}_size = (ticks - {gate}_from) * 2 + 64;"] if risky else []), f"goto {done};",
              f"{back}: release({gate}_mark);", *ended)
        if risky:
            g.put(f"if (error == E_STOP && !{gate}_tight) {{ error = OK; if ({gate}_size < I64_MAX >> 4) {gate}_size *= 4; {gate}_turn = 0; goto {again}; }}")
        g.put(f"if (error == E_STOP) goto {g.label};", f"error = OK; fallbacks++; {gate}_end = until; {gate}_tight = 1; goto {plain};")
        if parts:
            sizes = " + ".join(f"({p}_done ? 0 : {size})" if p else size for p, size in parts)
            # How many points there are may itself take long to tell. Then that is left for later, too.
            opening += [f"if (unlikely(!{gate})) {{", f"if ({gate}_many < 0 || {gate}_late && {gate}_seen >= patience({gate}_many)) {{",
                        f"{gate}_was = until; until = ahead(allowance(2 * {gate}_seen + 1000)); late = 0; {gate}_many = {sizes}; until = {gate}_was;",
                        f"if (({gate}_late = late)) {gate}_many = 2 * {gate}_seen + 1000;", "}",
                        f"if ({gate}_seen < patience({gate}_many)) {{ {gate}_asked++; {gate}_end = ahead({gate}_many - {gate}_seen); goto {plain}; }}"]
            if names:
                opening += [f"{gate}_was = until; until = ahead(allowance(2 * {gate}_seen + 1000));"] if heavy else []
                opening += [f"if (!{p}_done) {p}_make();" for p in names]
                opening += [f"until = {gate}_was;"] if heavy else []
                opening += [f"if ({' || '.join(f'{p}_done != 2' for p in names)}) {{ {gate}_many = {gate}_seen * 2 + 1000; {gate}_tight = 1; {gate}_end = ahead({gate}_seen + 1000); goto {plain}; }}"]
            opening += [f"{gate} = 1;", "}"]
        if risky:
            opening += [f"if (!{gate}_turn++) {{ {gate}_end = ahead(allowance({gate}_size) / 2); goto {plain}; }}",
                        f"{gate}_was = until; {gate}_from = ticks; until = ahead(allowance({gate}_size)); {gate}_tight = until == {gate}_was;"]
        elif parts:  # loops that mostly end after a few steps are faster than any structure
            opening += [f"if ({gate}_seen < {gate}_asked * 16 && !{gate}_turn++) {{ {gate}_asked++; {gate}_end = ahead(32); goto {plain}; }}"]
        g.put(f"{plain}: {{", f"{gate}_from = ticks;")
        trial, accept = g.twin(total)
        planner, g.planner, g.meter = g.planner, Hoister(g, counts=False), gate
        with g.branch():
            g.loop(e, context, trial)
        g.planner, g.meter = planner, meter
        # Where the loops have to stop before their end, either what is made ahead of time has to stop as a whole, or it is time for the better way.
        g.put(accept, f"{gate}_seen += ticks - {gate}_from;", "}", f"goto {done};",
              f"{gate}_over: {gate}_seen += ticks - {gate}_from + {gate}_skip; {gate}_skip = 0; release({gate}_mark);",
              f"if (ticks > until || {gate}_end == until && ({gate}_tight++ || !{gate} && {gate}_seen < patience({gate}_many))) {g.fail('E_STOP')}", f"goto {again};", f"{done}:;", "}")

    def risky(self, plan, e, first):
        """Can a plan take steps, apart from those of its structures, that Python might never get to? first: the outermost loop as written."""
        _, _, binders, conditions, body, _ = e
        if plan.how == "nest":
            (v, _, _), own, _, _ = plan.data
            return v != first or self.g.costly(*own)
        if plan.how in ("split", "loop"):
            return self.g.costly(*conditions, body) or bool(binders) and binders[0][0] != first
        said = []
        for _, method, piece, window, how in plan.data[1]:
            said += piece.guards
            if method == "convolution":
                said += [piece.body[2], piece.body[6]]
            elif method == "point":
                said.append(piece.body)
            else:
                said += [*(o for _, o in piece.groups), *(x for k in piece.keys.values() for x in k), *piece.body[2], *window]
                if method in ("arrive", "rest") or method == "lines" and how:  # its points are looked at on the way
                    said += self.said(piece)
        return self.g.costly(*said)

    @staticmethod
    def said(piece):
        """What is computed for each point."""
        return [*piece.filters, *(f for f, _ in piece.groups), *piece.keys, *piece.body[1]]

    def part(self, name, declared, lines, code, size="0", after=(), heavy=False):
        """A structure: static variables, and the lines that make it when it is first asked for. `code`: what they leave if they fail.
        `size`: how many points it looks at, in C. `after`: other structures that it needs."""
        g = self.g
        g.globals += [f"static {d};" for d in declared]
        g.lazily(name, lines, code, after)
        self.parts.append((name, size))
        if heavy or self.heavy & set(after):
            self.heavy.add(name)

    def points(self, low, high):
        """A C function that says how long a range is, without a loop."""
        g = self.g
        name, lines = g.fresh("points"), []
        with g.apart(lines, planner=None):
            a, b = g.ex(low), g.ex(high)
            g.put(f"i64 many = span({a}, {b}); return many < I64_MAX >> 6 ? many : I64_MAX >> 6;", "failed: late |= error == E_STOP; error = OK; return I64_MAX >> 6;")
        g.functions.append((f"static i64 {name}(void) {{", lines))
        return f"{name}()"

    # --- rewriting before choosing ------------------------------------------------------------------------------------

    def solve(self, e, context):
        """i + j == k fixes j: put k - i in its place and drop its loop."""
        _, kind, binders, conditions, body, _ = e
        for c in conditions:
            if bare(c)[0] != "eq":
                continue
            p = combine(poly(bare(c)[1]), poly(bare(c)[2]), -1)
            for v, lo, hi in binders:
                me = (("var", v),)
                rest = {m: x for m, x in p.items() if m != me}
                if p.get(me) not in (1, -1) or v in free(expression(rest)):
                    continue
                value = expression(scale(rest, -p[me]))
                turn = {v: value}
                later = [b for b in binders if b[0] != v]
                # The value may use variables of loops further in, so those must not get their range from v.
                if any(v in free(a) | free(b) for _, a, b in later) and free(value) & {b[0] for b in later}:
                    continue
                tests = [("le", lo, value), ("lt", value, hi), *(substitute(x, turn) for x in conditions if x is not c)]
                # A value that comes from the data may be anything, and loops further in must not run that far before the tests are made.
                known = {b[0] for b in (*binders, *context)}
                usual = all(a[0] == "var" and (a[1] in known or a[1].endswith("_n0")) for m in rest for a in m)
                within = turn if usual else {v: ("max2", lo, ("min2", value, ("sub", hi, ONE)))}
                loops = [(w, tidy(substitute(a, within)), tidy(substitute(b, within))) for w, a, b in later]
                self.note(e, f"{plain_name(v)} follows from {show(c)}, so its loop is gone", 0)
                return self.solve(reduction(kind, loops, tuple(map(tidy, tests)), tidy(substitute(body, turn))), context)
        return e

    def running_sums(self, e, context):
        """sum(a[i:j]) is s[j] - s[i] for running sums s, which takes the two ends apart."""
        _, kind, binders, conditions, body, _ = e
        ranges = {v: (lo, hi) for v, lo, hi in (*context, *binders)}

        def turn(x, ranges=ranges):
            if x[0] == "reduce" and x[1] == "sum" and len(x[2]) == 1 and self.g.type(x[4]) == "int":
                (v, lo, hi), = x[2]
                inside = free(x[4]).union(*map(free, x[3])) - {v}
                known = not inside & ranges.keys() and not any(n in self.g.building for y in (x[4], *x[3]) for n in tables(y))
                moving = (free(lo) | free(hi)) & {b[0] for b in binders}
                if known and moving:
                    low, high = bound(lo, ranges, False), bound(hi, ranges, True)
                    gap = bound(("sub", lo, hi), ranges, True)
                    if None not in (low, high, gap):
                        s = self.running_sum(v, tidy(low), tidy(high), x[3], x[4])
                        difference = ("sub", ("get", s, tidy(("sub", hi, low))), ("get", s, tidy(("sub", lo, low))))
                        c = constant(poly(gap))
                        return tidy(difference) if c is not None and c <= 0 else ("if", ("lt", lo, hi), tidy(difference), ZERO)
            if x[0] == "reduce":  # inside it, its own variables have ranges too
                ranges = {**ranges, **{v: (lo, hi) for v, lo, hi in x[2]}}
            return rebuild(x, lambda y: turn(y, ranges))
        if len(binders) + len(context) < 2:
            return e
        return reduction(kind, binders, tuple(map(turn, conditions)), turn(body))

    def running_sum(self, v, low, high, conditions, body):
        g, conditions = self.g, tuple(map(bare, conditions))
        made = tidy_names(("sums", low, high, conditions, body), v)
        if made not in self.made:
            s = self.made[made] = g.fresh("sums_")
            g.arrays[s] = Array(s, "int", [("var", f"{s}_n0")], "list", shown="running sum")
            g.types[f"{s}_n0"] = "int"
            g.failing.add(s)
            piece = Piece(conditions, (), (), {}, None, low, high)
            size, asked, lines = self.points(low, high), self.parts, []
            with g.apart(lines, f"{s}_no"):
                g.put(f"{s} = NULL; {s}_n0 = 0; {s}_bad = NULL; {s}_fail = E_ABSENT;")
                self.scan(v, piece, lambda: g.put(f"{s} = zeroed((many + 1) * 8); {s}_n0 = many + 1;"),
                          lambda inner: g.put(f"{s}[{v} - {self.first(low)} + 1] = {g.ex(body, inner)};"), body)
                g.put(f"for (i64 i = 0; i + 1 < {s}_n0; i++) if (__builtin_add_overflow({s}[i], {s}[i + 1], &{s}[i + 1])) goto {s}_no;", f"{s}_fail = OK;",
                      f"if (0) {{ {s}_no: {s}_fail = passes(error) ? error : E_LARGE; error = OK; }}")
            self.part(s, [f"i64 *{s}, {s}_n0", f"uint8_t *{s}_bad", f"int {s}_fail"], lines, f"{s}_fail", size, heavy=g.costly(low, high, *conditions, body))
            self.sums[s], self.parts = size, asked
        return self.made[made]

    def first(self, low):
        """The start of a scan, computed again where it is needed."""
        return self.g.ex(low)

    def hoist(self, e, context, total, level):
        """A reduction that does not change in the innermost loops, or that a step needs several times, is computed once."""
        g = self.g
        loops = g.loops
        place = loops[level].head if level >= 0 else loops[0].before if loops else g.root
        start = e[5] if e[1] == "sum" and e[5] and not free(e[5]) & {l.var for l in loops[level + 1:]} else None  # `total` goes on from this value
        key = ("hoist", id(place), e[:5], start)
        if key not in self.made:
            kept, lines = g.fresh("kept"), []
            with g.Into(g, lines):
                self.made[key] = g.accumulator(e, kept), kept
                g.put(f"int {kept}_known = 0, {kept}_bad = 0;")
            place.append(lines)
            if level < len(loops) - 1:
                self.note(e, "computed once, for all steps of the loop it does not depend on", 0)
        value, kept = self.made[key]
        if kept not in g.have:
            bad = g.fresh("bad")
            g.put(f"if (unlikely(!{kept}_known)) {{", *(f"{kept}{p} = 0;" for p in g.fields(value)), "{")
            again, g.repeated = g.repeated, g.repeated - {e[1:5]}
            g.loops, inner = loops[:level + 1], context[:level + 1]
            with g.branch(), g.Into(g, g.lines, bad):
                if start:
                    g.put(f"{kept} = {g.ex(start, inner)};")
                if not self.into(e, inner, value):
                    g.loop(e, inner, value)
            g.loops, g.repeated = loops, again
            g.put("}", f"if (0) {{ {bad}: if (passes(error)) goto {g.label}; {kept}_bad = error; error = OK; }}", f"{kept}_known = 1;", "}")
            if g.steady:
                g.have.add(kept)
        g.put(f"if (unlikely({kept}_bad)) {g.fail(kept + '_bad')}")
        if start:
            g.put(*(f"{total.name}{p} = {kept}{p};" for p in g.fields(value)))
        else:
            g.merge(total, value)
        return True

    def reasons(self):
        """Why loops that stayed loops did."""
        return [f"{show(e)}: {why}" for e, why in self.why.items() if e not in self.solved]

    def note(self, e, text, cost):
        self.g.notes.append({"what": e, "how": text, "cost": cost})

    def price(self, e):
        """The power of n that the loops of a reduction cost as written."""
        return sum(moves(lo, hi) for _, lo, hi in e[2])

    # --- choosing -----------------------------------------------------------------------------------------------------

    def best(self, e, context, depth=0):
        """The cheapest plan for a reduction without a default."""
        _, kind, binders, conditions, body, _ = e
        if not binders:
            return Plan(0.0, "loop", None)
        if len(binders) == 1:
            try:
                plan = self.ask(e, context)
                self.solved.add(e)
                return plan
            except NoPlan as reason:
                self.why[e] = str(reason)
                return Plan(self.price(e), "loop", None)
        if len(binders) > 5:
            return Plan(self.price(e), "loop", None)
        separate = self.separate(e)
        if separate:
            plans = [self.best(x, context, depth + 1) for x in separate]
            return Plan(max(p.cost for p in plans), "split", list(zip(separate, plans)))
        options = []
        for k in range(len(binders)):
            turned = self.outermost(e, k)
            if turned:
                (v, lo, hi), own, inner = turned
                plan = self.best(inner, (*context, (v, lo, hi)), depth + 1)
                options.append(Plan(plan.cost + moves(lo, hi), "nest", ((v, lo, hi), own, inner, plan)))
        return min(options, key=lambda p: p.cost)

    def outermost(self, e, k):
        """The same reduction with its k-th variable in the outermost loop: (loop, conditions on it alone, the rest)."""
        _, kind, binders, conditions, body, _ = e
        v, lo, hi = binders[k]
        rest = binders[:k] + binders[k + 1:]
        names = {b[0] for b in rest}
        ranges = {w: (a, b) for w, a, b in binders[:k]}
        low, high = (lo, hi) if not (free(lo) | free(hi)) & names else (bound(lo, ranges, False), bound(hi, ranges, True))
        if low is None or high is None or (free(low) | free(high)) & (names | {v}):
            return None
        extra = [] if (low, high) == (lo, hi) else [("le", lo, ("var", v)), ("lt", ("var", v), hi)]
        every = [*extra, *conditions]
        own = [c for c in every if not free(c) & names]
        return (v, tidy(low), tidy(high)), own, reduction(kind, rest, [c for c in every if free(c) & names], body)

    def separate(self, e):
        """Split a reduction into independent ones, when no condition and no value ties their variables together."""
        _, kind, binders, conditions, body, _ = e
        names = [b[0] for b in binders]
        ties = [free(c) for c in conditions] + [frozenset({v}) | free(lo) | free(hi) for v, lo, hi in binders]
        if kind == "sum" and self.g.type(body) == "int":
            p = poly(body)
            if len(p) != 1:
                return None
            (m, c), = p.items()
            factors = [{(a,): 1} for a in m]
        elif kind in ("min", "max") and self.g.type(body) == "int":
            factors, c = [{m: k} for m, k in poly(body).items()], 1
        elif kind == "any":
            factors, c, conditions = [], 1, [*conditions, body]
            ties = [free(x) for x in conditions] + ties[len(e[3]):]
        else:
            return None
        ties += [free(expression(f)) for f in factors]
        group = {n: n for n in names}

        def root(n):
            while group[n] != n:
                n = group[n]
            return n
        for t in ties:
            t = [n for n in names if n in t]
            for n in t[1:]:
                group[root(n)] = root(t[0])
        roots = list(dict.fromkeys(root(n) for n in names))
        if len(roots) < 2:
            return None
        out = []
        for i, r in enumerate(roots):
            mine = {n for n in names if root(n) == r}
            conds = [x for x in conditions if free(x) & mine or i == 0 and not free(x) & set(names)]
            own = [f for f in factors if free(expression(f)) & mine or i == 0 and not free(expression(f)) & set(names)]
            if kind == "sum":
                value = expression(fold(product, own, {(): c if i == 0 else 1}))
            elif kind == "any":
                value = TRUE
            else:
                value = expression(fold(combine, own, {}))
            out.append(reduction(kind, [b for b in binders if b[0] in mine], conds, value))
        return out

    # --- one variable: which question to ask --------------------------------------------------------------------------

    def ask(self, e, context):
        _, kind, ((v, lo, hi),), conditions, body, _ = e
        others = frozenset(c[0] for c in context)
        if not free(e) & others:
            raise NoPlan("it is asked only once")
        if constant(poly(tidy(("sub", hi, lo)))) is not None and constant(poly(tidy(("sub", hi, lo)))) <= 16:
            raise NoPlan("it runs over a few items only")
        if kind == "any":
            conditions, body = (*conditions, body), ONE
        float_values = self.g.type(body) == "float"
        ways = [[("lt", combine(poly(lo), poly(("add", ("var", v), ONE)), -1)), ("lt", combine(poly(("var", v)), poly(hi), -1))]]
        for c in conditions:
            ways = [w + a for w in ways for a in alternatives(c)]
            if len(ways) > MANY:
                raise NoPlan("its conditions have too many cases")
        value = None if float_values else poly(body)
        cases = [c for w in ways for c in self.settle(w, value, v, others)]
        cases = [(x, value) for tests, value in cases for x in self.unequal(tests, kind if not float_values else "", v, others)]
        if len(cases) > MANY:
            raise NoPlan("its value has too many cases")
        asked = []
        for tests, value in cases:
            minus = tests.count(("minus",)) % 2
            tests = [t for t in tests if t not in (("eq", {}), ("minus",))]
            if minus:
                value = scale(value, -1)
            if any(t[0] != "is" and constant(t[1]) is not None and not (constant(t[1]) < 0 if t[0] == "lt" else constant(t[1]) == 0) for t in tests):
                continue
            asked.append(self.point(v, tests, value, body if float_values else None) or self.question(kind, v, tests, value, body if float_values else None, others, context))
        return Plan(max((q[0] for q in asked), default=0.0), "ask", (v, asked))

    def unequal(self, tests, kind, v, others):
        """x != y: for a sum everything less the equal ones, otherwise the smaller and the larger ones."""
        if sum(t[0] == "ne" for t in tests) > 6:
            raise NoPlan("it has too many exceptions")
        for k, t in enumerate(tests):
            if t[0] != "ne":
                continue
            rest = tests[:k] + tests[k + 1:]
            if kind in ("sum", "any") and self.mixed(expression(t[1]), v, others):
                parts_ = rest, [*rest, ("eq", t[1]), ("minus",)]
            else:
                parts_ = [*rest, ("lt", t[1])], [*rest, ("lt", scale(t[1], -1))]
            return [x for p in parts_ for x in self.unequal(p, kind, v, others)]
        return [tests]

    def settle(self, tests, value, v, others):
        """Split where abs, min, max or if mix the inner variable with outer ones, so that each case is plain arithmetic."""
        atoms = [a for t in tests for a in parts(t)] + ([a for m in value for a in m] if value is not None else [])
        for a in atoms:
            if a[0] in PIECEWISE and v in free(a) and free(a) & others and a[0] in PIECEWISE:
                if a[0] == "abs":
                    test, yes, no = ("le", ZERO, a[1]), poly(a[1]), scale(poly(a[1]), -1)
                elif a[0] == "if":
                    test, yes, no = a[1], poly(a[2]), poly(a[3])
                else:
                    test = ("le", a[1], a[2]) if a[0] == "min2" else ("le", a[2], a[1])
                    yes, no = poly(a[1]), poly(a[2])
                out = []
                for truth, new in ((True, yes), (False, no)):
                    for more in alternatives(test, truth):
                        out += self.settle([replace(t, a, new) for t in tests] + more, _swap(value, a, new) if value is not None else None, v, others)
                        if len(out) > MANY:
                            raise NoPlan("its value has too many cases")
                return out
        return [(tests, value)]

    def mixed(self, e, v, others):
        return v in free(e) and bool(free(e) & others)

    def reindex(self, tests, value, v, others):
        """a[i - k] for k in range(...) is a[j] for j around i: count along the list itself."""
        atoms = [a for t in tests for a in parts(t)] + ([a for m in value for a in m] if value is not None else [])
        tangled = [a for a in atoms if a[0] in ("get", "call") and self.mixed(a, v, others)]
        for a in tangled:
            for x in a[2:]:
                p = poly(x)
                c = p.get((("var", v),))
                rest = {m: k for m, k in p.items() if m != (("var", v),)}
                if c not in (1, -1) or v in free(expression(rest)):
                    continue
                new = scale(combine({(("var", v),): 1}, rest, -1), c)  # v = c * (new v - rest)
                back = {v: expression(new)}
                moved = [("is", tidy(substitute(t[1], back)), t[2]) if t[0] == "is" else (t[0], poly(tidy(substitute(expression(t[1]), back)))) for t in tests]
                shifted = poly(tidy(substitute(expression(value), back))) if value is not None else None
                atoms = [b for t in moved for b in parts(t)] + ([b for m in shifted for b in m] if shifted is not None else [])
                if not any(b[0] in ("get", "call") and self.mixed(b, v, others) for b in atoms):
                    return moved, shifted
        return tests, value

    def point(self, v, tests, value, float_body):
        """j == g(i): there is one item to look at."""
        me = (("var", v),)
        for t in tests:
            if t[0] == "eq" and t[1].get(me) in (1, -1):
                rest = {m: c for m, c in t[1].items() if m != me}
                if v not in free(expression(rest)):
                    turn = {v: expression(scale(rest, -t[1][me]))}
                    conditions = [tidy(substitute(self.written(x), turn)) for x in tests if x is not t]
                    return 0.0, "point", Piece((), tuple(conditions), (), {}, tidy(substitute(expression(value) if float_body is None else float_body, turn)), ZERO, ZERO), (None, None), None
        return None

    @staticmethod
    def written(t):
        if t[0] == "is":
            return t[1] if t[2] else ("not", t[1])
        return positive(*t)

    def ask_point(self, kind, v, q, context, total):
        g = self.g
        close = self.guarded(q[2].guards, context)
        g.add(total, g.ex(q[2].body, context))
        g.put(close)

    def question(self, kind, v, tests, value, float_body, others, context):
        """(cost, method, piece, ...) for one case of a reduction."""
        if value is not None:
            conv = self.convolution(kind, v, tests, value, others, context)
            if conv:
                return conv
            tests, value = self.reindex(tests, value, v, others)
        filters, guards, groups, keys = [], [], [], {}
        me = ("var", v)
        for t in tests:
            if t[0] not in ("is", "lt", "eq"):
                raise AssertionError(t)
            if t[0] == "is":
                if self.mixed(t[1], v, others):
                    raise NoPlan(f"the test {show(t[1])} ties the two sides together")
                (filters if v in free(t[1]) else guards).append(t[1] if t[2] else ("not", t[1]))
                continue
            t = self.unwrap(t, v, others, guards)
            inner, outer = {}, {}
            for m, c in t[1].items():
                f = frozenset().union(*map(free, m)) if m else frozenset()
                if v in f and f & others:
                    raise NoPlan(f"{show(expression({m: c}))} ties the two sides of a condition together")
                (inner if v in f else outer)[m] = c
            plain = positive("lt" if t[0] == "lt" else "eq", t[1])
            if not inner:
                guards.append(plain)
                continue
            if not free(expression(outer)) & others and expression(inner) != me and expression(scale(inner, -1)) != me:
                filters.append(plain)
                continue
            first = min(inner, key=repr)
            sign = 1 if inner[first] > 0 else -1
            key, other = scale(inner, sign), scale(outer, -sign)  # key < other, or key > other when sign is -1
            size = fold(gcd, key.values())
            if t[0] == "eq":
                if expression(key) == me:
                    low, high = keys.setdefault(me, ([], []))
                    low.append(expression(other))
                    high.append(expression(combine(other, {(): 1})))
                else:
                    groups.append((expression(key), expression(other)))
                continue
            low, high = keys.setdefault(expression({m: c // size for m, c in key.items()}), ([], []))
            if sign > 0:  # size * key < other
                high.append(expression(other) if size == 1 else ("add", ("floordiv", ("sub", expression(other), ONE), ("int", size)), ONE))
            else:
                low.append(expression(combine(other, {(): 1})) if size == 1 else ("add", ("floordiv", expression(other), ("int", size)), ONE))
        ranges = {w: (a, b) for w, a, b in context}
        lows, highs = keys.pop(me, ([], []))
        ends = [bound(x, ranges, False) for x in lows], [bound(x, ranges, True) for x in highs]
        ends = [[x for x in side if x is not None] for side in ends]
        if not all(ends):
            raise NoPlan("how far it runs cannot be told in advance")
        place = [x for x in lows if free(x) & others], [x for x in highs if free(x) & others]
        piece = Piece(tuple(filters), tuple(guards), tuple(groups), keys, None, tidy(joined(ends[0], "max2")), tidy(joined(ends[1], "min2")))
        keys = {k: (tidy(joined(a, "max2")) if a else None, tidy(joined(b, "min2")) if b else None) for k, (a, b) in keys.items()}
        window = (tidy(joined(place[0], "max2")) if place[0] else None, tidy(joined(place[1], "min2")) if place[1] else None)
        values = self.values(kind, value, float_body, v, others)
        growing = [n for n in tables(reduction("sum", [], [*filters, *(f for f, _ in groups), *keys], TRUE)) if n in self.g.building]
        fresh = [n for x in values[1] for n in tables(x) if n in self.g.building]
        if growing:
            raise NoPlan("its conditions depend on results that are still being computed")
        return self.method(kind, v, piece._replace(keys=keys, body=values), window, bool(fresh), others, context)

    def unwrap(self, t, v, others, guards):
        """(f(j) + g(i)) % m == r asks for f(j) % m == (r - g(i)) % m."""
        if t[0] != "eq":
            return t
        for m, c in t[1].items():
            if len(m) == 1 and m[0][0] == "mod" and abs(c) == 1 and self.mixed(m[0], v, others) and not free(m[0][2]) & (others | {v}):
                size = m[0][2]
                rest = expression(scale({k: x for k, x in t[1].items() if k != m}, -c))
                if self.mixed(rest, v, others):
                    return t
                inner = {k: x for k, x in poly(m[0][1]).items() if v in free(expression({k: x}))}
                outer = combine(poly(m[0][1]), inner, -1)
                if free(expression(inner)) & others or v in free(rest):
                    return t
                guards.append(("eq", ("mod", rest, size), rest))  # a remainder that can occur at all
                return "eq", combine(poly(("mod", expression(inner), size)), poly(("mod", expression(combine(poly(rest), outer, -1)), size)), -1)
        return t

    def values(self, kind, value, float_body, v, others):
        """Take the value apart: (form, what each point keeps, what the asker adds or multiplies)."""
        if value is None:
            if free(float_body) & others:
                raise NoPlan(f"the value {show(float_body)} is a float that depends on the outer loop")
            return "plain", (float_body,), (None,)
        if kind in ("sum", "any"):
            terms = {}
            for m, c in value.items():
                mine = tuple(a for a in m if v in free(a))
                if any(free(a) & others for a in mine):
                    raise NoPlan(f"the value {show(expression({m: c}))} ties the two sides together")
                rest = tuple(a for a in m if v not in free(a))
                terms[rest] = combine(terms.get(rest, {}), {mine: c})
            return "plain", tuple(expression(p) for p in terms.values()), tuple(expression({m: 1}) for m in terms)
        inner, outer, both = {}, {}, {}
        for m, c in value.items():
            f = frozenset().union(*map(free, m)) if m else frozenset()
            (both if v in f and f & others else inner if v in f else outer)[m] = c
        if not both:
            return "plain", (expression(inner),), (expression(outer),)
        by_outer, by_inner = {}, {}
        for m, c in both.items():
            mine, rest = tuple(a for a in m if v in free(a)), tuple(a for a in m if v not in free(a))
            if any(free(a) & others for a in mine):
                raise NoPlan(f"the value {show(expression({m: c}))} ties the two sides together")
            by_outer[rest] = combine(by_outer.get(rest, {}), {mine: c})
            by_inner[mine] = combine(by_inner.get(mine, {}), {rest: c})
        if len(by_outer) == 1:
            (x, slope), = by_outer.items()
            return "lines", (expression(slope), expression(inner)), (expression({x: 1}), expression(outer))
        if len(by_inner) == 1:
            (q, x), = by_inner.items()
            return "lines", (expression({q: 1}), expression(inner)), (expression(x), expression(outer))
        raise NoPlan("its value multiplies the two sides in more than one way")

    def method(self, kind, v, piece, window, fresh, others, context):
        low, high = window
        form = piece.body[0]
        two = len(piece.keys) + bool(low or high)
        self.ahead = [*self.g.loops, *(Loop(w, a, b, True, None) for w, a, b in context[len(self.g.loops):])]
        steady = self.steady(low, high, fresh)  # the loop whose steps let points arrive in order
        if form == "lines":
            if piece.keys or piece.groups:
                raise NoPlan("lines with a further condition")
            if not (low or high) and not fresh:
                return 0.2, "lines", piece, window, None
            if steady and not (low and high):
                return 0.2, "lines", piece, window, steady
            if not fresh and not (low and high) and self.backwards(window, piece, others, context):
                return 0.2, "turned", piece, window, "lines"
            raise NoPlan("lines within a moving window")
        if not fresh:
            if two <= 1:
                return 0.1, "sorted", piece, window, None
            whole = kind in ("sum", "any") and "float" not in map(self.g.type, piece.body[1])
            if two == 2 and whole and piece.keys and (low is None) != (high is None):
                if steady:
                    return 0.12, "arrive", piece, window, steady
                turned = self.steady(None, low, False) if low else self.steady(high, None, False)
                if turned:  # all of them, less the ones on the other side of the moving end
                    return 0.12, "rest", piece, window, turned
            if two == 2 and whole:
                return 0.15, "wavelet", piece, window, None
        floats = kind == "sum" and "float" in map(self.g.type, piece.body[1])
        if steady and len(piece.keys) <= 1 and not (piece.keys and low and high) and not (floats and (piece.keys or low and high)):
            return 0.12 if piece.keys or low and high or piece.groups else 0.05, "arrive", piece, window, steady
        if not fresh and len(piece.keys) == 1 and not (low and high) and not floats and self.backwards(window, piece, others, context):
            return 0.12, "turned", piece, window, "arrive"
        if fresh:
            raise NoPlan("it needs results that are still being computed, in an order that gives no shortcut")
        raise NoPlan("it has more than two ranges to satisfy at once" if two > 2 else "min or max over two ranges at once")

    def steady(self, low, high, fresh):
        """A loop variable i such that the window's moving end is i plus a constant and moves the way i does."""
        for k, l in enumerate(self.ahead):
            if l.up is None:
                continue
            if k and not moves(l.low, l.high) and not fresh:
                continue  # a short loop inside another: the points would arrive all over again each time
            end = high if l.up else low
            if end is not None:
                rest = combine(poly(end), poly(("var", l.var)), -1)
                if constant(rest) is not None:
                    c = constant(rest)
                    if fresh and (l.var not in self.g.building_vars or (c > 0 if l.up else c < 1)):
                        continue
                    return l.var
        return None

    @staticmethod
    def asking(piece, window):
        """The variables that the outer side of a question mentions."""
        said = [*piece.guards, *(o for _, o in piece.groups), *(x for k in piece.keys.values() for x in k), *piece.body[2], *window]
        return frozenset().union(*(free(x) for x in said if x is not None))

    def backwards(self, window, piece, others, context):
        """Could the outer loop be run from its other end first, just to answer this? It must be the only outer loop there is."""
        asks = self.asking(piece, window)
        if len(asks & others) != 1:
            return False
        (w, lo, hi), = [c for c in context if c[0] in asks & others]
        if (free(lo) | free(hi)) & {c[0] for c in context} or w in self.g.building_vars:
            return False
        end = window[0] if window[0] is not None else window[1]
        self.ahead = [Loop(w, lo, hi, window[0] is None, None)]
        return end is not None and self.steady(*window, False) is not None

    def ask_turned(self, kind, v, q, context, total):
        """j > i while i goes up: answer all questions beforehand, with i going down."""
        g = self.g
        _, _, piece, window, how = q
        asks = self.asking(piece, window)
        (w, lo, hi), = [c for c in context if c[0] in asks]
        whole = piece.filters, piece.guards, piece.groups, tuple(piece.keys.items()), piece.body, piece.low, piece.high, window, lo, hi
        made = ("turned", how, kind, tidy_names(tidy_names(whole, v), w, "**"))
        if made not in self.made:
            y = self.made[made] = g.fresh("turned")
            t = "f64" if total.type == "float" else "i64"
            lines, skip = [], g.fresh("skip")
            gate, self.gate, asked, self.parts = self.gate, None, self.parts, []
            with g.apart(lines, f"{y}_no"):
                g.put(f"{y} = NULL; {y}_has = NULL; {y}_low = {y}_n = 0; {y}_bad = E_ABSENT;", "{")
                low, high = g.ex(lo), g.ex(hi)
                g.put(f"{y}_low = {low}; {y}_n = span({low}, {high}); {y} = get({y}_n * 8); {y}_has = zeroed({y}_n);")
                g.open(w, lo, hi, low, high, up=window[0] is None)
                part = g.accumulator(reduction(kind, (), (), ONE if t == "i64" else ("float", 0.0)))
                with g.Into(g, g.lines, skip):
                    getattr(self, "ask_" + how)(kind, v, (0, how, piece, window, w), ((w, lo, hi),), part)
                g.put(f"if ({part.name}_any) {{ {y}[{w} - {y}_low] = {part.name}; {y}_has[{w} - {y}_low] = 1; }}", "continue;",
                      f"{skip}: if (error == E_STOP) goto {g.label};", f"error = OK; {y}_has[{w} - {y}_low] = 2;")
                g.close()
                g.put(f"{y}_bad = OK;", "}", f"if (0) {{ {y}_no: {y}_bad = error ? error : E_LARGE; error = OK; }}")
            self.gate, inner, self.parts = gate, list(dict.fromkeys(self.parts)), asked
            self.part(y, [f"{t} *{y}", f"uint8_t *{y}_has", f"i64 {y}_low, {y}_n", f"int {y}_bad"], lines, f"{y}_bad",
                      " + ".join([self.points(lo, hi), *(f"({p}_done ? 0 : {size})" if p else size for p, size in inner)]),
                      [*(p for p, _ in inner if p), *self.sums_first(piece, window, lo, hi)],
                      g.costly(lo, hi, piece.low, piece.high, *self.said(piece), *piece.guards, *(o for _, o in piece.groups), *(x for k in piece.keys.values() for x in k), *piece.body[2], *window))
            self.made[made, "parts"] = self.parts[-1]
        y = self.made[made]
        self.parts.append(self.made[made, "parts"])
        g.put(f"if ({y}_bad || (u64)({w} - {y}_low) >= (u64){y}_n || {y}_has[{w} - {y}_low] == 2) goto {g.label};", f"if ({y}_has[{w} - {y}_low]) {{")
        g.add(total, f"{y}[{w} - {y}_low]")
        g.put("}")

    # --- running a plan -----------------------------------------------------------------------------------------------

    def run(self, plan, e, context, total):
        g = self.g
        _, kind, binders, conditions, body, _ = e
        if plan.how == "nest":
            (v, lo, hi), own, inner, deeper = plan.data
            by, step, far = g.stride(v, lo, hi, own)
            own = [c for c in own if c is not step]
            g.open(v, lo, hi, context=context, by=by, far=far)
            inside = (*context, (v, lo, hi))
            # A costly test comes last: it is of no interest where the inner question finds nothing.
            late = [c for c in own if g.costly(c)] if deeper.how == "ask" else []
            for c in own:
                if c not in late:
                    g.put(f"if (!{g.ex(c, inside)}) continue;")
            part = g.accumulator(inner)
            if not self.into(inner, inside, part):
                g.loop(inner, inside, part)
            if late:
                g.put(f"if (!({g.found(part)})) continue;")
            for c in late:
                g.put(f"if (!{g.ex(c, inside)}) continue;")
            g.merge(total, part)
            if kind == "any":
                g.put(f"if ({total.name}) break;")
            g.close()
            self.note(e, f"loop over {plain_name(v)} outermost", plan.cost)
        elif plan.how == "split":
            made = []
            for x, _ in plan.data:
                part = g.accumulator(x)
                g.put(f"if ({g.found(made[-1])}) {{" if made else "{")  # Python gets to the next one only if there is something in this one
                with g.branch():
                    if not self.into(x, context, part):
                        g.loop(x, context, part)
                g.put("}")
                made.append(part)
            g.combine(total, made)
            self.note(e, "independent parts, each computed on its own", plan.cost)
        elif plan.how == "ask":
            v, asked = plan.data
            part = g.accumulator(reduction("sum", (), (), ONE)) if kind == "any" else total
            self.questions += 1
            steady, g.steady = g.steady, False
            for q in asked:
                ask, late = getattr(self, "ask_" + q[1]), [c for c in q[2].guards if g.costly(c)]
                if not late:
                    ask(part.kind, v, q, context, part)
                    continue
                mine = g.accumulator(reduction("sum", (), (), ONE) if kind == "any" else e)
                ask(part.kind, v, (*q[:2], q[2]._replace(guards=tuple(c for c in q[2].guards if c not in late)), *q[3:]), context, mine)
                g.put(f"if ({g.found(mine)}) {{")
                close = self.guarded(late, context)
                g.merge(part, mine)
                g.put(close + "}")
            g.steady = steady
            if kind == "any":
                g.put(f"if ({part.name} > 0) {total.name} = 1;")
            text = "; ".join(dict.fromkeys(self.describe(q, kind) for q in asked))
            self.note(e, text, plan.cost)
        else:
            g.loop(e, context, total)

    def describe(self, q, kind):
        _, method, piece, window, _ = q
        keys = [show(k) for k in piece.keys]
        by = " grouped by " + ", ".join(show(f) for f, _ in piece.groups) if piece.groups else ""
        if method == "convolution":
            return "convolution by number-theoretic transform"
        if method == "point":
            return "one item, looked up directly"
        if method == "turned":
            return self.describe((0, q[4], piece, window, True), kind) + ", from the far end"
        if method == "lines":
            return "lines in a Li Chao tree" + (", added as the loop advances" if q[4] else "")
        if method == "rest":
            return f"sorted by {keys[0]}, less a sweep with a tree over {keys[0]}" + by
        if method == "sorted":
            what = {"min": "minimum", "max": "maximum"}.get(kind, "total")
            if window != (None, None):
                return (f"running {what}s along the list" if what == "total" or None in window else f"table of {what}s over ranges of the list") + by
            return (f"sorted by {keys[0]}, with running {what}s" if keys else f"one {what}") + by
        if method == "wavelet":
            return "wavelet matrix over " + " and ".join(keys or ["position"]) + ("" if len(keys) == 2 else " and position") + by
        if keys:
            return f"sweep, with a tree over {keys[0]}" + by
        return ("sweep, with a tree over positions" if None not in window else f"running {dict(min='minimum', max='maximum').get(kind, 'total')}, updated as the loop advances") + by

    def guarded(self, guards, context):
        """Open an if for each condition on the outer side; returns how many braces to close."""
        for c in guards:
            self.g.put(f"if ({self.g.ex(c, context)}) {{")
        return "}" * len(guards)

    def scan(self, v, piece, before, body, *said):
        """Run over all points of a piece; `body` writes what happens to each one. said: the expressions that this computes.

        A point outside a list, or one that divides by zero, is left out: Python would stop with an error as soon as it counted it.
        """
        g = self.g
        g.need(reduction("sum", ((v, piece.low, piece.high),), piece.filters, ("all", *(x for x in said if x))))
        whole = not g.costly(*piece.filters, *said)
        low, high = g.ex(piece.low), g.ex(piece.high)
        g.put("{", f"i64 many = span({low}, {high}); if (many > {1 << 34}) {g.fail('E_MEMORY')}")
        if whole:
            g.tick("many")
        before()
        context, out = ((v, piece.low, piece.high),), g.fresh("out")
        g.open(v, piece.low, piece.high, low, high, tick=not whole)
        with g.Into(g, g.lines, out):
            for c in piece.filters:
                g.put(f"if (!{g.ex(c, context)}) continue;")
            body(context)
        g.put("continue;", f"{out}: if (error != E_INDEX && error != E_ZERO) goto {g.label};", "error = OK;")
        g.close(release=False)
        g.put("}")

    def index(self, v, piece, key, extra=()):
        """The points of a piece sorted by group and key, with one array for each extra value."""
        g = self.g
        extra = (*extra, ("var", v)) if key is not None and not piece.groups and key != ("var", v) and ("var", v) not in extra else extra
        made = ("index", piece.filters, tuple(f for f, _ in piece.groups), key, piece.low, piece.high, extra)
        # The inner variable has another name in each reduction.
        made = tidy_names(made, v)
        if made in self.made:
            self.parts.append(self.made[made, "parts"])
            return self.made[made]
        x = g.fresh("x")
        width, groups = len(piece.groups), [f for f, _ in piece.groups]
        types = ["f64" if g.type(e) == "float" else "i64" for e in extra]
        size, asked, lines = self.points(piece.low, piece.high), self.parts, []

        def before():
            g.put(f"{x} = index_new({width}, {int(key is not None)}, many);", *(f"{x}_v{k} = get(many * 8);" for k in range(len(extra))))

        def body(context):
            if width:
                g.put(f"i64 {x}_g[] = {{{', '.join([g.ex(f, context) for f in groups])}}}; memcpy({x}->names + {x}->n * {width}, {x}_g, {8 * width});")
            if key is not None:
                g.put(f"{x}->raw[{x}->n] = {g.ex(key, context)};")
            for k, e in enumerate(extra):
                y = g.ex(e, context)
                if types[k] == "f64":
                    g.put(f"if (unlikely({y} != {y})) {g.fail('E_FLOAT')}")
                g.put(f"{x}_v{k}[{x}->n] = {y};")
            g.put(f"{x}->n++;")
        with g.apart(lines, f"{x}_no"):
            g.put(f"{x} = NULL; {x}_bad = E_ABSENT;")
            self.scan(v, piece, before, body, *groups, key, *extra)
            g.put(f"index_finish({x}); {x}_bad = OK;", f"if (0) {{ {x}_no: {x}_bad = error ? error : E_LARGE; error = OK; }}")
        self.parts = asked
        self.part(x, [f"Index *{x}", f"int {x}_bad", *(f"{t} *{x}_v{k}" for k, t in enumerate(types))], lines, f"{x}_bad", size,
                  self.sums_first(piece, key, *extra), g.costly(piece.low, piece.high, *piece.filters, *groups, key, *extra))
        self.made[made], self.made[made, "parts"] = x, self.parts[-1]
        self.kept[x] = extra
        return x

    def sums_first(self, *said):
        """The running sums which these expressions read."""
        found = set()

        def look(x):
            if isinstance(x, str) and x in self.sums:
                found.add(x)
            for y in x.items() if isinstance(x, dict) else x if isinstance(x, (tuple, list)) else ():
                look(y)
        look(said)
        return sorted(found)

    def own(self, end, key, v, _, context):
        """If a bound is the key of the asking item itself, or one more: (that item, one more?)."""
        for w, _, _ in reversed(context):
            mine = poly(tidy(substitute(key, {v: ("var", w)})))
            more = constant(combine(poly(end), mine, -1))
            if more in (0, 1):
                return w, more
        return None

    def find(self, x, piece, low, high, context, own=None):
        """Positions l..r of the points that answer a question. own: (key, inner variable, which kept array holds that variable)."""
        g = self.g
        l, r = g.fresh("l"), g.fresh("r")
        g.put(f"if ({x}_bad) goto {g.label};")
        a = g.ex(low, context) if low else "I64_MIN"
        b = g.ex(high, context) if high else "I64_MAX"
        if high:
            g.put(f"if ({b} == I64_MAX) goto {g.label};")  # that means "no end" in the library
        if own and not piece.groups and own[0] != ("var", own[1]) and (low or high):
            ends = [low and self.own(low, *own, context), high and self.own(high, *own, context)]
            if (low is None or ends[0]) and (high is None or ends[1]):
                o = self.derived(x, "own", ("Own *", f"own_new({x}, {x}_v{own[2]})"))
                g.put(f"i64 {l} = " + (f"own_place({o}, {ends[0][0]}, {ends[0][1]}, {x}, {a})" if low else "0") + ";",
                      f"i64 {r} = " + (f"own_place({o}, {ends[1][0]}, {ends[1][1]}, {x}, {b})" if high else f"{x}->n") + ";", f"if ({r} < {l}) {r} = {l};")
                return l, r
        gs = "NULL"
        if piece.groups:
            gs = g.fresh("g")
            values = ", ".join(g.ex(o, context) for _, o in piece.groups)
            g.put(f"i64 {gs}[] = {{{values}}};")
        g.put(f"i64 {l}, {r}; index_range({x}, {gs}, {a}, {b}, &{l}, &{r});")
        return l, r

    def mine(self, x, key, v):
        return (key, v, self.kept[x].index(("var", v))) if key is not None and ("var", v) in self.kept[x] else None

    def ask_sorted(self, kind, v, q, context, total):
        g = self.g
        _, _, piece, (low, high), _ = q
        (key, (a, b)), = piece.keys.items() or [(None, (None, None))]
        if low or high:
            key, a, b = ("var", v), low, high
        close = self.guarded(piece.guards, context)
        _, mine, theirs = piece.body
        if kind in ("sum", "any"):
            kept = tuple(e for e in mine if e[0] != "int")
            x = self.index(v, piece, key, kept)
            l, r = self.find(x, piece, a, b, context, self.mine(x, key, v))
            for e, o in zip(mine, theirs):
                if e[0] == "int":
                    g.add_product(total, f"({r} - {l})", e, o, context)
                    continue
                k = kept.index(e)
                floats = g.type(e) == "float"
                p = self.derived(x, f"p{k}", ("Two *", f"prefix_twos({x}->n, {x}_v{k}, {x}->order, &{x}_bad)") if floats else ("i128 *", f"prefix_sums({x}->n, {x}_v{k}, {x}->order)"))
                if floats:
                    t = g.let("Two", f"two_minus({p}[{r}], {p}[{l}])")
                    g.put(f"if (unlikely(fabs({t}.a) < {p}[{x}->n + 1].a) && {l} < {r}) goto {g.label};")
                    g.add(total, f"{t}.a")
                    if total.exact:
                        g.add(total, f"{t}.b")
                else:
                    g.add_product(total, f"({p}[{r}] - {p}[{l}])", ONE, o, context)
        else:
            x = self.index(v, piece, key, mine)
            l, r = self.find(x, piece, a, b, context, self.mine(x, key, v))
            t = "f64" if g.type(mine[0]) == "float" else "i64"
            name = f"{kind}_{t}"
            g.put(f"if ({l} < {r}) {{")
            if a is None or b is None:
                p = self.derived(x, f"{kind}_{'run' if a is None else 'back'}", (f"{t} *", f"run_{name}({x}, {x}_v0, {int(a is not None)})"))
                got = f"{p}[{r} - 1]" if a is None else f"{p}[{l}]"
            else:
                p = self.derived(x, f"{kind}_best", (f"{t} **", f"sparse_{name}({x}, {x}_v0)"))
                got = f"best_{name}({p}, {l}, {r})"
            self.offer(total, got, theirs[0], t, context)
            g.put("}")
        g.put(close)

    def offer(self, total, got, outer, t, context):
        """A candidate for min or max, plus the asker's own part of the value."""
        g = self.g
        x = g.let(t, got)
        if outer and outer != ZERO:
            y = g.ex(outer, context)
            z = g.fresh()
            g.put(f"i64 {z}; if (__builtin_add_overflow({x}, {y}, &{z})) goto {g.label};")
            x = z
        g.add(total, x)

    def derived(self, x, name, how):
        """Something computed from an index right after it is built, once."""
        ctype, value = how
        key, y = (x, name), f"{x}_{name}"
        if key not in self.made:
            self.made[key] = y
            self.part(y, [f"{ctype}{y}"], [f"{y} = NULL; if (!{x}_bad) {y} = {value};"], "OK", after=[x])
        else:
            self.parts.append((y, "0"))
        return y

    def ask_wavelet(self, kind, v, q, context, total):
        g = self.g
        _, _, piece, (low, high), _ = q
        keys = list(piece.keys.items())
        if low or high:
            keys.insert(0, (("var", v), (low, high)))
        (first, (a, b)), (second, (c, d)) = keys
        close = self.guarded(piece.guards, context)
        _, mine, theirs = piece.body
        kept = tuple(e for e in mine if e[0] != "int")
        x = self.index(v, piece, first, (second, *kept))
        if (x, "wave", kept) not in self.made:
            w = self.made[x, "wave", kept] = g.fresh("wave")
            values = ", ".join(f"{x}_v{k + 1}" for k in range(len(kept)))
            self.part(w, [f"Wave *{w}"], [f"{w} = NULL; if (!{x}_bad) {{ i64 *values[] = {{{values or 'NULL'}}}; "
                                          f"{w} = wave_new({x}->n, {x}_v0, {x}->order, {len(kept)}, values, &{x}_bad); }}"], "OK", after=[x])
        w = self.made[x, "wave", kept]
        self.parts.append((w, "0"))
        l, r = self.find(x, piece, a, b, context, self.mine(x, first, v))
        ranks = []
        for end, none in ((c, "0"), (d, f"{w}->n")):
            if end is None:
                ranks.append(none)
                continue
            mine_ = self.own(end, second, v, 0, context) if second != ("var", v) else None
            value = g.ex(end, context)
            g.put(f"if ({value} == I64_MAX) goto {g.label};")
            if mine_ and ("var", v) in self.kept[x]:
                o = self.derived(x, "seat", ("i64 *", f"{w} ? seats({x}, {x}_v{self.kept[x].index(('var', v))}, {w}) : NULL"))
                at = g.let("i64", f"{mine_[0]} - {o}[0]")
                ranks.append(g.let("i64", f"(u64){at} < (u64){o}[1] && {o}[{at} + 2] >= 0 ? {o}[{at} + 2] + {mine_[1]} : wave_rank_of({w}, {value})"))
            else:
                ranks.append(g.let("i64", f"wave_rank_of({w}, {value})"))
        lo, hi = ranks
        for e, o in zip(mine, theirs):
            term = -1 if e[0] == "int" else kept.index(e)
            g.add_product(total, f"wave_range({w}, {l}, {r}, {lo}, {hi}, {term})", e if e[0] == "int" else ONE, o, context)
        g.put(close)

    def arrivals(self, v, piece, loop, window, declared, setup, body):
        """Points enter as `loop` advances. Writes what has to be there before the loop, and the catching-up here."""
        g = self.g
        again, loop = next((k > 0, l) for k, l in enumerate(g.loops) if l.var == loop)
        s = g.fresh("next")
        low, high = window
        end = high if loop.up else low

        def first():
            """Lines that set out with no point in."""
            lines, loops, g.loops = [], g.loops, []
            with g.branch(), g.Into(g, lines, g.fresh("out")):
                g.have, g.covered, g.steady = set(), set(), False  # these lines run earlier than what is written before them
                a, b = g.ex(piece.low), g.ex(piece.high)
                g.put("{", f"{s}_ready = 1; {s}_low = {a}; {s}_high = {b}; {s} = {f'{s}_low' if loop.up else f'{s}_high - 1'};", f"{s}_many = {s}_high > {s}_low ? {s}_high - {s}_low : 0;")
                setup(s)
                g.put("}", f"if (0) {{ {g.label}: {s}_ready = !passes(error); {s}_bad = 1; error = OK; }}")
            g.loops = loops
            return lines
        # Declared before anything can jump over it.
        loop.before.append([f"i64 {s}_low = 0, {s}_high = 0, {s} = 0, {s}_many = 0; int {s}_bad = 0, {s}_ready = 0;", *declared])
        self.parts.append((None, self.points(piece.low, piece.high)))
        if self.gate:
            # If the structures are there already, start with the loop. If they are made on the way, what is set up then has to outlive the
            # loops further in.
            if again:  # a loop inside another one may be short each time: every run of it has to show that setting out is worth it
                loop.before.append(f"if ({self.gate}) {{ {self.gate} = 0; {self.gate}_seen = {self.gate}_asked = 0; {self.gate}_many = -1; }}")
            else:
                loop.before.append([f"if ({self.gate}) {{", *first(), "}"])
            g.globals.append(f"static Arena {s}_arena;")
            g.put(f"if (unlikely(!{s}_ready)) {{", f"{s}_bad = 0; Arena *{s}_outside = use(&{s}_arena); release(0);", *first(), f"arena = {s}_outside;",
                  f"if (!{s}_ready) {g.fail('E_ABSENT')}", "}")
        else:
            loop.before.append(first())
        stop = g.ex(end, ((loop.var, loop.low, loop.high),))
        bad, skip = g.fresh("bad"), g.fresh("skip")
        g.put(f"if ({s}_bad) goto {g.label};")
        g.put(f"for (; {s} < {stop} && {s} < {s}_high; {s}++) {{" if loop.up else f"for (; {s} >= {stop} && {s} >= {s}_low; {s}--) {{", f"i64 {v} = {s};", head := [])
        saved, g.loops = g.loops, [*g.loops, Loop(v, piece.low, piece.high, None, None, head)]
        with g.Into(g, g.lines, bad):
            g.tick()
            context = ((v, piece.low, piece.high),)
            for c in piece.filters:
                g.put(f"if (!{g.ex(c, context)}) goto {skip};")
            body(s, context)
        g.loops = saved
        g.put(f"{skip}: continue;", f"{bad}: if (error == E_INDEX || error == E_ZERO) {{ error = OK; continue; }}", f"if (error != E_STOP) {{ {s}_bad = 1; error = OK; }} goto {g.label};", "}")
        return s

    def ask_arrive(self, kind, v, q, context, total):
        """Points become available while the outer loop runs, possibly with values computed a moment ago."""
        g = self.g
        _, _, piece, (low, high), loop = q
        _, mine, theirs = piece.body
        close = self.guarded(piece.guards, context)
        summing = kind in ("sum", "any")
        types = ["f64" if g.type(e) == "float" else "i64" for e in mine]
        counting = summing and all(e[0] == "int" for e in mine)
        if low and high and piece.groups:  # a window within a group: sort each group by position
            piece = piece._replace(keys={("var", v): (low, high)})
        position = low is not None and high is not None and not piece.groups  # a window: positions are places in the list
        ranked = bool(piece.keys)
        x = None
        if ranked or piece.groups:
            (key, (a, b)), = piece.keys.items() or [(None, (None, None))]
            x = self.index(v, piece, key, (("var", v),))
            self.places(x)
        cells = [g.fresh("cell") for _ in mine]
        exact = total.exact  # then each cell has a second one for its rounding errors
        declared = []
        for k, t in zip(cells, types):
            wide = "i128" if summing and t == "i64" else t
            if ranked or position:
                declared.append(f"{'Counts' if counting else 'Fenwick' if summing else f'Tree_{kind}_{t}'} *{k} = NULL;")
            elif x:
                declared.append(f"{wide} *{k} = NULL; uint8_t *{k}_any = NULL; f64 *{k}_c = NULL;")
            else:
                declared.append(f"{wide} {k} = 0; int {k}_any = 0; f64 {k}_c = 0;")

        def setup(s):
            if x:
                g.put(f"if ({x}_bad) {s}_bad = 1;")
            for k in cells:
                size = f"{x}->n" if ranked else f"{x}->groups" if x else f"{s}_many"
                if x:
                    size = f"({x}_bad ? 0 : {size})"
                if ranked or position:
                    g.put(f"{k} = {'counts_new' if counting else 'fenwick_new' if summing else f'tree_new_{kind}_{types[cells.index(k)]}'}({size});")
                elif x:
                    g.put(f"{k} = zeroed({size} * 16); {k}_any = zeroed({size});" + (f" {k}_c = zeroed({size} * 8);" if exact else ""))

        def body(s, inner):
            at = f"{v} - {s}_low"
            if x:
                at = g.let("i64", f"(u64)({v} - {x}_first) < (u64){x}_span ? {x}_place[{v} - {x}_first] : -1")
                g.put(f"if ({at} < 0) continue;")  # one that `scan` has left out
            values = []  # all of them before any is added: a point counts as a whole or not at all
            for t, e in zip(types, mine):
                values.append(g.ex(e, inner))
                if t == "f64":
                    g.put(f"if (unlikely({values[-1]} != {values[-1]})) {g.fail('E_FLOAT')}")
            for k, t, y in zip(cells, types, values):
                if ranked or position:
                    g.put(f"counts_add({k}, {at});" if counting else f"fenwick_add({k}, {at}, {y});" if summing else f"tree_add_{kind}_{t}({k}, {at}, {y});")
                    continue
                at_ = f"[{x}->group[{x}_point[{v} - {x}_first]]]" if x else ""
                cell, seen = f"{k}{at_}", f"{k}_any{at_}"
                if exact and t == "f64":
                    n = g.fresh()
                    g.put(f"f64 {n} = {cell} + {y}; {k}_c{at_} += fabs({cell}) >= fabs({y}) ? ({cell} - {n}) + {y} : ({y} - {n}) + {cell}; {cell} = {n}; {seen} = 1;")
                    continue
                g.put(f"{cell} += {y};" if summing else f"if (!{seen} || {y} {'<' if kind == 'min' else '>'} {cell}) {cell} = {y};", f"{seen} = 1;")
        s = self.arrivals(v, piece, loop, (low, high), declared, setup, body)
        if ranked:
            l, r = self.find(x, piece, a, b, context, self.mine(x, key, v))
        elif position:
            l = g.let("i64", f"{g.ex(low, context) if low else 'I64_MIN'}")
            r = g.let("i64", f"{g.ex(high, context) if high else 'I64_MAX'}")
            g.put(f"{l} = {l} < {s}_low ? 0 : {l} - {s}_low; {r} = {r} > {s}_high ? {s}_many : {r} - {s}_low; if ({l} > {r}) {l} = {r} = 0;", f"if ({r} < 0) {l} = {r} = 0;")
        elif x:
            gs, i = g.fresh("g"), g.fresh("spot")
            values = ", ".join(g.ex(o, context) for _, o in piece.groups)
            g.put(f"if ({x}_bad) goto {g.label};", f"i64 {gs}[] = {{{values}}}; i64 {i} = index_group({x}, {gs});", f"if ({i} >= 0) {{")
            close = "}" + close
        for k, t, e, o in zip(cells, types, mine, theirs):
            if ranked or position:
                if summing:
                    g.add_product(total, f"counts_sum({k}, {l}, {r})" if counting else f"fenwick_sum({k}, {l}, {r})", e if counting else ONE, o, context)
                else:
                    y = g.fresh()
                    g.put(f"{t} {y}; if ({l} < {r} && tree_best_{kind}_{t}({k}, {l}, {r}, &{y})) {{")
                    self.offer(total, y, o, t, context)
                    g.put("}")
                continue
            cell, seen = (f"{k}[{i}]", f"{k}_any[{i}]") if x else (k, f"{k}_any")
            if summing:
                if t == "f64":
                    g.add(total, cell)
                    if exact:
                        lost = f"{k}_c[{i}]" if x else f"{k}_c"
                        g.add(total, f"(isfinite({lost}) ? {lost} : 0)")
                else:
                    g.add_product(total, cell, ONE, o, context)
            else:
                g.put(f"if ({seen}) {{")
                self.offer(total, cell, o, t, context)
                g.put("}")
        g.put(close)

    def ask_rest(self, kind, v, q, context, total):
        """j > i while i goes up: everything, less what has arrived up to i."""
        g = self.g
        _, _, piece, (low, high), loop = q
        close = self.guarded(piece.guards, context)
        form, mine, theirs = piece.body
        less = tuple(("neg", o) if o is not None else ("int", -1) for o in theirs)
        self.ask_sorted("sum", v, (0, "sorted", piece._replace(guards=()), (None, None), None), context, total)
        self.ask_arrive("sum", v, (0, "arrive", piece._replace(guards=(), body=(form, mine, less)), (None, low) if low else (high, None), loop), context, total)
        g.put(close)

    def places(self, x):
        """For each value of the inner variable: its sorted position and its point number, or -1."""
        y = f"{x}_seats"
        if (x, "place") in self.made:
            self.parts.append((y, "0"))
            return
        self.made[x, "place"] = True
        self.part(y, [f"i64 {x}_first, {x}_span, *{x}_place, *{x}_point"], [
            f"{x}_first = {x}_span = 0; {x}_place = {x}_point = NULL;",
            f"if (!{x}_bad && {x}->n) {{ i64 n = {x}->n; {x}_first = {x}_v0[0]; i64 span = {x}_span = {x}_v0[n - 1] - {x}_first + 1; {x}_place = get(span * 8); {x}_point = get(span * 8);",
            f"memset({x}_place, 255, span * 8); memset({x}_point, 255, span * 8);",
            f"for (i64 i = 0; i < n; i++) {{ {x}_place[{x}_v0[{x}->order[i]] - {x}_first] = i; {x}_point[{x}_v0[i] - {x}_first] = i; }} }}"], "OK", after=[x])

    def ask_lines(self, kind, v, q, context, total):
        g = self.g
        _, _, piece, window, loop = q
        _, (slope, start), (at, outer) = piece.body
        close = self.guarded(piece.guards, context)
        sign = "" if kind == "min" else "-"
        t = g.fresh("lines")

        def add(inner):
            m, c = g.ex(slope, inner), g.ex(start, inner)
            g.put(f"if ({m} == I64_MIN || {c} == I64_MIN) {g.fail('E_OVERFLOW')}", f"lines_add({t}, {sign}{m}, {sign}{c});")
        asked, lines, size = self.parts, [], self.points(piece.low, piece.high)
        with g.apart(lines, f"{t}_no"):
            self.reach(t, at, context)
            if loop is None:
                g.put(f"{t} = NULL; {t}_bad = E_ABSENT;")
                self.scan(v, piece, lambda: g.put(f"{t} = lines_new({t}_from, {t}_to, many);"), add, slope, start)
                g.put(f"{t}_bad = OK;", f"if (0) {{ {t}_no: {t}_bad = error ? error : E_LARGE; error = OK; }}")
        self.parts = asked
        self.part(t, [f"i64 {t}_from, {t}_to", *([f"Lines *{t}", f"int {t}_bad"] if loop is None else [])], lines, f"{t}_bad" if loop is None else "OK", size,
                  self.sums_first(piece, at), g.costly(piece.low, piece.high, at, *(self.said(piece) if loop is None else [])))
        if loop is None:
            g.put(f"if ({t}_bad) goto {g.label};")
        else:
            self.arrivals(v, piece, loop, window, [f"Lines *{t} = NULL;"], lambda s: g.put(f"{t} = lines_new({t}_from, {t}_to, {s}_many);"), lambda s, inner: add(inner))
        x, y = g.ex(at, context), g.fresh()
        g.put(f"i128 {y}; if ({x} > {t}_to || {x} < {t}_from) goto {g.label};", f"if (lines_best({t}, {x}, &{y})) {{")
        if outer != ZERO:
            g.put(f"{y} {'+' if kind == 'min' else '-'}= {g.ex(outer, context)};")
        g.put(f"{y} = {sign}{y}; if ({y} > I64_MAX || {y} < I64_MIN) goto {g.label};")
        g.add(total, g.let("i64", f"(i64){y}"))
        g.put("}", close)

    def reach(self, t, at, context):
        """The range of points at which lines will be compared: the narrower it is, the faster."""
        g = self.g
        g.put(f"{t}_from = -((i64)1 << 62); {t}_to = (i64)1 << 62;")
        used = [c for c in context if c[0] in free(at)]
        if len(used) != 1 or any(n in g.building for n in tables(at)) or (free(used[0][1]) | free(used[0][2])) & {c[0] for c in context}:
            return
        (w, lo, hi), = used
        bad = g.fresh("bad")
        with g.branch(), g.Into(g, g.lines, bad):
            first, last = g.ex(lo), g.ex(hi)
            g.put(f"if (span({first}, {last}) <= 65536 + 4 * items) {{", "i64 low = I64_MAX, high = I64_MIN;")  # the program may stop long before the last one
            g.open(w, lo, hi, first, last)
            x = g.ex(at, ((w, lo, hi),))
            g.put(f"if ({x} < low) low = {x};", f"if ({x} > high) high = {x};")
            g.close()
            g.put(f"if (low <= high && low >= {t}_from && high <= {t}_to) {{ {t}_from = low; {t}_to = high; }}", "}", f"if (0) {{ {bad}: error = OK; }}")

    # --- convolution --------------------------------------------------------------------------------------------------

    def convolution(self, kind, v, tests, value, others, context):
        """A sum of a[j] * b[i - j] or a[j] * b[i + j] over j."""
        if kind != "sum" or len(value) != 1:
            return None
        (m, c), = value.items()
        both = [a for a in m if self.mixed(a, v, others)]
        if not both or any(a[0] != "get" or len(a) != 3 for a in both):
            return None
        me = (("var", v),)
        first = poly(both[0][2])
        turn = first.get(me)
        shift = {k: x for k, x in first.items() if k != me}
        if turn not in (1, -1) or v in free(expression(shift)) or any(poly(a[2]) != first for a in both):
            return None
        mine = [a for a in m if v in free(a) and a not in both]
        if not mine or any(free(a) & others for a in mine) or any(n in self.g.building for a in m for n in tables(a)):
            return None
        s = self.g.fresh("s")
        left, right, guards = [], [], []
        for t in tests:
            if t[0] == "is":
                f = free(t[1])
                if v in f and f & others:
                    return None
                (left if v in f else guards).append(t[1] if t[2] else ("not", t[1]))
                continue
            p, op = t[1], "lt" if t[0] == "lt" else "eq"
            e = expression(p)
            if v not in free(e):
                guards.append((op, e, ZERO))
            elif not free(e) & others:
                left.append((op, e, ZERO))
            else:  # must be about j + shift alone
                k = p.get(me, 0)
                rest = combine(p, scale(first, k * turn), -1)
                if v in free(expression(rest)) or free(expression(rest)) & others:
                    return None
                right.append((op, expression(combine(scale({(("var", s),): 1}, k * turn), rest)), ZERO))
        ranges = {w: (a, b) for w, a, b in context}
        ends = bound(expression(shift), ranges, False), bound(expression(shift), ranges, True)
        if None in ends:
            return None
        # The inner variable's own range comes from its tests; without an end in sight there is no plan.
        lows, highs = [], []
        for op, e, _ in left:
            p = poly(e)
            rest = {k: x for k, x in p.items() if k != me}
            if op == "lt" and p.get(me) in (1, -1) and v not in free(expression(rest)):
                (highs if p[me] == 1 else lows).append(expression(scale(rest, -1)) if p[me] == 1 else expression(combine(rest, {(): 1})))
        for op, e, _ in right:  # s = turn * j + shift
            p = poly(e)
            rest = {k: x for k, x in p.items() if k != (("var", s),)}
            if op != "lt" or abs(p.get((("var", s),), 0)) != 1:
                continue
            up = p[(("var", s),)] == 1
            end = expression(scale(rest, -1)) if up else expression(combine(rest, {(): 1}))
            if turn == 1:
                (highs if up else lows).append(("sub", end, ends[0]) if up else ("sub", end, ends[1]))
            else:
                (lows if up else highs).append(("add", ("sub", ends[0], end), ONE) if up else ("add", ("sub", ends[1], end), ONE))
        if not lows or not highs:
            return None
        low, high = tidy(joined(lows, "max2")), tidy(joined(highs, "min2"))
        outer = expression({tuple(a for a in m if v not in free(a)): c})
        factor = expression({tuple(mine): 1})
        other = expression({tuple(("get", a[1], ("var", s)) for a in both): 1})
        piece = Piece(tuple(left), tuple(guards), (), {}, (factor, other, outer, right, s, turn, expression(shift), ends), low, high)
        return 0.1, "convolution", piece, (None, None), None

    def ask_convolution(self, kind, v, q, context, total):
        g = self.g
        piece = q[2]
        factor, other, outer, right, s, turn, shift, (least, most) = piece.body
        made = ("convolution", tidy_names((piece.filters, factor, piece.low, piece.high), v), tidy_names((tuple(right), other), s), turn, least, most)
        close = self.guarded(piece.guards, context)
        if made not in self.made:
            y, asked, lines, size = g.fresh("conv"), self.parts, [], f"{self.points(piece.low, piece.high)} + {self.points(least, most)}"

            def before():
                g.put(f"{y}_from = {g.ex(piece.low)}; {y}_many = many; {y}_a = zeroed(many * 8);")
            with g.apart(lines, f"{y}_no"):
                g.put(f"{y} = NULL; {y}_low = {y}_n = 0; {y}_bad = E_ABSENT;", f"i64 {y}_from, {y}_many, *{y}_a;")
                self.scan(v, piece, before, lambda inner: g.put(f"{y}_a[{v} - {y}_from] = {g.ex(factor, inner)};"), factor)
                a, b = g.ex(least), g.ex(most)
                # s = turn * j + shift covers this range:
                g.put(f"{y}_low = {a}; {y}_n = {b} - {a} + 1;",
                      f"i64 {y}_s0 = " + (f"{y}_from + {a}" if turn == 1 else f"{a} - ({y}_from + {y}_many - 1)") + ";",
                      f"i64 {y}_sn = {y}_n > 0 && {y}_many > 0 ? {y}_n + {y}_many - 1 : 0; i64 *{y}_b = zeroed({y}_sn * 8);")
                low, high = ("var", f"{y}_s0"), ("add", ("var", f"{y}_s0"), ("var", f"{y}_sn"))
                g.open(s, low, high)
                inner, out = ((s, low, high),), g.fresh("out")
                with g.Into(g, g.lines, out):
                    for c in right:
                        g.put(f"if (!{g.ex(c, inner)}) continue;")
                    g.put(f"{y}_b[{s} - {y}_s0] = {g.ex(other, inner)};")
                g.put("continue;", f"{out}: if (error != E_INDEX && error != E_ZERO) goto {g.label};", "error = OK;")
                g.close()
                g.put(f"{y} = get(({y}_n > 0 ? {y}_n : 0) * 8); {y}_bad = {y}_n > 0 && correlate({y}_a, {y}_many, {y}_b, {y}_sn, {turn}, {y}, {y}_n) ? E_LARGE : OK;",
                      f"if (0) {{ {y}_no: {y}_bad = error ? error : E_LARGE; error = OK; }}")
            self.parts = asked
            self.part(y, [f"i64 *{y}, {y}_low, {y}_n", f"int {y}_bad"], lines, f"{y}_bad", size, self.sums_first(piece),
                      g.costly(piece.low, piece.high, least, most, *piece.filters, factor, other, *right))
            self.made[made], self.made[made, "parts"] = y, self.parts[-1]
        y = self.made[made]
        self.parts.append(self.made[made, "parts"])
        d = g.ex(shift, context)
        g.put(f"if ({y}_bad) goto {g.label};")
        g.add_product(total, f"{y}[{d} - {y}_low]", ONE, outer, context)
        g.put(close)


def tidy_names(made, v, name="*"):
    """A key for reuse in which the inner variable has a fixed name."""
    def turn(x):
        if isinstance(x, tuple):
            return ("var", name) if x == ("var", v) else tuple(map(turn, x))
        return x
    return turn(made)


def plain_name(v):
    return v.removesuffix("_down").rpartition("_")[0] or v


SIGN = {"add": "+", "sub": "-", "mul": "*", "floordiv": "//", "mod": "%", "div": "/", "ratio": "/", "fpow": "**", "lt": "<", "le": "<=", "eq": "==", "ne": "!=", "and": "and", "or": "or",
        "fadd": "+", "fsub": "-", "fmul": "*", "flt": "<", "fle": "<=", "feq": "==", "fne": "!="}


LEVEL = {"or": 1, "and": 2, "not": 3, "lt": 4, "le": 4, "eq": 4, "ne": 4, "flt": 4, "fle": 4, "feq": 4, "fne": 4, "add": 5, "sub": 5, "fadd": 5, "fsub": 5,
         "mul": 6, "fmul": 6, "div": 6, "ratio": 6, "floordiv": 6, "mod": 6, "neg": 7, "fneg": 7, "fpow": 8, "if": 0}


def show(e, inside=0) -> str:
    """An expression as a person would write it, with brackets where they are needed."""
    k = e[0]
    if k in ("int", "float", "bool"):
        return str(e[1])
    if k == "var":
        return f"len({plain_name(e[1][:-3])})" if e[1].endswith("_n0") else f"len({plain_name(e[1][:-3])}[0])" if e[1].endswith("_n1") else plain_name(e[1])
    if k == "get" and len(e) == 3 and e[2][0] == "var" and e[2][1].startswith("at_"):
        return plain_name(e[2][1])[3:]  # for x in a: the program calls it x
    if k == "get":
        return plain_name(e[1]) + "".join(f"[{show(x)}]" for x in e[2:])
    if k == "call":
        return f"{plain_name(e[1])}({', '.join(map(show, e[2:]))})"
    if k == "at":
        return show(e[2], inside)
    if k in ("fkey", "float_", "exact", "sure"):
        return show(e[1], inside)
    if k == "reduce":
        loops = " ".join(f"for {plain_name(v)} in range({show(lo)}, {show(hi)})" for v, lo, hi in e[2])
        tests = "".join(f" if {show(c)}" for c in e[3])
        return f"{e[1]}({show(e[4])} {loops}{tests})"
    level = LEVEL.get(k)
    if k in SIGN:
        text = f"{show(e[1], level)} {SIGN[k]} {show(e[2], level + 1)}"
    elif k in ("neg", "fneg"):
        text = f"-{show(e[1], level)}"
    elif k == "not":
        text = f"not {show(e[1], level)}"
    elif k == "if":
        text = f"{show(e[2], 1)} if {show(e[1], 1)} else {show(e[3])}"
    else:
        return f"{k.rstrip('2')}({', '.join(show(x) for x in e[1:])})"
    return f"({text})" if level < inside else text


class Hoister(Planner):
    """Only computes once, before a loop, what does not change in it, as the program does with a name. All else stays as it is written."""

    def into(self, e, context, total) -> bool:
        level = self.outside(e)
        return level is not None and self.hoist(e, context, total, level)

    def note(self, e, text, cost):
        pass


__all__ = ["FALSE", "Hoister", "Planner", "show", "walk"]
