"""Compile and call naiv functions from Python."""
from __future__ import annotations

import ast
import copy
import ctypes
import functools
import hashlib
import inspect
import os
import pathlib
import secrets
import shutil
import subprocess
import textwrap
import threading
import tokenize
from array import array

from .core import NaivError
from .front import BOOL, FLOAT, INT, TEXT, Array, Front, Unread
from .gen import Gen, written_depth

ERRORS = {1: (IndexError, "list index out of range"), 2: (ZeroDivisionError, "division by zero"), 3: (OverflowError, "a result does not fit in 64 bits"),
          4: (ValueError, "min() or max() of nothing, and no default"), 5: (RecursionError, "a function keeps calling itself"), 6: (MemoryError, "there is not enough memory"),
          7: (NaivError, "a table entry is read before the loop has filled it, or a loop fills it from a negative index on"),
          9: (OverflowError, "a whole number above 2**53 meets a float, which cannot hold it exactly"),
          10: (ValueError, "the root of a negative number"), 11: (OverflowError, "a power is too large for a float"), 12: (RecursionError, "a function keeps calling itself"),
          14: (NaivError, "a nan is sorted, or looked for in a list"), 15: (RuntimeError, "naiv has lost track of what it has made"), 16: (RuntimeError, "naiv has stopped too early")}
MEMORY, ODD = 6, 8  # out of memory; an infinity or a nan in the data
LARGEST = 3_000_000  # characters of C


class Cell(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p), ("n", ctypes.c_int64 * 2), ("i", ctypes.c_int64), ("f", ctypes.c_double), ("type", ctypes.c_int64)]


def compiler():
    for name in (os.environ.get("CC"), "clang", "gcc", "cc"):
        if name and shutil.which(name):
            return name
    raise NaivError("no C compiler found", hint="install clang or gcc, or set CC")


BUILDING = threading.Lock()
LIBRARIES = {}  # file -> (library, lock). A library keeps its data in static variables, so only one thread may run it at a time.


def build(source: str):
    """Compile C to a shared library, once for each source."""
    with BUILDING:
        path = compiled(source)
        if path not in LIBRARIES:
            LIBRARIES[path] = ctypes.CDLL(path), threading.Lock()
        return LIBRARIES[path]


def compiled(source: str) -> str:
    cc = compiler()
    speed = "-O2" if source.count("\n") < 6000 else "-O1"  # clang takes minutes for very long functions
    flags = [*os.environ.get("NAIV_OPT", speed).split(), "-march=native", "-shared", "-fPIC", "-w", "-fno-math-errno", "-fno-builtin-pow", "-ffp-contract=off", "-lm", "-lpthread"]
    key = hashlib.sha256("\0".join([cc, *flags, source]).encode()).hexdigest()[:32]
    folder = pathlib.Path(os.environ.get("NAIV_CACHE") or pathlib.Path.home() / ".cache" / "naiv")
    folder.mkdir(parents=True, exist_ok=True)
    folder = folder.resolve()  # a plain file name would be looked for among the system's libraries
    target = folder / f"{key}.so"
    if not target.exists():
        mine = f"{key}.{os.getpid()}.{secrets.token_hex(4)}"
        code, made = folder / f"{mine}.c", folder / f"{mine}.so"
        code.write_text(source)
        done = subprocess.run([cc, str(code), "-o", str(made), *flags], capture_output=True, text=True)
        if done.returncode and "native" in done.stderr:  # some compilers do not know the processor they run on
            done = subprocess.run([cc, str(code), "-o", str(made), *(f for f in flags if f != "-march=native")], capture_output=True, text=True)
        if done.returncode:
            raise AssertionError(f"internal error: the generated C does not compile\n{done.stderr[:2000]}")
        os.replace(made, target)
        code.unlink()
    return str(target)


def kind_of(name, value, note=None):
    """The type of an argument: a scalar type, or an Array for a list. The annotation decides where the value leaves it open."""
    wanted, shown = written_type(note), name.removesuffix("_p")
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return FLOAT if wanted == (0, "float") and abs(value) <= EXACT else INT
    if isinstance(value, float):
        return FLOAT
    if isinstance(value, str):
        return Array(name, TEXT, [("var", f"{name}_n0")], letters=True)
    if isinstance(value, (list, tuple, range, array)):
        flat, rows = value, None
        if len(value) and isinstance(value[0], (list, tuple)):
            if any(not isinstance(r, (list, tuple)) or len(r) != len(value[0]) for r in value):
                raise NaivError(f"the rows of {shown} differ in length")
            rows = len(value[0])
            flat = [x for r in value for x in r]
        elif not len(value) and wanted[0] == 2:
            rows = 0
        types = {type(x) for x in flat} if not isinstance(value, range) else {int} if value else set()
        t = TEXT if types == {str} else FLOAT if float in types and types <= {int, float, bool} else BOOL if types == {bool} else INT if types <= {int, bool} else None
        if t is None:
            raise NaivError(f"{shown} holds {', '.join(sorted(x.__name__ for x in types))}", hint="lists may hold whole numbers, floats or strings, but not a mixture")
        if not types and wanted[1] in ("float", "str", "bool"):
            t = {"float": FLOAT, "str": TEXT, "bool": BOOL}[wanted[1]]
        elif t == INT and wanted[1] == "float" and max(map(abs, flat)) <= EXACT:
            t = FLOAT
        if t == FLOAT and int in types and any(type(x) is int and abs(x) > EXACT for x in flat):
            raise OverflowError(f"{shown} holds floats and a whole number above 2**53, which a float cannot hold exactly")
        sizes = [("var", f"{name}_n0")]
        if rows is not None:  # rows of a few items are points or pairs, and their length is part of the program
            sizes.append(("int", rows) if rows <= 8 else ("var", f"{name}_n1"))
        return Array(name, t, sizes, whole=t == FLOAT and bool({int, bool} & types), forms=tuple(form(x) for x in (value, value[0] if rows is not None and len(value) else [])))
    raise NaivError(f"{shown} is a {type(value).__name__}", hint="arguments may be numbers, strings, lists, and lists of equally long lists")


EXACT = 1 << 53


def form(value):
    """What kind of sequence a value is."""
    return next((t.__name__ for t in (list, tuple, range, array) if isinstance(value, t)), "list")


@functools.lru_cache(maxsize=1000)
def written_type(note):
    """(how many lists deep, what they hold) of an annotation such as "list[list[int]]"."""
    text, depth = (note or "").replace("typing.", "").replace(" ", "").strip("'\""), 0
    while text.partition("[")[0].lower() in ("list", "sequence", "tuple", "iterable") and text.endswith("]"):
        text, depth = text.partition("[")[2][:-1].removesuffix(",..."), depth + 1
    return depth, text


def plain_python(value):
    """A number or an array of numpy as Python's own numbers and lists."""
    return value.tolist() if hasattr(value, "tolist") and hasattr(value, "dtype") else value


def tree_of(function):
    """The definition of a function, always the same object, with the line numbers of its file. None if it cannot be read."""
    if hasattr(function, "__wrapped__"):  # a wrapper does more than the source it shows
        return None
    tree = getattr(function, "_naiv_tree", None)
    if tree is None:
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        except (OSError, TypeError, SyntaxError, IndexError):
            return None
        if not isinstance(tree, ast.FunctionDef) or tree.name != function.__name__:  # a lambda, for one
            return None
        ast.increment_lineno(tree, function.__code__.co_firstlineno - 1)
        function._naiv_tree = tree
    return tree


class Outside:
    """What a function sees of the world around it: the function it was made in, and its module."""

    def __init__(self, function, used):
        self.function, self.used = function, used  # used: (outside, name, value) of all that was looked up, to notice a change

    def raw(self, name):
        free = self.function.__code__.co_freevars
        if name in free and self.function.__closure__:
            try:
                return self.function.__closure__[free.index(name)].cell_contents
            except ValueError:
                return None
        return self.function.__globals__.get(name)

    def find(self, name):
        value = self.raw(name)
        self.used.append((self, name, copy.deepcopy(value) if isinstance(value, (list, tuple)) else value))
        remembers = False
        while isinstance(value, (Fast, functools._lru_cache_wrapper)):
            remembers |= not isinstance(value, Fast)
            value = value.function if isinstance(value, Fast) else value.__wrapped__
        tree = tree_of(value) if inspect.isfunction(value) else None
        if tree is None:
            return value
        tree.remembers = remembers or getattr(tree, "remembers", False)
        tree.outside = Outside(value, self.used)
        return tree

    @staticmethod
    def same(used):
        """Is everything that was looked up still what it was?"""
        for outside, name, value in used:
            now = outside.raw(name)
            if now is not value and not alike(now, value):
                return False
        return True


def alike(x, y):
    """Are two constants the same, with the same types?"""
    if type(x) is not type(y) or not isinstance(x, (bool, int, float, str, list, tuple)):
        return False
    return len(x) == len(y) and all(map(alike, x, y)) if isinstance(x, (list, tuple)) else x == y


class Program:
    """One function compiled for one combination of argument types."""

    def __init__(self, tree: ast.FunctionDef, kinds, outside=None, fast=True, naturals=(), odd=0, whole=False):
        from .plan import Hoister, Planner
        for planner in [Planner, Hoister] if fast and not odd else [Hoister] if fast else [None]:
            self.unit = Front(kinds, outside, naturals, odd).function(tree)
            self.gen = Gen(self.unit, None)
            self.gen.odd, self.gen.whole = odd, whole or any(a.whole for a in self.unit.arrays.values())
            self.gen.planner = planner and planner(self.gen)
            self.source = self.gen.program()
            if len(self.source) <= LARGEST:  # the C compiler would take minutes for more; then the loops stay as they are written
                break
        self.used = outside.used if outside else []
        self.given = len(kinds)
        self.notes = self.gen.notes
        self.library = self.lock = None
        self.fallbacks = 0
        self.written, self.runs = written_depth(self.unit, self.gen.used), self.gen.deepest

    def report(self) -> dict:
        """What the compiler did, as plain data."""
        steps = list(dict.fromkeys(n["how"] for n in self.notes))
        logs = self.gen.sorts or any(w in s for s in steps for w in ("sorted", "tree", "sweep", "wavelet", "convolution", "table of"))
        return {"as_written": growth(self.written, self.gen.sorts and self.written == 1),
                "runs_in": growth(self.runs, logs and (self.runs < self.written or self.runs == 1)), "faster": self.runs < self.written, "steps": steps,
                "why_not": self.why_not() if self.runs > 1 else []}

    def why_not(self):
        out = sorted(set(self.gen.planner.reasons())) if self.gen.planner else []
        tables = [a for a in self.unit.arrays.values() if a.kind == "function" and len(a.vars) > 1]
        return out + [f"{a.shown} has {len(a.vars)} arguments, and every combination of them may be asked for" for a in tables]

    def __call__(self, values):
        if self.library is None:
            library, self.lock = build(self.source)
            self.library = library  # last, for other threads that look at the same moment
        values = dict(zip((n for n, _ in self.unit.params), values)) | self.unit.given
        constants = {n: k[1] if k[0] == "constant" else values[k[1]] for n, k in self.unit.params if isinstance(k, tuple)}
        texts = [values[n] for n, k in self.unit.params if isinstance(k, Array) and k.type == TEXT]
        words = sorted({x for v in texts for x in (v if isinstance(v, str) else flatten(v))} | {*constants.values()})
        rank = {w: i for i, w in enumerate(words)}
        cells, kept = (Cell * max(1, len(self.unit.params)))(), []
        for cell, (name, kind) in zip(cells, self.unit.params):
            value = values.get(name)
            if isinstance(kind, tuple):
                cell.i = rank[constants[name]]
            elif isinstance(kind, Array):
                flat = flatten(value) if len(kind.sizes) == 2 else value
                try:
                    data = array("d", flat) if kind.type == FLOAT else array("i", flat) if kind.type == BOOL else array("q", [rank[x] for x in flat] if kind.type == TEXT else flat)
                except OverflowError:
                    raise OverflowError(f"{name.removesuffix('_p')} holds a number that does not fit in 64 bits") from None
                kept.append(data)
                cell.p, cell.n[0] = data.buffer_info()[0], len(value)
                cell.n[1] = len(value[0]) if len(kind.sizes) == 2 and value else 0
            elif kind == FLOAT:
                cell.f = value
            else:
                if not -(1 << 63) <= value < 1 << 63:
                    raise OverflowError(f"{name.removesuffix('_p')} does not fit in 64 bits")
                cell.i = value
        out = (Cell * len(self.unit.results))()
        with self.lock:
            code = self.library.naiv_run(cells, out)
            try:
                if code == ODD:
                    raise Odd
                if code:
                    kind, text = ERRORS[code]
                    raise kind(text)
                results = [self.result(o, r, words) for o, r in zip(out, self.unit.results)]
                self.fallbacks = self.library.naiv_fallbacks()
            finally:
                self.library.naiv_free()
        del kept
        return tuple(results) if self.unit.shape == "tuple" else results[0]

    @staticmethod
    def result(cell, r, words):
        if isinstance(r, Array):
            n, m = cell.n[0], cell.n[1] if len(r.sizes) == 2 else None
            t = ctypes.c_double if r.type == FLOAT else ctypes.c_int64 if r.type != BOOL else ctypes.c_int
            data = (t * (n * m if m is not None else n)).from_address(cell.p)[:] if n and m != 0 else []
            data = [bool(x) for x in data] if r.type == BOOL else [words[x] for x in data] if r.type == TEXT else data
            if r.letters:
                return "".join(data)
            outer, inner = (tuple if x == "tuple" else list for x in r.forms)
            return outer(data) if m is None else outer(inner(data[k * m:(k + 1) * m]) for k in range(n))
        return cell.f if r[1] == FLOAT else bool(cell.i) if r[1] == BOOL else words[cell.i] if r[1] == TEXT else cell.i


class Odd(Exception):
    """The data holds an infinity or a nan."""


def growth(power, logs):
    n = {0: "constant", 1: "n"}.get(power, f"n^{power}")
    return n + (" log n" if logs and power else "")


def flatten(rows):
    return [x for r in rows for x in r] if rows and isinstance(rows[0], (list, tuple)) else rows


class Fast:
    """A Python function that runs as compiled code. Made by the decorator `fast`."""

    def __init__(self, function, naive=False):
        functools.update_wrapper(self, function)
        if not inspect.isfunction(function):
            raise NaivError(f"{getattr(function, '__name__', function)} is not a plain Python function",
                            hint="put @fast directly above def, below any other decorator; a cache is not needed, since naiv remembers results")
        self.function, self.naive, self.programs, self.tree = function, naive, {}, tree_of(function)
        if self.tree is None:
            raise NaivError(f"the source of {function.__name__} is not available", hint="fast needs a function made with def, in a file or a notebook, directly below @fast")
        self.signature = inspect.signature(function)

    def program(self, *args, **named) -> Program:
        return self.compiled(self.bound(args, named))

    def bound(self, args, named):
        """The arguments of a call by name, as Python's own numbers and lists."""
        bound = self.signature.bind(*args, **named)
        for a in (*self.tree.args.posonlyargs, *self.tree.args.args, *self.tree.args.kwonlyargs):
            if a.arg not in bound.arguments and hasattr(a, "unread"):
                raise NaivError(a.unread, self.tree.lineno, f"give {a.arg} when you call {self.tree.name}")
        bound.apply_defaults()
        return {n: plain_python(v) for n, v in bound.arguments.items()}

    def compiled(self, arguments, naive=False, odd=0) -> Program:
        """The program for arguments of these types."""
        kinds = [(n, kind_of(f"{n}_p", v, self.notes().get(n))) for n, v in arguments.items()]
        # Whether a number is negative decides what a[i:i + k] means, so each sign gets its own program.
        naturals = {n for n, v in arguments.items() if isinstance(v, int) and v >= 0}
        # Whole numbers that become floats, because the annotation says so or because there is a float among them, are watched: a float cannot
        # hold what they may grow into.
        whole = any(k == FLOAT and isinstance(v, int) or isinstance(k, Array) and k.whole for (_, k), v in zip(kinds, arguments.values()))
        key = naive, odd, whole, tuple((n, (k, n in naturals) if isinstance(k, str) else (k.type, k.letters, len(k.sizes), k.sizes[-1], k.forms)) for n, k in kinds)
        if key not in self.programs or not Outside.same(self.programs[key].used):
            self.programs[key] = Program(self.tree, kinds, Outside(self.function, []), not (self.naive or naive), naturals, odd, whole)
        return self.programs[key]

    def notes(self):
        """The annotations as they are written."""
        if "_notes" not in self.__dict__:
            self._notes = {a.arg: ast.unparse(a.annotation) for a in (*self.tree.args.posonlyargs, *self.tree.args.args, *self.tree.args.kwonlyargs) if a.annotation}
        return self._notes

    def __call__(self, *args, **named):
        arguments = self.bound(args, named)
        values = list(arguments.values())
        try:
            return self.compiled(arguments)(values)
        except Odd:  # with an infinity or a nan in the data, only the order that Python takes gives what Python gives
            given = self.compiled(arguments).unit.given.values()
            return self.compiled(arguments, odd=2 if any(has_nan(v) for v in (*values, *given)) else 1)(values)
        except MemoryError:  # the faster algorithms need more room than the loops do
            if self.naive:
                raise
            return self.compiled(arguments, naive=True)(values)


def has_nan(value):
    return any(x != x for x in flatten(value)) if isinstance(value, (list, tuple, array)) else value != value


def fast(function):
    """Decorator: run a naive Python function with the algorithm naiv derives from it."""
    return Fast(function)


def load(path):
    """The functions of a Python file, without running the file: a list of Fast objects in order, by name.

    Only constants are worked out. Whatever else the file does outside its functions is not run, so that nobody knows any more what the names
    hold that it may change."""
    with tokenize.open(path) as f:
        tree = ast.parse(f.read(), str(path))
    space, kept, unread, same = {"__name__": "naiv_program"}, [], {}, {}  # same: name -> all names that may stand for the same list
    functions = {}  # name -> all functions of this name, wherever they are
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            functions.setdefault(n.name, []).append(n)

    def one_list(names):
        group = names.union(*(same.get(n, ()) for n in names))
        same.update(dict.fromkeys(group, group))

    def run(s):
        try:
            exec(compile(ast.Module([s], []), str(path), "exec"), space)
        except (NameError, ArithmeticError, TypeError, ValueError, AttributeError, IndexError) as e:
            raise NaivError(f"the file cannot be loaded: {e}", hint="outside its functions, a file may only define constants made of numbers, texts and lists") from None

    def lists(names):
        return {m for n in names for m in same.get(n, {n}) if isinstance(space.get(m), (list, tuple))}
    for s in tree.body:
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in s.names] if isinstance(s, ast.Import) else [s.module]
            if not set(names) <= {"functools", "itertools", "math", "typing", "naiv", "__future__", "collections.abc"}:
                raise NaivError(f"import of {', '.join(map(str, names))}", s.lineno, "a naiv program may only import functools, itertools, math and typing")
            run(s)
        elif isinstance(s, ast.FunctionDef):
            s.strange = any(ast.unparse(d).split("(")[0].rpartition(".")[2] not in ("fast", "cache", "lru_cache") for d in s.decorator_list)
            s.remembers = any(ast.unparse(d).split("(")[0].rpartition(".")[2] in ("cache", "lru_cache") for d in s.decorator_list)
            s.decorator_list = []
            s.early = {n: unread[n] for d in (*s.args.defaults, *s.args.kw_defaults) if d for n in names_in(d) & unread.keys()}
            space.update({n: None for n in s.early})  # what it was is no longer true, and must not get into the defaults
            run(s)
            space[s.name]._naiv_tree = s
            kept.append(s)
            unread.pop(s.name, None)
            if s.strange:
                unread[s.name] = Unread(s.lineno)
        elif isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value is not None and plain(s.value) and not (read_in(s) & unread.keys()):
            run(s)
            unread = {n: x for n, x in unread.items() if n not in written(s)}
            one_list(names_in(s) - {"math"})
        elif not fast_again(s):
            told, new, meddles = reached(s, functions, same)
            unread |= dict.fromkeys(new | (lists(told | new) if meddles else set()), Unread(s.lineno))
            one_list(told | new)
    out = []
    for s in kept:
        function = space[s.name]
        if getattr(function, "_naiv_tree", None) is s:
            defaults = [*zip(reversed([*s.args.posonlyargs, *s.args.args]), reversed(s.args.defaults)), *((a, d) for a, d in zip(s.args.kwonlyargs, s.args.kw_defaults) if d)]
            for a, d in defaults:  # a list that is a default changes with everything that stands for the same list
                late = {n: unread[n] for n in names_in(d) & unread.keys() if isinstance(space.get(n), (list, tuple))} | {n: x for n, x in s.early.items() if n in names_in(d)}
                for n, x in late.items():
                    a.unread = f"the value of {n} (line {x.line}) is only known when the file runs"
            f = Fast.__new__(Fast)
            functools.update_wrapper(f, function)
            f.function, f.naive, f.programs, f.tree, f.signature = function, False, {}, s, inspect.signature(function)
            out.append(f)
    space |= unread
    return out


def names_in(n):
    return {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}


def read_in(n):
    return {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}


def fast_again(s):
    """Is this statement `f = fast(f)`, or what a file does only when it is run?"""
    if isinstance(s, ast.If) and isinstance(s.test, ast.Compare) and ast.unparse(s.test).replace('"', "'") in ("__name__ == '__main__'", "'__main__' == __name__") and not s.orelse:
        return True
    return isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and ast.unparse(s.value.func).rpartition(".")[2] in ("fast", "cache") \
        and len(s.value.args) == 1 and ast.unparse(s.value.args[0]) == ast.unparse(s.targets[0])


def written(s):
    """The names that a statement gives another value to."""
    out = set()
    for n in ast.walk(s):
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).partition(".")[0] for a in n.names}
        elif isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            out.add(n.id)
        elif isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name):
            out.add(n.value.id)
    return out - {"math", "itertools", "functools", "typing"}


def reached(s, functions, same):
    """What a statement that is not run may do: (the names that it can get at, those that it gives another value to, whether it may change a
    list in place), all of this also through the functions of the file."""
    told, new, meddles, todo, seen = set(), written(s), meddling(s), [s], set()
    while todo:
        n = todo.pop()
        new |= {m for x in ast.walk(n) if isinstance(x, ast.Global) for m in x.names}
        for name in names_in(n) - told:
            told.add(name)
            for m in same.get(name, {name}) & functions.keys() - seen:
                seen.add(m)
                todo += functions[m]
                meddles |= any(map(meddling, functions[m]))
    return told - functions.keys(), new, meddles


IN_PLACE = {"append", "extend", "insert", "remove", "pop", "clear", "sort", "reverse"}
NEW = {"list", "sorted", "set", "dict", "int", "float", "str", "bool", "len", "abs", "round", "range"}


def meddling(s):
    """May a statement or function change a list that it has not made itself?"""
    def new(e, deep):
        """Is this made on the spot? deep: with nothing inside that may be a list from elsewhere."""
        if isinstance(e, (ast.Constant, ast.Compare, ast.UnaryOp, ast.JoinedStr)):
            return True
        if isinstance(e, ast.Name):
            return e.id in numbers
        if isinstance(e, ast.BinOp):
            lists = [x for x in (e.left, e.right) if isinstance(x, ast.List)]
            return not deep or not isinstance(e.op, (ast.Add, ast.Mult)) or all(new(x, True) for x in (lists if lists and isinstance(e.op, ast.Mult) else (e.left, e.right)))
        if isinstance(e, (ast.List, ast.Tuple)):
            return not deep or all(new(x, True) for x in e.elts)
        if isinstance(e, ast.ListComp):
            return not deep or new(e.elt, True)
        return isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in NEW and (not deep or e.func.id not in ("list", "sorted", "set", "dict"))
    # name -> what goes into it; names that are given a value here; names that come about in another way; those of whole numbers and floats
    values, given, others, numbers = {}, set(), set(), set()
    if isinstance(s, ast.FunctionDef):
        numbers = {x.arg for x in ast.walk(s) if isinstance(x, ast.arg) and x.annotation and ast.unparse(x.annotation) in ("int", "float", "str", "bool")} \
            | {x.target.id for x in ast.walk(s) if isinstance(x, (ast.For, ast.comprehension)) and isinstance(x.target, ast.Name) and ast.unparse(x.iter).startswith("range(")}
        for x in ast.walk(s):
            if isinstance(x, (ast.Assign, ast.AnnAssign)) and x.value is not None:
                for t in x.targets if isinstance(x, ast.Assign) else [x.target]:
                    if isinstance(t, ast.Name):
                        given.add(t.id)
                        values.setdefault(t.id, []).append(x.value)
                    elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                        values.setdefault(t.value.id, []).append(ast.List([x.value], ast.Load()))
                    else:
                        others |= names_in(t)
            elif isinstance(x, ast.AugAssign) and isinstance(x.target, ast.Name):
                values.setdefault(x.target.id, []).append(ast.List([x.value], ast.Load()))
            elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and isinstance(x.func.value, ast.Name):
                values.setdefault(x.func.value.id, []).append(ast.List(x.args, ast.Load()))
            elif isinstance(x, (ast.For, ast.comprehension)):
                others |= names_in(x.target)
            elif isinstance(x, ast.arg):
                others.add(x.arg)
            elif isinstance(x, (ast.Global, ast.Nonlocal)):
                others |= set(x.names)
            elif isinstance(x, (ast.With, ast.NamedExpr, ast.Match, ast.Try, ast.Lambda, ast.ClassDef)):
                return True

    def mine(e, deep):
        while isinstance(e, ast.Subscript):
            e, deep = e.value, True
        return isinstance(e, ast.Name) and e.id in given - others and all(new(v, deep) for v in values[e.id])
    for x in ast.walk(s):
        if isinstance(x, ast.AugAssign):
            if not mine(x.target, False):
                return True
        elif isinstance(x, (ast.Subscript, ast.Attribute)) and not isinstance(x.ctx, ast.Load) or isinstance(x, ast.Attribute) and (x.attr in IN_PLACE or x.attr[:2] == "__"):
            if not mine(x.value, False):
                return True
        elif isinstance(x, ast.Name) and x.id in ("setattr", "delattr", "exec", "eval", "globals", "locals", "vars"):
            return True
    return False


def plain(n):
    """Is this a constant expression that is safe to work out?"""
    if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Pow, ast.LShift)):
        return plain(n.left) and isinstance(n.right, ast.Constant) and isinstance(n.right.value, (int, float)) and abs(n.right.value) <= 1000
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult) and (isinstance(n.left, (ast.List, ast.Tuple)) or isinstance(n.right, (ast.List, ast.Tuple))):
        return all(plain(x) for x in (n.left, n.right)) and any(isinstance(x, ast.Constant) and isinstance(x.value, int) and x.value <= 10**6 for x in (n.left, n.right))
    if isinstance(n, ast.Call):
        return isinstance(n.func, ast.Name) and n.func.id in ("float", "int", "len", "min", "max", "sum", "abs", "sorted", "list") and all(map(plain, n.args)) and not n.keywords
    if isinstance(n, ast.Subscript):
        return plain(n.value) and plain(n.slice)
    if isinstance(n, ast.Attribute):
        return isinstance(n.value, ast.Name) and n.value.id == "math"
    return isinstance(n, (ast.Constant, ast.Name, ast.UnaryOp, ast.BinOp, ast.List, ast.Tuple)) and all(plain(x) for x in ast.iter_child_nodes(n) if isinstance(x, ast.expr))
