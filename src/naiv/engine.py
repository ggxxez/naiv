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
          10: (ValueError, "the root of a negative number"), 11: (OverflowError, "a power is too large for a float"), 12: (RecursionError, "a function keeps calling itself")}
MEMORY, ODD = 6, 8  # out of memory; an infinity or a nan in the data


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
    flags = [*os.environ.get("NAIV_OPT", "-O2").split(), "-march=native", "-shared", "-fPIC", "-w", "-fno-math-errno", "-ffp-contract=off", "-lm", "-lpthread"]
    key = hashlib.sha256("\0".join([cc, *flags, source]).encode()).hexdigest()[:32]
    folder = pathlib.Path(os.environ.get("NAIV_CACHE") or pathlib.Path.home() / ".cache" / "naiv")
    folder.mkdir(parents=True, exist_ok=True)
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
        types = {type(x) for x in flat} if not isinstance(value, range) else {int}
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
        return Array(name, t, sizes)
    raise NaivError(f"{shown} is a {type(value).__name__}", hint="arguments may be numbers, strings, lists, and lists of equally long lists")


EXACT = 1 << 53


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
        while isinstance(value, (Fast, functools._lru_cache_wrapper)):  # naiv remembers results anyway
            value = value.function if isinstance(value, Fast) else value.__wrapped__
        tree = tree_of(value) if inspect.isfunction(value) else None
        if tree is None:
            return value
        tree.outside = Outside(value, self.used)
        return tree

    @staticmethod
    def same(used):
        """Is everything that was looked up still what it was?"""
        for outside, name, value in used:
            now = outside.raw(name)
            if now is not value and not (type(now) is type(value) and isinstance(now, (bool, int, float, str, list, tuple)) and now == value):
                return False
        return True


class Program:
    """One function compiled for one combination of argument types."""

    def __init__(self, tree: ast.FunctionDef, kinds, outside=None, fast=True, naturals=(), odd=0):
        from .plan import Planner
        self.unit = Front(kinds, outside, naturals, odd).function(tree)
        self.used = outside.used if outside else []
        self.given = len(kinds)
        self.gen = Gen(self.unit, None)
        self.gen.odd = odd
        if fast and not odd:
            self.gen.planner = Planner(self.gen)
        self.source = self.gen.program()
        self.notes = self.gen.notes
        self.library = self.lock = None
        self.fallbacks = 0
        self.written, self.runs = written_depth(self.unit, self.gen.used), self.gen.deepest

    def report(self) -> dict:
        """What the compiler did, as plain data."""
        steps = list(dict.fromkeys(n["how"] for n in self.notes))
        logs = self.gen.sorts or any(w in s for s in steps for w in ("sorted", "tree", "sweep", "wavelet", "convolution"))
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
            data = (t * (n * (m or 1) if m is not None else n)).from_address(cell.p) if n else []
            data = [bool(x) for x in data] if r.type == BOOL else [words[x] for x in data] if r.type == TEXT else list(data)
            if r.letters:
                return "".join(data)
            return data if m is None else [data[k * m:(k + 1) * m] for k in range(n)]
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
        bound.apply_defaults()
        return {n: plain_python(v) for n, v in bound.arguments.items()}

    def compiled(self, arguments, naive=False, odd=0) -> Program:
        """The program for arguments of these types."""
        kinds = [(n, kind_of(f"{n}_p", v, self.notes().get(n))) for n, v in arguments.items()]
        # Whether a number is negative decides what a[i:i + k] means, so each sign gets its own program.
        naturals = {n for n, v in arguments.items() if isinstance(v, int) and v >= 0}
        key = naive, odd, tuple((n, (k, n in naturals) if isinstance(k, str) else (k.type, k.letters, len(k.sizes), k.sizes[-1])) for n, k in kinds)
        if key not in self.programs or not Outside.same(self.programs[key].used):
            self.programs[key] = Program(self.tree, kinds, Outside(self.function, []), not (self.naive or naive), naturals, odd)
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
            return self.compiled(arguments, odd=2 if any(has_nan(v) for v in values) else 1)(values)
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
    """The functions of a Python file, without running the file: a list of Fast objects in order, by name."""
    with tokenize.open(path) as f:
        tree = ast.parse(f.read(), str(path))
    space, out, kept, unread = {"__name__": "naiv_program"}, [], [], {}
    for s in tree.body:
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in s.names] if isinstance(s, ast.Import) else [s.module]
            if not set(names) <= {"functools", "itertools", "math", "typing", "naiv", "__future__", "collections.abc"}:
                raise NaivError(f"import of {', '.join(map(str, names))}", s.lineno, "a naiv program may only import functools, itertools, math and typing")
            kept.append(s)
        elif isinstance(s, ast.FunctionDef):
            s.decorator_list = []
            kept.append(s)
        elif isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value is not None and plain(s.value) and not {n.id for n in ast.walk(s.value) if isinstance(n, ast.Name)} & unread.keys():
            kept.append(s)
            for n in written(s):
                unread.pop(n, None)
        else:  # not run, so nobody knows what the names it changes hold from here on
            unread |= {n: Unread(s.lineno) for n in written(s)}
    try:
        exec(compile(ast.Module(kept, []), str(path), "exec"), space)
    except (NameError, ArithmeticError, TypeError, ValueError, AttributeError) as e:
        raise NaivError(f"the file cannot be loaded: {e}", hint="outside its functions, a file may only define constants made of numbers, texts and lists") from None
    space |= unread
    for s in kept:
        if isinstance(s, ast.FunctionDef) and inspect.isfunction(space.get(s.name)):
            space[s.name]._naiv_tree = s
    for s in kept:
        if isinstance(s, ast.FunctionDef) and getattr(space[s.name], "_naiv_tree", None) is s:
            f = Fast.__new__(Fast)
            functools.update_wrapper(f, space[s.name])
            f.function, f.naive, f.programs, f.tree, f.signature = space[s.name], False, {}, s, inspect.signature(space[s.name])
            out.append(f)
    return out


def written(s):
    """The names that a statement outside the functions of a file gives a value to, or may change."""
    if isinstance(s, ast.If) and isinstance(s.test, ast.Compare) and isinstance(s.test.left, ast.Name) and s.test.left.id == "__name__":
        return set()  # what a file does when it is run, not when it is read
    out = set()
    for n in ast.walk(s):
        if isinstance(n, ast.ClassDef):
            out.add(n.name)
        elif isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            out.add(n.id)
        elif isinstance(n, (ast.Subscript, ast.Attribute)) and (not isinstance(n.ctx, ast.Load) or isinstance(n, ast.Attribute)):
            while isinstance(n, (ast.Subscript, ast.Attribute)):
                n = n.value
            if isinstance(n, ast.Name):
                out.add(n.id)
    return out - {"math", "itertools", "functools", "typing"}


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
