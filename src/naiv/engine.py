"""Compile and call naiv functions from Python."""
from __future__ import annotations

import ast
import ctypes
import functools
import hashlib
import inspect
import os
import pathlib
import shutil
import subprocess
import textwrap
import threading
from array import array

from .core import NaivError
from .front import BOOL, FLOAT, INT, TEXT, Array, Front
from .gen import Gen, written_depth

ERRORS = {1: (IndexError, "list index out of range"), 2: (ZeroDivisionError, "division by zero"), 3: (OverflowError, "a result does not fit in 64 bits"),
          4: (ValueError, "min() or max() of nothing, and no default"), 5: (RecursionError, "a function keeps calling itself"), 6: (MemoryError, "a table would be too large")}


class Cell(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p), ("n", ctypes.c_int64 * 2), ("i", ctypes.c_int64), ("f", ctypes.c_double), ("type", ctypes.c_int64)]


def compiler():
    for name in (os.environ.get("CC"), "clang", "gcc", "cc"):
        if name and shutil.which(name):
            return name
    raise NaivError("no C compiler found", hint="install clang or gcc, or set CC")


def build(source: str) -> ctypes.CDLL:
    """Compile C to a shared library, once for each source."""
    cc = compiler()
    flags = [*os.environ.get("NAIV_OPT", "-O2").split(), "-march=native", "-shared", "-fPIC", "-w", "-fno-math-errno", "-ffp-contract=off", "-lm", "-lpthread"]
    key = hashlib.sha256("\0".join([cc, *flags, source]).encode()).hexdigest()[:32]
    folder = pathlib.Path(os.environ.get("NAIV_CACHE") or pathlib.Path.home() / ".cache" / "naiv")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{key}.so"
    if not target.exists():
        code, made = folder / f"{key}.{os.getpid()}.c", folder / f"{key}.{os.getpid()}.so"
        code.write_text(source)
        done = subprocess.run([cc, str(code), "-o", str(made), *flags], capture_output=True, text=True)
        if done.returncode:
            raise AssertionError(f"internal error: the generated C does not compile\n{done.stderr[:2000]}")
        os.replace(made, target)
        code.unlink()
    return ctypes.CDLL(str(target))


def kind_of(name, value):
    """The type of an argument: a scalar type, or an Array for a list."""
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return INT
    if isinstance(value, float):
        return FLOAT
    if isinstance(value, str):
        return Array(name, TEXT, [("var", f"{name}_n0")])
    if hasattr(value, "tolist") and hasattr(value, "dtype"):
        value = value.tolist()
    if isinstance(value, (list, tuple, range, array)):
        flat, rows = value, None
        if len(value) and isinstance(value[0], (list, tuple)):
            rows = len(value[0])
            if any(len(r) != rows for r in value):
                raise NaivError(f"the rows of {name} differ in length")
            flat = [x for r in value for x in r]
        types = {type(x) for x in flat}
        t = TEXT if types == {str} else FLOAT if float in types and types <= {int, float, bool} else INT if types <= {int, bool} else None
        if t is None:
            raise NaivError(f"{name} holds {', '.join(sorted(x.__name__ for x in types))}", hint="lists may hold whole numbers, floats or strings, but not a mixture")
        if types == {bool}:
            t = INT
        return Array(name, t, [("var", f"{name}_n0")] if rows is None else [("var", f"{name}_n0"), ("int", rows)])
    raise NaivError(f"{name} is a {type(value).__name__}", hint="arguments may be numbers, strings, lists, and lists of equally long lists")


class Program:
    """One function compiled for one combination of argument types."""

    def __init__(self, tree: ast.FunctionDef, kinds, lookup=None, fast=True, naturals=()):
        from .plan import Planner
        self.unit = Front(kinds, lookup, naturals).function(tree)
        self.gen = Gen(self.unit, None)
        if fast:
            self.gen.planner = Planner(self.gen)
        self.source = self.gen.program()
        self.notes = self.gen.notes
        self.library = None
        self.lock = threading.Lock()
        self.fallbacks = 0
        self.written, self.runs = written_depth(self.unit), self.gen.deepest

    def report(self) -> dict:
        """What the compiler did, as plain data."""
        steps = list(dict.fromkeys(n["how"] for n in self.notes))
        logs = any(w in s for s in steps for w in ("sorted", "tree", "sweep", "wavelet", "convolution"))
        return {"as_written": growth(self.written, False), "runs_in": growth(self.runs, logs), "faster": self.runs < self.written, "steps": steps,
                "why_not": self.why_not() if self.runs > 1 else []}

    def why_not(self):
        out = sorted(set(self.gen.planner.reasons())) if self.gen.planner else []
        tables = [a for a in self.unit.arrays.values() if a.kind == "function" and len(a.vars) > 1]
        return out + [f"{a.shown} has {len(a.vars)} arguments, and every combination of them is computed" for a in tables]

    def __call__(self, values):
        if self.library is None:
            self.library = build(self.source)
        words = sorted({x for v, (_, k) in zip(values, self.unit.params) if isinstance(k, Array) and k.type == TEXT for x in (v if isinstance(v, str) else flatten(v))}
                       | {k[1] for _, k in self.unit.params if isinstance(k, tuple)})
        rank = {w: i for i, w in enumerate(words)}
        cells, kept = (Cell * max(1, len(self.unit.params)))(), []
        for cell, (name, kind), value in zip(cells, self.unit.params, [*values, *[None] * len(self.unit.params)]):
            if isinstance(kind, tuple):
                cell.i = rank[kind[1]]
            elif isinstance(kind, Array):
                if hasattr(value, "tolist"):
                    value = value.tolist()
                flat = flatten(value) if len(kind.sizes) == 2 else value
                try:
                    data = array("d", flat) if kind.type == FLOAT else array("q", [rank[x] for x in flat] if kind.type == TEXT else flat)
                except OverflowError:
                    raise OverflowError(f"{name} holds a number that does not fit in 64 bits") from None
                kept.append(data)
                cell.p, cell.n[0] = data.buffer_info()[0], len(value)
                cell.n[1] = len(value[0]) if len(kind.sizes) == 2 and value else 0
            elif kind == FLOAT:
                cell.f = value
            else:
                if not -(1 << 63) <= value < 1 << 63:
                    raise OverflowError(f"{name} does not fit in 64 bits")
                cell.i = value
        out = (Cell * len(self.unit.results))()
        with self.lock:
            code = self.library.naiv_run(cells, out)
            try:
                if code:
                    kind, text = ERRORS[code]
                    raise kind(text)
                results = [self.result(o, r) for o, r in zip(out, self.unit.results)]
                self.fallbacks = self.library.naiv_fallbacks()
            finally:
                self.library.naiv_free()
        del kept
        return tuple(results) if self.unit.shape == "tuple" else results[0]

    @staticmethod
    def result(cell, r):
        if isinstance(r, Array):
            n, m = cell.n[0], cell.n[1] if len(r.sizes) == 2 else None
            t = ctypes.c_double if r.type == FLOAT else ctypes.c_int64 if r.type != BOOL else ctypes.c_int
            data = (t * (n * (m or 1) if m is not None else n)).from_address(cell.p) if n else []
            data = [bool(x) for x in data] if r.type == BOOL else list(data)
            return data if m is None else [data[k * m:(k + 1) * m] for k in range(n)]
        return cell.f if r[1] == FLOAT else bool(cell.i) if r[1] == BOOL else cell.i


def growth(power, logs):
    n = {0: "constant", 1: "n"}.get(power, f"n^{power}")
    return n + (" log n" if logs and power else "")


def flatten(rows):
    return [x for r in rows for x in r] if rows and isinstance(rows[0], (list, tuple)) else rows


class Fast:
    """A Python function that runs as compiled code. Made by the decorator `fast`."""

    def __init__(self, function, naive=False):
        functools.update_wrapper(self, function)
        self.function, self.naive, self.programs = function, naive, {}
        try:
            self.tree = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        except (OSError, TypeError, SyntaxError, IndexError):
            raise NaivError(f"the source of {function.__name__} is not available") from None
        self.signature = inspect.signature(function)

    def lookup(self, name):
        value = self.function.__globals__.get(name)
        if value is None and self.function.__closure__:
            value = dict(zip(self.function.__code__.co_freevars, (c.cell_contents for c in self.function.__closure__))).get(name)
        if isinstance(value, Fast):
            return value.tree
        if inspect.isfunction(value):
            return ast.parse(textwrap.dedent(inspect.getsource(value))).body[0]
        return value

    def program(self, *args, **named) -> Program:
        bound = self.signature.bind(*args, **named)
        bound.apply_defaults()
        kinds = [(n, kind_of(n, v)) for n, v in bound.arguments.items()]
        # Whether a number is negative decides what a[i:i + k] means, so each sign gets its own program.
        naturals = {n for n, v in bound.arguments.items() if isinstance(v, int) and v >= 0}
        key = tuple((n, (k, n in naturals) if isinstance(k, str) else (k.type, len(k.sizes), k.sizes[-1])) for n, k in kinds)
        if key not in self.programs:
            self.programs[key] = Program(self.tree, kinds, self.lookup, not self.naive, naturals)
        return self.programs[key]

    def __call__(self, *args, **named):
        bound = self.signature.bind(*args, **named)
        bound.apply_defaults()
        return self.program(*args, **named)(list(bound.arguments.values()))


def fast(function):
    """Decorator: run a naive Python function with the algorithm naiv derives from it."""
    return Fast(function)


def load(path):
    """The functions of a Python file, without running the file: a list of Fast objects in order, by name."""
    tree = ast.parse(pathlib.Path(path).read_text(), str(path))
    space, out = {"__name__": "naiv_program"}, []
    kept = [s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.Import, ast.ImportFrom)) or isinstance(s, (ast.Assign, ast.AnnAssign)) and isinstance(s.value, ast.Constant)]
    for s in kept:
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in s.names] if isinstance(s, ast.Import) else [s.module]
            if not set(names) <= {"functools", "itertools", "math", "typing", "naiv", "__future__"}:
                raise NaivError(f"import of {', '.join(map(str, names))}", s.lineno, "a naiv program may only import functools, itertools, math and typing")
        if isinstance(s, ast.FunctionDef):
            s.decorator_list = []
    exec(compile(ast.Module(kept, []), str(path), "exec"), space)
    trees = {s.name: s for s in kept if isinstance(s, ast.FunctionDef)}
    for name, s in trees.items():
        f = Fast.__new__(Fast)
        functools.update_wrapper(f, space[name])
        f.function, f.naive, f.programs, f.tree, f.signature = space[name], False, {}, s, inspect.signature(space[name])
        f.lookup = lambda n, space=space: trees.get(n, space.get(n) if isinstance(space.get(n), (bool, int, float)) else None)
        out.append(f)
    return out
