"""Grade the answers of the study: right or wrong on many small inputs, then right and fast on a million items.

    python study/grade.py study/answers.json

Every answer runs in a process of its own with a time limit. The reference is the obvious Python solution in tasks.py on small inputs, and the
same solution compiled by naiv on the large one, where Python would take months.
"""
import ast
import collections
import inspect
import json
import multiprocessing
import os
import pathlib
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import tasks  # noqa: E402

from naiv import NaivError, fast  # noqa: E402
from naiv.engine import load  # noqa: E402
from naiv.reference import python  # noqa: E402

BIG, LIMIT = 1_000_000, 20
SMALL = [(n, seed, top) for seed in range(12) for n in (1, 2, 3, 5, 8, 13, 24) for top in (3, 12, 1000)]
TASKS = {t.__name__: t for t in tasks.TASKS}


def signature(name):
    d = ast.parse(inspect.getsource(TASKS[name])).body[0]
    return [ast.unparse(a.annotation) for a in d.args.args], ast.unparse(d.returns)


def cpp_library(name, code, folder):
    """Compile an answer in C++ behind a plain C interface."""
    kinds, result = signature(name)
    params, call = [], []
    for i, k in enumerate(kinds):
        if k == "int":
            params.append(f"int64_t p{i}")
            call.append(f"p{i}")
        else:
            params.append(f"const int64_t *p{i}, int64_t n{i}")
            call.append(f"std::vector<int64_t>(p{i}, p{i} + n{i})")
    body = f"auto r = {name}({', '.join(call)});"
    body += " *many = 1; out = (int64_t *)malloc(8); out[0] = r;" if result == "int" else " *many = r.size(); out = (int64_t *)malloc(8 * r.size() + 8); std::copy(r.begin(), r.end(), out);"
    source = f"#include <bits/stdc++.h>\n{code}\nextern \"C\" int64_t *entry({', '.join([*params, 'int64_t *many'])}) {{ int64_t *out; {body} return out; }}\n"
    (folder / "a.cpp").write_text(source)
    done = subprocess.run(["g++", "-std=c++17", "-O2", "-march=native", "-w", "-shared", "-fPIC", str(folder / "a.cpp"), "-o", str(folder / "a.so")], capture_output=True, text=True)
    if done.returncode:
        raise NaivError("does not compile: " + next((x for x in done.stderr.splitlines() if "error" in x), "")[:200])
    import ctypes
    from array import array
    f = ctypes.CDLL(str(folder / "a.so")).entry
    f.restype = ctypes.POINTER(ctypes.c_int64)

    def run(*args):
        given, kept, many = [], [], ctypes.c_int64()
        for a in args:
            if isinstance(a, int):
                given.append(ctypes.c_int64(a))
            else:
                kept.append(array("q", a))
                given += [ctypes.c_void_p(kept[-1].buffer_info()[0]), ctypes.c_int64(len(a))]
        out = f(*given, ctypes.byref(many))
        return out[0] if result == "int" else out[:many.value]
    return run


def grade(job, box):
    name, arm, code = job
    try:
        with tempfile.TemporaryDirectory() as d:
            folder = pathlib.Path(d)
            if arm == "cpp":
                run = cpp_library(name, code, folder)
            else:
                (folder / "a.py").write_text(code)
                found = [f for f in load(folder / "a.py") if f.tree.name == name]
                if not found:
                    raise NaivError(f"no function called {name}")
                run = found[0]
            right = python(fast(TASKS[name]))
            for n, seed, top in SMALL:
                args = tasks.inputs(name, n, seed, top)
                want, got = right(*args), run(*args)
                if want != got:
                    box.put({"verdict": "wrong", "detail": f"{args} gives {got}, not {want}"[:300]})
                    return
            args = tasks.inputs(name, BIG)
            box.put({"verdict": "slow", "detail": f"over {LIMIT} s on {BIG:,} items"})  # unless it finishes
            start = time.perf_counter()
            got = run(*args)
            took = time.perf_counter() - start
            same = got == fast(TASKS[name])(*args)
            box.put({"verdict": "right" if same else "differs", "seconds": round(took, 3), "detail": "" if same else "another answer than the reference on a million items"})
    except NaivError as e:
        box.put({"verdict": "refused", "detail": str(e)[:300]})
    except Exception as e:  # noqa: BLE001
        box.put({"verdict": "crashed", "detail": f"{type(e).__name__}: {e}"[:300]})


def limited(job):
    box = multiprocessing.Queue()
    p = multiprocessing.Process(target=grade, args=(job, box))
    p.start()
    p.join(LIMIT * 2 + 25)
    if p.is_alive():
        p.kill()
        p.join()
    out = {"verdict": "crashed", "detail": f"the process ended with code {p.exitcode}"}
    while not box.empty():
        out = box.get()
    return out


def main():
    answers = json.loads(pathlib.Path(sys.argv[1]).read_text())
    os.environ.setdefault("NAIV_CACHE", tempfile.mkdtemp())
    jobs = [(a["model"], a["arm"], s["name"], s["code"]) for a in answers for s in a["solutions"] or [] if s["name"] in TASKS]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(int(os.environ.get("JOBS", "3"))) as pool:
        graded = list(pool.map(lambda j: limited((j[2], j[1], j[3])), jobs))
    rows = [{"model": m, "arm": a, "task": t, "lines": sum(bool(x.strip()) for x in c.splitlines()), "characters": len(c), **g} for (m, a, t, c), g in zip(jobs, graded)]
    pathlib.Path(sys.argv[1]).with_name("results.json").write_text(json.dumps(rows, indent=1))
    for m, a in dict.fromkeys((r["model"], r["arm"]) for r in rows):
        mine = [r for r in rows if (r["model"], r["arm"]) == (m, a)]
        times = sorted(r["seconds"] for r in mine if r["verdict"] == "right")
        size = f"{sum(r['lines'] for r in mine)} lines, {sum(r['characters'] for r in mine):,} characters"
        print(f"{m:7} {a:5} {dict(collections.Counter(r['verdict'] for r in mine))}  median {times[len(times) // 2] if times else '-'} s, {size}")
        for r in mine:
            if r["verdict"] != "right":
                print(f"      {r['task']}: {r['verdict']}: {r['detail'][:230]}")


if __name__ == "__main__":
    main()
