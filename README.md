# naiv

**Write the obvious program. naiv runs a faster algorithm.**

```python
from naiv import fast

@fast
def charged_twice(customer: list[int], amount: list[int], minute: list[int]) -> int:
    """How many pairs of orders look like the same order placed twice?"""
    n = len(customer)
    return sum(1 for i in range(n) for j in range(i)
               if customer[i] == customer[j] and amount[i] == amount[j] and abs(minute[i] - minute[j]) <= 5)
```

This compares every order with every other one. For a million orders that is half a trillion comparisons: about 3 hours in Python, 46 seconds in C.
With `@fast` it takes **0.5 seconds**, and the answer is the same.

A compiler normally makes your algorithm run faster. naiv replaces it. Here it found that orders can be grouped by customer and amount and
counted in order of time, and it wrote that program instead. You keep the version that anyone can check.

## Why now

More and more code is written by AI, and the work that is left for people is to check it. An AI can write the clever version of this function,
but then somebody has to read it. With naiv the AI writes what the question says, a person can see that it is right, and the clever part is
done by rules that are tested against Python itself.

Because the obvious program is so short, naiv can also ask you about it:

```
$ naiv ask examples/orders.py charged_twice
charged_twice: How many pairs of orders look like the same order placed twice: same customer, same amount, at most five minutes apart?
    customer = [3, 5, 5], amount = [5, 5, 5], minute = [5, 4, 4]
        the answer is 1. Right?
    customer = [1, 2, 3, 1], amount = [6, 5, 5, 6], minute = [1, 1, 2, 6]
        the answer is 1. Right?
    If so, 8 of 8 programs that differ in one small thing are ruled out.
```

The second question is the one a reader would miss: do exactly five minutes count? It is found by changing the program in small ways (`<` to `<=`, `i` to
`i + 1`) and looking for the smallest input on which the change shows.

## How much faster?

It depends on the size of the data, because the algorithm changes. The same loops, on a 4-core cloud machine:

| Program | Items | Python | C, 1 thread | C, 4 threads | naiv | naiv against C, 1 thread |
|---|---|---|---|---|---|---|
| `charged_twice`, two loops | 1,000,000 | ~3 hours | ~46 s | ~12 s | **0.52 s** | 88 times |
| | 10,000,000 | ~14 days | ~77 minutes | ~20 minutes | **7.0 s** | 650 times |
| `inversions`, two loops | 1,000,000 | ~4 hours | ~28 s | ~7 s | **0.14 s** | 200 times |
| | 10,000,000 | ~18 days | ~47 minutes | ~12 minutes | **2.6 s** | 1,100 times |
| `longest_rise`, two loops | 1,000,000 | ~6 hours | ~27 s | - | **0.28 s** | 98 times |
| | 10,000,000 | ~23 days | ~45 minutes | - | **4.9 s** | 560 times |
| `cheapest_trip`, two loops | 1,000,000 | ~15 hours | ~63 s | - | **0.23 s** | 280 times |
| | 10,000,000 | ~61 days | ~104 minutes | - | **2.6 s** | 2,400 times |
| `rising_triples`, three loops | 100,000 | ~65 days | ~65 minutes | ~16 minutes | **0.01 s** | 310,000 times |
| | 1,000,000 | ~179 years | ~45 days | ~11 days | **0.27 s** | 15,000,000 times |

`~` marks times scaled up from a smaller run; times differ by up to a half from run to run. The C is `gcc -O3` with 32-bit numbers and AVX-512, by hand where the compiler finds no vectors,
so it is close to the best these loops can do. Reproduce with `python bench/bench.py`.

**This compares algorithms, not programming skill.** The right algorithm written directly in C++ beats naiv: the C++ in the study below is about 2.7 times as fast.
What naiv gives you is most of that speed without anyone having to write or read it.

## Is it right?

Whenever Python gives an answer, naiv gives the same one, or refuses the program with a line number and a reason. That is tested, not proved:

- `tests/fuzz.py` writes random programs of two kinds, those that naiv takes apart and those that people write, and compares naiv with Python on random data. The last
  long run tried **18,000 programs** on up to 12 inputs each. It refused one in seven and found no wrong answer.
- Random programs only find what their author thought of. So five rounds of independent testers (AI agents with one task: break it) wrote programs by hand and read the
  source. They found about 225 problems, many of them wrong answers without a message: a `break` before counting, a helper that sorts the list it is given, two threads at once.
  Each one is fixed or refused now, is a test in [tests](tests), and its shape is part of the random programs. Of 2,034 programs
  they wrote by hand, 1,740 agree with Python on every input, 288 are refused, and six meet the exceptions below or never end in Python itself.
- `naiv check yours.py` compares your own functions with Python.
- The plain loops start first, and nothing is built before they have taken as many steps as building it would. Whatever is computed ahead of time has a limit: if it takes
  much longer than they have, it stops, and they go on. So apart from handing over the data, a program should not get slower than it was, even where Python would
  have stopped early ([tests/test_effort.py](tests/test_effort.py)). And if something goes wrong on the fast path, the loops run as they are written.

Two exceptions. A whole number beyond 64 bits, or beyond 2^53 where it meets a float, is an error, not a wrong number. A sum of floats is added in another order, so its
last digits can differ, and a comparison with a limit can go the other way. If Python itself stops with an error, naiv may still give an answer. Where a program mixes types, a value can come back as an equal one of
another type: 2.0 for 2, or 1 for True.

## Can an AI write it?

I gave three current Claude models 24 new problems, twice: once as obvious programs for naiv, with nothing but its [one-page guide](src/naiv/guide.md), and once as fast C++. One
attempt each, no tools, no testing. Then every answer ran on 252 small inputs and on a million items.

| Model | naiv: right | refused | wrong | C++: right | wrong | Lines to read, naiv | Lines to read, C++ |
|---|---|---|---|---|---|---|---|
| small | 21 | 3 | 0 | 24 | 0 | 83 | 486 |
| medium | 22 | 2 | 0 | 24 | 0 | 94 | 475 |
| large | 24 | 0 | 0 | 24 | 0 | 82 | 781 |

So the models did not need naiv to be correct: all their C++ was right, and it was faster. The difference is what a person has to read, 259 lines against 1,742.
The five refused programs used ordinary Python that naiv did not know yet. It does now, so all 72 pass in the current version.
Problems, answers and grades are in [study](study).

## What it recognises

naiv looks at `sum`, `min`, `max`, `any`, `all`, loops that count or collect, and functions that call themselves. It moves everything about the inner item to one side,
and what is left decides the algorithm:

| In your program | What runs |
|---|---|
| `a[i] == a[j]`, `(a[i] + a[j]) % m == r` | groups, looked up directly |
| `a[j] < a[i]`, `abs(a[i] - a[j]) <= d` | sorting and running totals |
| two such conditions, or one and `j < i` | a sweep with a tree, or a wavelet matrix |
| `best(j) + (x[i] - x[j]) ** 2` | lines in a Li Chao tree |
| `sum(a[i:j])` inside another loop | differences of running sums |
| `a[j] * b[i - j]` | convolution by number-theoretic transform |
| three loops tied to the middle one | two independent questions for each middle item |
| `c[i + j] += a[i] * b[j]` | the same convolution, entry by entry |

`naiv check` shows what happened, and why a loop stayed a loop. In its costs, *n* is the length of any argument that varies:

```
$ naiv check examples/classics.py

best_streak: n^3 -> n
    running maximums along the list
    loop over i outermost
rising_triples: n^3 -> n log n
    ...
17 of 17 functions compiled; 985 answers compared with Python, 0 different
```

With `--json` an AI agent gets the same as data. `naiv c file.py function` prints the C that runs.

## Use it

```sh
pip install git+https://github.com/ggxxez/naiv     # needs clang or gcc; Linux and macOS

naiv guide                                        # the one page to give to a person or an AI
naiv check yours.py                               # compare with Python and see how the cost grows
naiv ask yours.py                                 # answer a few questions about what you meant
```

## Limits

- It reads the pure part of Python: numbers, texts, lists, comprehensions, collecting loops and functions. No dictionaries, classes, `while` or changing a list in place.
- Arithmetic across the two sides, such as `abs(a[i] - a[j]) <= d`, is only made fast for whole numbers. Floats can be compared, summed and grouped.
- With an infinity or a nan in the data, the loops run as they are written.
- Not everything gets faster. Closest pair in the plane, the knapsack problem and edit distance stay as they are written, and naiv says so.
- The first call compiles, which takes about a third of a second. For a few hundred items plain Python is just as good.
- It is new. The last round of testers still found mistakes, though in ever rarer programs, so there are more. Use `naiv check` on what matters.

## Earlier work

[Jikka](https://github.com/kmyk/Jikka) (2021) had this idea first: it turns restricted Python into C++ with a better complexity, for programming contests. Judging by its source, it
covers running sums, segment trees, convex hulls and matrix powers. naiv adds conditions on values, grouping, several loops at once, convolution, ordinary `for`
loops, calls from Python, and the comparison with Python. The theory behind the rewriting is known as functional aggregate queries (Abo Khamis, Ngo and Rudra) and
simplifying reductions (Gautam and Rajopadhye). The idea of asking people about small changes comes from mutation testing.

Built with Claude. MIT licence.
