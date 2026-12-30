# The study

**Question.** Can an AI that has never seen naiv write correct programs for it from one page, and how does that compare with asking it for fast code directly?

**Set-up.** [tasks.py](tasks.py) holds 24 problems, written for this study so that nobody could have learned the answers by heart, though many resemble known ones. Three current Claude
models, a small, a medium and a large one, got all 24 at once, twice:

- *naiv*: the text of the [guide](../src/naiv/guide.md) as it was then, the signatures in Python, and "correctness counts first; naiv takes care of the speed".
- *C++*: the same texts, the signatures in C++17, and "each function will also be called with lists of 1,000,000 items and should finish within about a second".

One attempt each, with no tools and no testing. The answers are in [answers.json](answers.json), unchanged.

**Grading.** [grade.py](grade.py) runs each answer on 252 small random inputs and compares it with the obvious solution in Python, then on a million items, where the reference is the same obvious
solution compiled by naiv. That the C++ answers agree with it there is also a test of naiv.

**Results.** [results_first.json](results_first.json) was graded with naiv as it was when the answers were written: 67 of 72 naiv programs right, 5 refused, none wrong; all 72 C++ programs right. The five
used `t[0] = x`, a table filled with `min(... for ...)`, or a `range` kept in a variable. naiv learned those afterwards, and [results.json](results.json) is graded with that version: all 144 right.

**What it does not show.** The problems are ones that naiv can speed up, because it was developed alongside them. All models come from one company. Each wrote everything once, so small differences mean nothing.

Run it again with `python study/grade.py study/answers.json` (about five minutes; needs g++).
