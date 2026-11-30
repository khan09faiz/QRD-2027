---
description: Plan a change before writing code - assumptions, files, steps, verification - and wait for approval
---
Task: $ARGUMENTS

Do not edit any file yet.

1. Read only what the task needs (start from the module map in CLAUDE.md and `docs/architecture.md`,
   grep for symbols). Use the Explore agent only if more than ~5 files need sweeping.
2. Write a plan of at most 25 lines:
   - **Goal** in one sentence, and what "done" means as a check (test, invariant, table number).
   - **Assumptions / open questions.** Anything touching the maths or the paper's claims is a question for me.
   - **Files and functions** to change, and anything that must *not* change.
   - **Steps** in order, each small enough to verify.
   - **Tests** to add or adjust in `tests/`.
   - **Cache impact:** does `CACHE_VERSION` need a bump? Does a full re-run follow?
3. Stop and wait for my go-ahead.
