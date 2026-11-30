---
description: Run the unit tests and the gate invariants before a commit
---
Run the fast checks for this repo and report the result.

1. Run `python -m pytest -q`.
2. If anything fails, show the failing test names and the assertion output (not the whole log),
   find the cause, and propose the smallest fix. Don't edit files until I confirm.
3. If everything passes, also run `git status --short` and `git diff --stat` and tell me
   whether the changed files have matching test changes in `tests/` (CLAUDE.md rule:
   a behaviour change needs a test).

$ARGUMENTS
