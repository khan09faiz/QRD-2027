---
description: Pre-PR review - run tests, then the quant-reviewer agent on the branch diff
---
1. Run `python -m pytest -q`. If it fails, stop and report the failures.
2. Run the `quant-reviewer` subagent on the current branch diff against `main`.
3. If the diff touches `disagreement_gate.py`, `config.py` or the gate parts of `backtest.py`, and
   `paper/` exists, also run the `paper-consistency` subagent.
4. Merge both reports into one list ordered by severity. Don't fix anything until I say which items to fix.

$ARGUMENTS
