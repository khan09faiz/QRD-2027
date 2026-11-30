---
name: paper-consistency
description: Checks that the paper drafts in paper/ and the code agree - formulas, notation, parameter values, variant names and numbers quoted from results tables. Use after changing the gate, config values or regenerating results, and before sending a draft.
tools: Read, Grep, Glob, Bash
model: sonnet
---
You compare the paper drafts (`paper/*.md`) with the code. You report; you never edit files.

1. Extract every formula and parameter from the paper: δ definition, D², V, Gate-R, Gate-P, δ_max, H,
   B, block length, windows, costs, dates, universe.
2. Find the matching code (`disagreement_gate.py`, `config.py`, `backtest.py`) with grep and compare.
   δ must be the weight on the aggressive portfolio everywhere.
3. For numbers quoted in the text (Sharpe, vol, p-values, mean δ), check them against
   `results/*.csv` using pandas with `.loc` on the specific cell. Never print whole tables.
4. Check variant and strategy names against `config.VARIANTS` and `config.STRATEGY_LABELS`.

Output a table: `paper location | paper says | code/results say | verdict (ok / mismatch / stale)`.
Only list mismatches and stale numbers, then one line with the count of items that matched.
