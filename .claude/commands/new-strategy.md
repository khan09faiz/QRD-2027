---
description: Add a new aggressive or robust weighting rule end to end (function, registration, label, test)
---
New strategy: $ARGUMENTS

Follow `docs/research-protocol.md` § "Adding a strategy". In short:

1. In `strategies.py`, write `def <name>(returns: pd.DataFrame, cov_matrix: np.ndarray) -> np.ndarray`.
   Long-only, use `_clean` / `_valid`, and on failure return `_fallback("<name>", n, reason)`. Never raise.
2. Append it to `AGGRESSIVE` or `ROBUST` at the bottom of `strategies.py`.
3. Add its label to `STRATEGY_LABELS` in `config.py`, and any parameter as a named constant there.
4. Add it to the parametrised scale-invariance test in `tests/test_gate.py`, and add a test for weights
   being finite, ≥ 0 and summing to 1 on the synthetic factor covariance.
5. Bump `CACHE_VERSION` in `config.py`, because the strategy set changes the weights cache.
6. Run `/check`, then `/backtest-quick`. Report how many pairs were added and the new pair's Gate-R
   line, and remind me that the deflated-Sharpe trial count grows.

Show me the plan (steps 1-4 as a diff summary) before writing code.
