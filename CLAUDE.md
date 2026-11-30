# QRD-2027 — Disagreement-gated portfolio blending (Nifty 50 / Nifty 100)

Research backtest for the paper *Disagreement-Gated Portfolio Blending*. It blends an optimised
("aggressive") portfolio with a naive ("robust") one and tests whether disagreement between them
tells us how much to trust the optimiser.

## Commands
```bash
pip install -r requirements.txt
python -m pytest -q                 # fast unit tests (synthetic data, no network)
python run_backtest.py              # full pipeline: data -> backtest -> robustness -> tables -> figures
QRD_UNIVERSE=nifty100 python run_backtest.py   # Nifty 100; outputs in results/nifty100/, figures/nifty100/
python generate_tables.py           # rebuild tables from results/backtest_results.pkl
python generate_figures.py          # rebuild figures from the same pickle
```
First full run downloads prices from Yahoo into `data/` (git-ignored) and caches weights in
`data/weights_cache.pkl`. Bootstrap weights are cached separately. Delete a cache only when its inputs change.

## Module map (read only what the task needs)
- `config.py` — every constant: dates, windows, costs, gate settings, labels. **Single source of truth.**
- `data_loader.py` — Yahoo download, splicing renamed tickers, stale-price cleaning, returns.
- `strategies.py` — `fn(returns_df, cov) -> weights`; 5 aggressive and 2 robust rules; long-only.
- `disagreement_gate.py` — distances, percentile gate (Gate-P), bootstrap self-disagreement, ratio gate (Gate-R). Pure numpy.
- `backtest.py` — `Backtest`: monthly weights, bootstrap cache, blending, drift-aware simulation with costs.
- `robustness.py` — sensitivity grids, alternative distances, volatility-proxy tests, analytical (BPS) check.
- `metrics.py` — performance metrics, Ledoit–Wolf Sharpe test, deflated Sharpe ratio.
- `generate_tables.py`, `generate_figures.py` — outputs to `results/` and `figures/`.
- `montecarlo.py` — paper §4 simulation (known truth, S1–S3); run alone: `python montecarlo.py`.
- `tests/` — math invariants of the gate; run before every commit.

Data flow: `data_loader` → `Backtest(prices, pairs)` → `run_full()` → `robustness.*` → pickle → tables, figures.

## Core maths (keep code and paper consistent)
- δ is **always the weight on the aggressive portfolio**: `w = δ·w_A + (1-δ)·w_R`.
- Active bet `d = w_A - w_R`. Metric matrix `M` = Ledoit-Wolf covariance of the window.
- Cross-disagreement `D² = d'Md` (ex-ante tracking error², *not* Mahalanobis).
- Self-disagreement `V` = mean over bootstrap resamples of `(d_b - mean(d_b))' M (d_b - mean(d_b))`.
- Gate-R (main rule): `δ = max(0, 1 - V/D²)`. Gate-P (old rule, kept as benchmark): `δ = δ_max·(1 - pct_rank(D))`.
- Invariants tested in `tests/`: E[D²] = signal + V; scaling returns by s leaves weights and δ unchanged.

## Rules
- **No look-ahead.** Anything used at rebalance date t uses data dated ≤ t only.
- Weights: finite, ≥ 0 (long-only rules), sum to 1 within 1e-6. Fall back to 1/N and log it, never crash the run.
- Put new constants in `config.py`. No magic numbers in modules.
- Keep functions short and pure where possible. Prefer numpy over pandas inside hot loops.
- Add no dependency without a clear need. Never add network calls outside `data_loader.py`.
- Never edit `results/` or `figures/` by hand; regenerate them.
- Never load pickles from outside this repo's own `data/` and `results/`.
- Change behaviour → add or adjust a test in `tests/`.

## Coding principles
- **Think before coding.** State assumptions and the plan in one or two lines. If the request is
  ambiguous or touches the maths, ask instead of guessing.
- **Simplicity first.** Write the minimum code that solves the task. No speculative options,
  abstractions or config knobs nobody asked for.
- **Surgical changes.** Touch only the lines the task needs. Don't refactor, rename or "clean up"
  neighbouring code. Mention anything else you notice instead of fixing it.
- **Goal-driven.** Define "done" as a check (a test, an invariant, a number in a table), then
  loop until it passes. Report failures with the actual output, not a summary.

## Where to look next (load on demand, not up front)
- `docs/architecture.md`: module graph, data flow, monthly gate step, cache keys.
- `docs/research-protocol.md`: invariants, adding a strategy or gate, changing reported numbers.
- `docs/workflow.md`: explore → plan → implement → verify → review → PR.
- `docs/assistant-setup.md`: commands (`/plan`, `/check`, `/backtest-quick`, `/review`, `/new-strategy`,
  `/paper-sync`), subagents (`quant-reviewer`, `paper-consistency`, `lit-scout`), hooks.
- Delegate to a subagent only for wide sweeps or independent review; otherwise work directly.

## Working style (save context and tokens)
- Start from the module map; `grep` for symbols instead of reading whole files.
- Do not print or read large CSVs or DataFrames; use `.head()`, `.shape` or summary statistics.
- Do not open PNG/PDF figures unless asked to check a plot.
- For a slow full run, smoke-test with `/backtest-quick` first, then the full run in the background,
  logging to a file read with `grep` (it prints thousands of SciPy warnings).
- Make the smallest diff that solves the task; do not reformat untouched code.

## Git and GitHub
- Branch from `main`: `feature/<topic>` or `fix/<topic>`. Never push to `main` directly.
- Commit messages: imperative, short subject, body explaining *why*.
- **Commits, PR titles and bodies, code comments, the paper and research docs must not mention any AI tool or assistant, and must not carry co-author or "generated with" trailers.** The only exception is the assistant configuration itself (`CLAUDE.md`, `.claude/`, `docs/assistant-setup.md`).
- `CLAUDE.md` and `.claude/` are tracked. Personal overrides go in `CLAUDE.local.md` and `.claude/settings.local.json` (untracked).
- PRs go to Shivangi for review and merge. List open questions for her in the PR body.
