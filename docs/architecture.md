# Architecture

Research backtest for *Disagreement-Gated Portfolio Blending* on the Nifty 50.
Each month it blends an optimised ("aggressive") portfolio with a naive ("robust") one,
`w = δ·w_A + (1-δ)·w_R`, and sets δ from how much the two portfolios disagree.

## Module dependency graph

Arrows point from a module to the modules it imports. Built from the actual `import` statements.

```mermaid
graph TD
    run[run_backtest.py<br/>entry point] --> bt[backtest.py<br/>Backtest]
    run --> rob[robustness.py]
    run --> dl[data_loader.py]
    run --> st[strategies.py]
    run --> tab[generate_tables.py]
    run --> fig[generate_figures.py]

    bt --> dl
    bt --> gate[disagreement_gate.py<br/>pure numpy]
    bt --> st

    rob --> dl
    rob --> gate
    rob --> met[metrics.py]

    tab --> met
    fig --> met

    tests[tests/test_gate.py] --> gate
    tests --> st

    cfg[(config.py<br/>all constants)]
    dl -.-> cfg
    bt -.-> cfg
    st -.-> cfg
    rob -.-> cfg
    met -.-> cfg
    tab -.-> cfg
    fig -.-> cfg
    run -.-> cfg
```

`disagreement_gate.py` has no project imports. Keep it that way so the gate maths stays testable in isolation.

## Data flow

```mermaid
flowchart LR
    Y[(Yahoo Finance)] --> DL[data_loader<br/>download, splice tickers,<br/>clean stale prices]
    DL --> P[(data/*.parquet)]
    P --> B[Backtest.run_full]
    B --> W[(data/weights_cache.pkl)]
    B --> BC[(data/bootstrap_cache.pkl)]
    B --> R[robustness.*]
    R --> PK[(results/backtest_results.pkl)]
    PK --> T[generate_tables → results/]
    PK --> F[generate_figures → figures/]
```

## Monthly step inside `Backtest`

For each rebalance date *t*, using only data dated ≤ *t*:

1. Estimation window → returns `R`, Ledoit–Wolf covariance `M`.
2. `w_A = aggressive(R, M)`, `w_R = robust(R, M)` (`strategies.py`). Weights are cached.
3. Active bet `d = w_A − w_R`; cross-disagreement `D² = d'Md`.
4. Bootstrap the window B times and recompute `d_b`, giving self-disagreement
   `V = mean (d_b − d̄)' M (d_b − d̄)`. Results are cached.
5. Gate:
   - **Gate-R** (main): `δ = max(0, 1 − V/D²)`
   - **Gate-P** (benchmark): `δ = δ_max·(1 − pct_rank(D))` over the last H months
6. Blend, then simulate drift-aware holding returns over the month with transaction costs.

## Modules

| Module | Role |
|---|---|
| `config.py` | Every constant: dates, windows, costs, gate settings, labels, paths |
| `data_loader.py` | The only module allowed to make network calls |
| `strategies.py` | `fn(returns_df, cov) -> weights`; `AGGRESSIVE` (5) and `ROBUST` (2) lists |
| `disagreement_gate.py` | Distances, Gate-P, bootstrap self-disagreement, Gate-R |
| `backtest.py` | `Backtest`: weights, caches, blending, simulation |
| `robustness.py` | δ_max/lookback grids, alternative distances, vol-proxy test, analytical (BPS) check |
| `metrics.py` | Sharpe, vol, Ledoit–Wolf Sharpe-difference test, deflated Sharpe |
| `generate_tables.py` / `generate_figures.py` | Read the results pickle and write `results/` and `figures/` |

## Caches

| File | Invalidated by |
|---|---|
| `data/weights_cache.pkl` | Prices, dates, windows, strategy set, `CACHE_VERSION` |
| `data/bootstrap_cache.pkl` | The above plus `BOOT_B`, `BOOT_BLOCK`, `BOOT_SEED` |

Bump `CACHE_VERSION` in `config.py` whenever a strategy or the gate maths changes.
