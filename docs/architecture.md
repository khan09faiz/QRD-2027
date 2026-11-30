# Architecture

Research backtest for *Disagreement-Gated Portfolio Blending* on the Nifty 50 and Nifty 100 (set `QRD_UNIVERSE=nifty100`; outputs and caches go to `nifty100/` sub-folders).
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

    tests[tests/] --> gate
    tests --> st
    tests --> mc

    mc[montecarlo.py<br/>paper §4] --> gate
    mc -.-> dl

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

1. Estimation window → returns `R` (first date: first month-end with a full 252-day window, paper §5.2).
   Ledoit–Wolf covariance `M` is the metric; the sample covariance `S` feeds the optimisers (§5.4).
2. `w_A = aggressive(R, S)`, `w_R = robust(R, S)` (`strategies.py`; LW-MinVar fits its own LW). Weights are cached.
3. Active bet `d = w_A − w_R`; cross-disagreement `D² = d'Md`.
4. Bootstrap the window B times and recompute `d_b`, giving self-disagreement
   `V = mean (d_b − d̄)' M (d_b − d̄)`. Results are cached.
5. Gate:
   - **Gate-R** (main): `δ = max(0, 1 − V/D²)`
   - **Gate-P** (benchmark): `δ = δ_max·(1 − p)`, p = share of the last H months with D below today's.
     Undefined until H past values exist, so every comparison with Gate-P uses the common period (§5.2)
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
| `montecarlo.py` | Paper §4: simulated factor-model returns with known truth; Tables A–C. Run on its own with `python montecarlo.py` |

## Monte Carlo (`montecarlo.py`)

Independent of the backtest. It only reads the price cache once to calibrate a one-factor model.

1. **Calibrate** β_i, σ_ε,i, μ_f, σ_f on the full sample. This sets the design only and is never used to trade.
2. For each scenario (S1 static, S2 β dispersion moves at fixed total variance, S3 volatility scale
   moves) and each N in `MC_N_GRID`, draw N stocks and build a path of `MC_MONTHS` windows whose
   parameters follow one sine cycle, discretised to `MC_STATES` levels.
3. **Truth** per level: d̄, S, V and δ* = S/(S+V) from `MC_TRUTH_REPS` fresh windows.
4. **Each window:** Gate-R (bootstrap, LW metric), Gate-P (percentile of past D²), static, both
   standalone strategies and the oracle, each scored by L(δ) = ‖δ·d̂ − d̄‖²_Σ.
5. **Output:** `results/tableA_mc_v_accuracy.csv`, `tableB_mc_loss.csv`, `tableC_mc_gate_response.csv`,
   and every window in `results/montecarlo_results.pkl` (git-ignored).

Cells run in parallel processes with single-threaded BLAS. Multithreaded BLAS is about 70× slower for these small solves.

## Caches

| File | Invalidated by |
|---|---|
| `data/weights_cache.pkl` | Prices, dates, windows, strategy set, `CACHE_VERSION` |
| `data/bootstrap_cache.pkl` | The above plus `BOOT_B`, `BOOT_BLOCK`, `BOOT_SEED` |

Bump `CACHE_VERSION` in `config.py` whenever a strategy or the gate maths changes.
