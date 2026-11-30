# Gate-R empirical backtest — run notes

Independent cross-check of the main pipeline in the repository root. It was built
separately from a code archive (Nifty 50 + Nifty 100, B = 200, sample from 2006) and
agrees with the root pipeline on mean Gate-R δ by pair to about two decimals. The
paper's numbers come from the root pipeline; this folder exists to replicate them.

Run: `PYTHONPATH=. python run_all.py --mode backtest` (≈5 min on 8 cores; set
`OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` to avoid BLAS oversubscription).
Rebuild tables/figures from saved results without re-running:
`PYTHONPATH=. python run_all.py --mode tables`.

Sample: monthly rebalancing Jan-2006 → Sep-2026, 248 evaluation months,
B = 200, block length 20, window 252. Universe size 41→50 (Nifty 50, mean 47.3)
and 71→100 (Nifty 100, mean 90.0). India VIX regressions use Mar-2008 onward.

## Changes vs. the original archive (see the first `gate_r/` commit for the code as received)

### Data (`data_loader.py`)
- Ticker renames on Yahoo: `TATAMOTORS`→`TMPV` (carries pre-demerger history),
  `LTIM`→`LTM`, `MCDOWELL-N`→`UNITDSPR`. All 100 tickers now download.
- Removed the ">20% missing → drop" rule (it dropped 14 post-2005 listings,
  e.g. COALINDIA, SBILIFE, HDFCLIFE). Stocks enter once they have a full window.
- `clean_returns`: Yahoo errors removed (35 returns, all logged at run time):
  a market-wide bad print on 2005-07-28 (spike-and-revert, up to ×109) and
  unadjusted splits/bonuses/demergers (e.g. BAJAJFINSV 2008 −93%, NESTLEIND 2010
  −76%, TMPV 2025 −40%, VEDL 2026 −65%). Rule: spike-revert pairs with |r|>30%
  neutralised; remaining moves < −35% or |r| > 75% set to 0.
- India VIX loader (`^INDIAVIX`).

### Engine (`backtest.py`)
- **Bug fix — weight/ticker misalignment.** The original estimation window
  dropped any ticker with a NaN anywhere in its *full* history, while weights
  were mapped back onto the full ticker list, so weights landed on the wrong stocks.
- **Stale-price filter.** Tickers with >10% zero-return days in the window are
  excluded (NESTLEIND 2005–10 is flat on Yahoo; it otherwise dominated D²).
- Turnover/costs computed against the drifted previous portfolio aligned by
  ticker (original reset to 1/N when membership changed). First month costed from cash.
- Matched-average constant blend added (H6).
- Bootstraps shared across pairs per date (same seeds as the original, so
  identical resamples), dates in parallel; non-finite bootstrap weights fall back.

### Solvers (`strategies.py`)
- MinVar / LW-MinVar / MaxSharpe solved exactly via NNLS
  (min_{y≥0} y'Σy − 2b'y, w = y/Σy; b = 1 or μ). Verified against the original
  SLSQP: same objective to 6 s.f., L1 weight difference ≤ 0.001, ~100–500× faster.
- ERC via Spinu's convex formulation (Newton). The original SLSQP did not
  converge to equal risk contributions (RC dispersion 0.04–0.11; in 2008 it
  fell back to a different portfolio). New solver reaches RC dispersion ~1e-11.

### Tables (`run_all.py`, `metrics.py`)
- Vol-proxy table (H3) now regresses δ_R, δ_P and D = √D² on 21-day realised
  vol of the EW universe and India VIX (alone and jointly), Newey-West(6) t-stats.
  The original regressed δ on √D², which does not test H3.
- Deflated Sharpe ratio added to the main table and corrected: the archive
  formula omitted the √V[SR_trials] scaling (hurdle ≈ 2.2 annualised ⇒ DSR ≡ 0).
- Matched-avg rule added to all tables; raw monthly returns and gate series
  saved (`monthly_returns_net_*.csv`, `gate_series_*.csv`, `backtest_raw_*.pkl`).

## Caveats to state in the paper
- Universe = current (late-2026) constituents back-filled → survivorship bias.
- Constant 6.5% risk-free rate.
- Gate-P uses its default δ = 0.3 for the first 36 months (no history yet).
- The "Ledoit-Wolf" Sharpe test is a block-bootstrap SE on the SR difference,
  not the full studentised-bootstrap procedure of Ledoit & Wolf (2008).
- The matched-average blend uses hindsight (full-sample mean δ_R).
