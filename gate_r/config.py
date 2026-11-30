"""
Configuration for Gate-R Backtest Pipeline
==========================================
Disagreement-Gated Portfolio Blending with Bootstrap Self-Disagreement
"""

import numpy as np

# ── Universes ──────────────────────────────────────────────────────────
UNIVERSES = ["nifty50", "nifty100"]

# ── Sample Period ──────────────────────────────────────────────────────
DATA_START = "2005-01-01"       # Raw data fetch start
DATA_END   = "2026-09-30"       # Raw data fetch end
WINDOW     = 252                # Estimation window (trading days)
# First rebalancing ≈ Jan 2006 (first month-end with 252 days available)
# Gate-P needs 36 months of D history → its evaluation starts ≈ Jan 2009
# Gate-R needs NO history → evaluation starts at first rebalancing

# ── Optimisers ─────────────────────────────────────────────────────────
OPTIMISERS = [
    "MinVar",         # Long-only minimum variance (sample covariance)
    "MaxSharpe",      # Long-only max Sharpe (tangency)
    "HRP",            # Hierarchical Risk Parity
    "InvVol",         # Inverse volatility
    "LW_MinVar",      # Minimum variance with Ledoit-Wolf covariance
]

# ── Benchmarks (naive portfolios) ──────────────────────────────────────
BENCHMARKS = ["EW", "ERC"]      # Equal weight, Equal Risk Contribution

# ── Gate-R Parameters (bootstrap) ──────────────────────────────────────
B_RESAMPLES     = 200           # Number of stationary bootstrap resamples
MEAN_BLOCK_LEN  = 20            # Mean block length for stationary bootstrap
BOOTSTRAP_SEED  = 42            # Reproducibility

# ── Gate-P Parameters (old percentile gate, kept as comparison) ────────
GATE_P_DELTA_MAX = 0.6
GATE_P_H         = 36           # Lookback months for percentile

# ── Combining Rules to Evaluate ────────────────────────────────────────
# For each (optimiser, benchmark) pair:
#   1. Optimised alone (δ=1)
#   2. Naive alone (δ=0)
#   3. Fixed blend (δ=0.5)
#   4. Matched-average blend (δ = mean of Gate-R δ_t, hindsight)
#   5. Gate-R (ratio rule)
#   6. Gate-P (raw percentile, comparison)

# ── Transaction Costs (Indian equity) ─────────────────────────────────
# Applied per side on traded value
STT_BUY      = 0.001            # 0.1% Securities Transaction Tax (buy)
STT_SELL      = 0.001            # 0.1% STT (sell, delivery)
STAMP_DUTY    = 0.00015          # 0.015% (uniform since July 2020)
BROKERAGE     = 0.0003           # 0.03% discount brokerage
COST_BUY      = STT_BUY + STAMP_DUTY + BROKERAGE   # 0.145%
COST_SELL     = STT_SELL + BROKERAGE                 # 0.13%

# ── Risk-Free Rate ─────────────────────────────────────────────────────
RF_ANNUAL     = 0.065            # 6.5% annual (91-day T-bill proxy)
RF_DAILY      = (1 + RF_ANNUAL) ** (1/252) - 1
RF_MONTHLY    = (1 + RF_ANNUAL) ** (1/12) - 1

# ── Performance Metrics ────────────────────────────────────────────────
ANNUALISE_FACTOR = 12            # Monthly → annual
BOOTSTRAP_CI_REPS = 10_000       # For confidence intervals
CI_BLOCK_LEN  = 12               # Months

# ── Sub-periods for analysis ───────────────────────────────────────────
SUBPERIODS = {
    "GFC":       ("2008-01", "2009-12"),
    "Recovery":  ("2010-01", "2013-12"),
    "Calm":      ("2014-01", "2019-12"),
    "Mixed":     ("2020-01", "2026-09"),
}

# ── Robustness Variants ───────────────────────────────────────────────
ROBUSTNESS = {
    "B_variants":          [100, 200, 500],
    "block_len_variants":  [10, 20, 40],
    "window_variants":     [126, 252],     # 6-month vs 1-year
    "smoothing_alpha":     [1.0, 0.5],     # 1.0 = no smoothing
}

# ── Output Paths ───────────────────────────────────────────────────────
RESULTS_DIR  = "results"
FIGURES_DIR  = "figures"
