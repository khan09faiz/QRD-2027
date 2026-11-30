"""Global configuration for the disagreement-gated portfolio blending study (Nifty 50)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(exist_ok=True)

PRICES_CACHE = DATA_DIR / "nifty50_prices.parquet"
INDEX_CACHE = DATA_DIR / "nifty50_index.parquet"
VIX_CACHE = DATA_DIR / "india_vix.parquet"
WEIGHTS_CACHE = DATA_DIR / "weights_cache.pkl"
BOOT_CACHE = DATA_DIR / "bootstrap_cache.pkl"
RESULTS_PICKLE = RESULTS_DIR / "backtest_results.pkl"
MC_RESULTS_PICKLE = RESULTS_DIR / "montecarlo_results.pkl"

# ---------------------------------------------------------------------------
# Universe: current Nifty 50 constituents (yfinance ".NS" suffix).
# NOTE: using *current* constituents over the full history introduces
# survivorship bias; this is a known limitation of the design.
# ---------------------------------------------------------------------------
NIFTY50_TICKERS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS",
    "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HINDALCO.NS",
    "HINDUNILVR.NS", "ICICIBANK.NS", "INDIGO.NS", "INFY.NS", "ITC.NS",
    "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS", "M&M.NS",
    "MARUTI.NS", "MAXHEALTH.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SHRIRAMFIN.NS", "SBIN.NS",
    "SUNPHARMA.NS", "TATACONSUM.NS", "TMPV.NS", "TATASTEEL.NS", "TCS.NS",
    "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS",
]
assert len(NIFTY50_TICKERS) == 50

# Older Yahoo symbols used to back-fill history for renamed/demerged names.
TICKER_ALIASES = {
    "TMPV.NS": ["TATAMOTORS.NS"],
    "ETERNAL.NS": ["ZOMATO.NS"],
}
INDEX_TICKER = "^NSEI"
VIX_TICKER = "^INDIAVIX"      # India VIX, for H3 (paper §5.3)

# ---------------------------------------------------------------------------
# Sample / estimation
# ---------------------------------------------------------------------------
START_DATE = "2005-01-01"
END_DATE = "2026-09-30"
OOS_START = START_DATE  # §5.2: evaluation starts at the first month-end with a full COV_WINDOW;
                        # Backtest enforces the full window, so this only bounds it from below

COV_WINDOW = 252        # trading days
REBAL_FREQ = "M"        # monthly (month-end trading day)
MIN_OBS = 126           # minimum valid daily returns in window for eligibility
FFILL_LIMIT = 5         # forward-fill prices up to 5 days
STALE_RUN = 10          # >= this many identical consecutive closes => stale data, blanked
MAX_ABS_DAILY_RET = 0.40  # |r| above this treated as a data error (set to 0)

# ---------------------------------------------------------------------------
# Gate-R (main rule): bootstrap self-disagreement
# ---------------------------------------------------------------------------
BOOT_B = 200            # bootstrap resamples per rebalance date (§5.4)
BOOT_BLOCK = 20         # mean block length (days) of the stationary bootstrap
BOOT_SEED = 2027
N_JOBS = None           # worker processes for the bootstrap (None = all cores)

# ---------------------------------------------------------------------------
# Gate-P (benchmark): percentile of raw disagreement
# ---------------------------------------------------------------------------
DELTA_MAX = 0.6
LOOKBACK_H = 36         # months of D history for percentile rank
STATIC_DELTA = 0.5      # fixed 50/50 blend

DELTA_MAX_GRID = [0.4, 0.5, 0.6, 0.7, 0.8]
LOOKBACK_GRID = [12, 24, 36, 48, 60]

# ---------------------------------------------------------------------------
# Costs and risk-free
# ---------------------------------------------------------------------------
STT = 0.001             # 0.1% each side (delivery)
STAMP_DUTY_BUY = 0.00015
BROKERAGE = 0.0003      # per side
TC_ROUNDTRIP = 2 * STT + STAMP_DUTY_BUY + 2 * BROKERAGE   # = 0.275%

RF_ANNUAL = 0.065
RF_MONTHLY = (1 + RF_ANNUAL) ** (1 / 12) - 1
RF_DAILY = (1 + RF_ANNUAL) ** (1 / 252) - 1

# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
SUBPERIODS = {
    "2008-2009": ("2008-01-01", "2009-12-31"),
    "2014-2019": ("2014-01-01", "2019-12-31"),
    "2020-2026": ("2020-01-01", "2026-09-30"),
}
HIGH_VOL_THRESHOLD = 0.25  # annualised 21-day vol for shading in Figure 1
# Matched = constant δ equal to Gate-R's mean δ (hindsight diagnostic, not investable).
VARIANTS = ["Aggressive", "Robust", "Static", "Gate-P", "Gate-R", "Matched"]
MAIN_VARIANT = "Gate-R"
PRIMARY_PAIR = "MinVar vs EW"

STRATEGY_LABELS = {
    "min_variance": "MinVar",
    "max_sharpe": "MaxSharpe",
    "hrp": "HRP",
    "inverse_vol": "InvVol",
    "ledoit_wolf_minvar": "LW-MinVar",
    "equal_weight": "EW",
    "erc": "ERC",
}

CACHE_VERSION = "v3"

# ---------------------------------------------------------------------------
# Monte Carlo (paper Section 4, Appendix C): unconstrained GMV vs 1/N
# ---------------------------------------------------------------------------
MC_T = COV_WINDOW                 # window length; c = N / MC_T
MC_N_GRID = [25, 50, 100, 150]    # c ≈ 0.10, 0.20, 0.40, 0.60
MC_SCENARIOS = ["S1", "S2", "S3"] # static / changing signal / changing volatility
MC_PATHS = 5                      # independent paths per scenario and N
MC_MONTHS = 200                   # windows per path (one full sine cycle in S2, S3)
MC_STATES = 9                     # sine wave discretised to this many parameter states
MC_TRUTH_REPS = 5000              # fresh windows per state for the true d̄, S, V
MC_BOOT_B = BOOT_B
MC_SEED = 2027
MC_S2_DISPERSION = (0.5, 1.5)     # S2: β dispersion multiplier range (total variance held fixed)
MC_S3_SCALE = (0.5, 2.0)          # S3: return-scale multiplier range
MC_MIN_IDIO_SHARE = 0.05          # S2 floor: idiosyncratic variance ≥ this share of total
