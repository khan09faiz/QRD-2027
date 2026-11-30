"""
Data Loader for Nifty 50 / Nifty 100
======================================
Downloads adjusted daily prices from Yahoo Finance via yfinance.
Handles missing data, survivorship, and index membership.
"""

import pandas as pd
import numpy as np
import os
from config import DATA_START, DATA_END, RESULTS_DIR, WINDOW


# ═══════════════════════════════════════════════════════════════════════
# NIFTY 50 CONSTITUENTS (as of late 2026, used as the full universe)
# In production: use point-in-time membership from NSE press releases
# ═══════════════════════════════════════════════════════════════════════

NIFTY50_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "BAJFINANCE.NS", "ASIANPAINT.NS", "MARUTI.NS",
    "HCLTECH.NS", "SUNPHARMA.NS", "TITAN.NS", "NTPC.NS", "TMPV.NS",
    "ULTRACEMCO.NS", "ONGC.NS", "WIPRO.NS", "POWERGRID.NS", "M&M.NS",
    "JSWSTEEL.NS", "ADANIENT.NS", "ADANIPORTS.NS", "TATASTEEL.NS", "INDUSINDBK.NS",
    "COALINDIA.NS", "NESTLEIND.NS", "BAJAJFINSV.NS", "GRASIM.NS", "TECHM.NS",
    "APOLLOHOSP.NS", "CIPLA.NS", "DRREDDY.NS", "BPCL.NS", "HEROMOTOCO.NS",
    "TATACONSUM.NS", "DIVISLAB.NS", "EICHERMOT.NS", "SBILIFE.NS", "BRITANNIA.NS",
    "HDFCLIFE.NS", "BAJAJ-AUTO.NS", "HINDALCO.NS", "LTM.NS", "SHRIRAMFIN.NS",
]

# Additional Nifty Next 50 tickers (for Nifty 100)
NIFTY_NEXT50_TICKERS = [
    "BANKBARODA.NS", "IOC.NS", "DABUR.NS", "GODREJCP.NS", "HAVELLS.NS",
    "PIDILITIND.NS", "AMBUJACEM.NS", "DLF.NS", "SIEMENS.NS", "ABB.NS",
    "TRENT.NS", "INDIGO.NS", "VEDL.NS", "GAIL.NS", "PFC.NS",
    "RECLTD.NS", "CHOLAFIN.NS", "MARICO.NS", "BERGEPAINT.NS", "TATAPOWER.NS",
    "CANBK.NS", "BHEL.NS", "UNITDSPR.NS", "SAIL.NS", "JUBLFOOD.NS",
    "TORNTPHARM.NS", "MOTHERSON.NS", "ZYDUSLIFE.NS", "NMDC.NS", "IRCTC.NS",
    "HAL.NS", "MAXHEALTH.NS", "PERSISTENT.NS", "POLYCAB.NS", "PIIND.NS",
    "PAGEIND.NS", "AUROPHARMA.NS", "MPHASIS.NS", "ACC.NS", "PNB.NS",
    "IDFCFIRSTB.NS", "NAUKRI.NS", "LICI.NS", "LODHA.NS", "OFSS.NS",
    "CUMMINSIND.NS", "CONCOR.NS", "LUPIN.NS", "COFORGE.NS", "INDIANB.NS",
]


def download_prices(tickers: list, start: str = DATA_START,
                     end: str = DATA_END, cache_file: str = None) -> pd.DataFrame:
    """
    Download adjusted daily close prices from Yahoo Finance.

    Parameters
    ----------
    tickers : list of str
        Yahoo Finance ticker symbols.
    start, end : str
        Date range.
    cache_file : str, optional
        Path to cache the data as CSV.

    Returns
    -------
    prices : DataFrame
        Daily adjusted close prices, columns = tickers.
    """
    if cache_file and os.path.exists(cache_file):
        print(f"  Loading cached prices from {cache_file}")
        prices = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        return prices

    import yfinance as yf

    print(f"  Downloading {len(tickers)} tickers from {start} to {end}...")

    # Download in batches to avoid timeouts
    batch_size = 25
    all_prices = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i+batch_size]
        print(f"    Batch {i//batch_size + 1}: {len(batch)} tickers...")

        try:
            data = yf.download(batch, start=start, end=end,
                              auto_adjust=True, progress=False)
            if isinstance(data.columns, pd.MultiIndex):
                prices_batch = data['Close']
            else:
                prices_batch = data
            all_prices.append(prices_batch)
        except Exception as e:
            print(f"    WARNING: Failed to download batch: {e}")

    if not all_prices:
        raise RuntimeError("No data downloaded")

    prices = pd.concat(all_prices, axis=1)

    # Clean column names (remove .NS suffix for display)
    # Actually keep them for consistency

    # Keep any ticker with enough history for at least one estimation
    # window (WINDOW days) plus one month. Late listings enter the universe
    # once they have a full window (handled in BacktestEngine._get_universe),
    # which is closer to point-in-time membership than dropping them.
    n_valid = prices.notna().sum()
    good_tickers = n_valid[n_valid >= WINDOW + 21].index
    dropped = sorted(set(prices.columns) - set(good_tickers))
    if dropped:
        print(f"  Dropped (insufficient data): {dropped}")
    prices = prices[good_tickers]

    # Forward-fill gaps (max 5 days)
    prices = prices.ffill(limit=5)

    # Drop rows where all are NaN
    prices = prices.dropna(how='all')

    if cache_file:
        os.makedirs(os.path.dirname(cache_file) or '.', exist_ok=True)
        prices.to_csv(cache_file)
        print(f"  Saved to {cache_file}")

    print(f"  Final: {prices.shape[1]} tickers, {prices.shape[0]} trading days")
    print(f"  Date range: {prices.index[0]} to {prices.index[-1]}")

    return prices


def load_nifty50(cache_dir: str = "data") -> pd.DataFrame:
    """Load Nifty 50 price data."""
    cache_file = os.path.join(cache_dir, "nifty50_prices.csv")
    return download_prices(NIFTY50_TICKERS, cache_file=cache_file)


def load_nifty100(cache_dir: str = "data") -> pd.DataFrame:
    """Load Nifty 100 price data (Nifty 50 + Nifty Next 50)."""
    cache_file = os.path.join(cache_dir, "nifty100_prices.csv")
    all_tickers = NIFTY50_TICKERS + NIFTY_NEXT50_TICKERS
    return download_prices(all_tickers, cache_file=cache_file)


def clean_returns(returns: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Remove Yahoo Finance data errors from daily returns.

    1. Spike-and-revert: |r_t| > 30% followed by a day that undoes it
       (|(1+r_t)(1+r_{t+1}) - 1| < 10%) -> bad print. The two days are
       replaced by 0 and the combined (true) return.
    2. Unadjusted corporate actions: remaining single-day moves below -35%
       (splits, bonuses, demergers; no Nifty constituent has a genuine
       one-day crash of that size in the sample) and any |r| > 75% -> 0.
    Genuine large rallies (e.g. Oct-2017 PSU-bank recapitalisation, +38-46%)
    are kept.
    """
    r = returns.copy()
    log = []
    vals = r.to_numpy(copy=True)
    T, N = vals.shape
    for j in range(N):
        col = vals[:, j]
        for t in range(T - 1):
            a, b = col[t], col[t + 1]
            if np.isnan(a) or np.isnan(b) or abs(a) <= 0.30:
                continue
            comb = (1 + a) * (1 + b) - 1
            if abs(comb) < 0.10:
                log.append((r.index[t], r.columns[j], a, 'spike-revert'))
                col[t], col[t + 1] = 0.0, comb
    r = pd.DataFrame(vals, index=r.index, columns=r.columns)
    bad = (r < -0.35) | (r.abs() > 0.75)
    for (d, c) in bad.stack()[lambda x: x].index:
        log.append((d, c, r.at[d, c], 'corporate-action'))
    r = r.mask(bad, 0.0)
    if verbose and log:
        print(f"  Cleaned {len(log)} returns:")
        for d, c, v, why in sorted(log):
            print(f"    {d:%Y-%m-%d} {c:15s} {v:+.3f} ({why})")
    return r


def load_india_vix(cache_dir: str = "data") -> pd.Series:
    """India VIX daily close (available on Yahoo from Mar 2008)."""
    cache_file = os.path.join(cache_dir, "india_vix.csv")
    if os.path.exists(cache_file):
        return pd.read_csv(cache_file, index_col=0, parse_dates=True).iloc[:, 0]
    import yfinance as yf
    v = yf.download("^INDIAVIX", start=DATA_START, end=DATA_END,
                    auto_adjust=True, progress=False)["Close"]
    if isinstance(v, pd.DataFrame):
        v = v.iloc[:, 0]
    v = v.dropna().rename("INDIAVIX")
    os.makedirs(cache_dir, exist_ok=True)
    v.to_csv(cache_file)
    return v


if __name__ == "__main__":
    print("Loading Nifty 50...")
    n50 = load_nifty50()
    print(f"\nNifty 50: {n50.shape}")

    print("\nLoading Nifty 100...")
    n100 = load_nifty100()
    print(f"\nNifty 100: {n100.shape}")
