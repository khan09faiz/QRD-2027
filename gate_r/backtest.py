"""
Main Backtest Engine for Gate-R
===============================
Monthly rebalancing with daily drift, transaction costs,
and all combining rules evaluated simultaneously.

Revised vs. the original archive version (first gate_r commit in git history):
  * Fixes ticker/weight misalignment: the estimation window is now taken for
    exactly the tickers in the universe (the original dropped any ticker with
    a NaN anywhere in its full history, so weights were mapped to the wrong
    names once late listings entered).
  * Turnover and costs are computed against the drifted previous portfolio
    aligned by ticker (the original reset to 1/N whenever membership changed).
    The first month is costed as a purchase from cash.
  * Adds the matched-average constant blend (H6): δ = time-average of Gate-R δ_t.
  * Bootstrap resamples are shared across all (optimiser, benchmark) pairs at a
    given date. The original already used the same seed (BOOTSTRAP_SEED + i)
    for every pair, so resample indices are identical; this just avoids
    recomputing them. Dates are processed in parallel.
  * Daily returns are cleaned of Yahoo data errors (data_loader.clean_returns).
  * Stale-price tickers (>10% zero-return days in window) are excluded.
  * Non-finite bootstrap weights fall back to the full-sample weights.
  * Records 21-day realised volatility and India VIX at each rebalance date for
    the volatility-proxy regressions (H3).
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from concurrent.futures import ProcessPoolExecutor

from bootstrap import compute_gate_p, compute_metric_matrix, stationary_bootstrap_idx
from strategies import OPTIMISER_FUNCS, BENCHMARK_FUNCS
from config import (
    WINDOW, B_RESAMPLES, MEAN_BLOCK_LEN, BOOTSTRAP_SEED,
    GATE_P_DELTA_MAX, GATE_P_H,
    COST_BUY, COST_SELL, RF_DAILY,
)

RULES = ['Optimised', 'Naive', 'Fixed_0.5', 'Matched_avg', 'Gate_R', 'Gate_P']

# ── worker state (set once per process) ────────────────────────────────
_RETURNS = None


def _init_worker(returns: pd.DataFrame):
    global _RETURNS
    _RETURNS = returns


def _universe(returns: pd.DataFrame, date) -> List[str]:
    rets = returns.loc[returns.index <= date]
    if len(rets) < WINDOW:
        return []
    w = rets.iloc[-WINDOW:]
    valid = w.columns[w.notna().all()]
    # Exclude stale-price tickers (>10% zero-return days in the window;
    # typical share is ~0.4%). Catches e.g. NESTLEIND 2005-2010 on Yahoo.
    stale = (w[valid] == 0).mean() > 0.10
    return [t for t in valid if not stale[t] and w[t].std() > 1e-10]


def _date_task(args):
    """All optimiser/benchmark weights + Gate-R stats for one rebalance date."""
    i, date = args
    returns = _RETURNS
    tickers = _universe(returns, date)
    if len(tickers) < 10:
        return None
    R = returns.loc[returns.index <= date, tickers].iloc[-WINDOW:].values - RF_DAILY
    T, N = R.shape
    metric_cov = compute_metric_matrix(R)

    names = list(OPTIMISER_FUNCS) + list(BENCHMARK_FUNCS)
    funcs = {**OPTIMISER_FUNCS, **BENCHMARK_FUNCS}
    base = {k: funcs[k](R) for k in names}

    rng = np.random.default_rng(BOOTSTRAP_SEED + i)
    boots = {k: np.zeros((B_RESAMPLES, N)) for k in names}
    for b in range(B_RESAMPLES):
        idx = stationary_bootstrap_idx(T, MEAN_BLOCK_LEN, rng)
        R_b = R[idx]
        for k in names:
            if k == 'EW':
                boots[k][b] = base[k]
                continue
            try:
                wb = funcs[k](R_b)
                boots[k][b] = wb if np.all(np.isfinite(wb)) else base[k]
            except Exception:
                boots[k][b] = base[k]

    pairs = {}
    for opt in OPTIMISER_FUNCS:
        for bench in BENCHMARK_FUNCS:
            w_A, w_R = base[opt], base[bench]
            d = w_A - w_R
            D2 = float(d @ metric_cov @ d)
            if D2 <= 1e-16:
                pairs[f"{opt} vs {bench}"] = dict(w_A=w_A, w_R=w_R, D2=D2,
                                                   V_hat=0.0, S_hat=0.0, delta_r=0.0)
                continue
            Db = boots[opt] - boots[bench]
            dev = Db - Db.mean(axis=0)
            V_hat = float(np.mean(np.einsum('bi,ij,bj->b', dev, metric_cov, dev)))
            pairs[f"{opt} vs {bench}"] = dict(
                w_A=w_A, w_R=w_R, D2=D2, V_hat=V_hat,
                S_hat=max(0.0, D2 - V_hat), delta_r=max(0.0, 1.0 - V_hat / D2))

    # 21-day realised vol of the equal-weighted universe (annualised)
    ew_daily = returns.loc[returns.index <= date, tickers].iloc[-21:].mean(axis=1)
    rv21 = float(ew_daily.std(ddof=1) * np.sqrt(252))

    return dict(i=i, date=date, tickers=tickers, n_assets=N, pairs=pairs, rv21=rv21)


class BacktestEngine:
    """Run the full backtest for all strategy pairs and combining rules."""

    def __init__(self, prices: pd.DataFrame, universe_name: str = "nifty50",
                 vix: Optional[pd.Series] = None, n_jobs: Optional[int] = None):
        self.prices = prices
        self.universe_name = universe_name
        from data_loader import clean_returns
        self.returns = clean_returns(prices.pct_change(fill_method=None).dropna(how='all'))
        self.vix = vix
        self.n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 1)

        self.rebal_dates = self.returns.resample('ME').last().index
        # resample labels are calendar month-ends; map to last trading day
        idx = self.returns.index
        self.rebal_dates = pd.DatetimeIndex(
            [idx[idx <= d][-1] for d in self.rebal_dates if (idx <= d).any()])
        min_date = self.returns.index[WINDOW]
        self.rebal_dates = self.rebal_dates[self.rebal_dates >= min_date]

    def run(self) -> Dict:
        tasks = list(enumerate(self.rebal_dates))
        print(f"  {len(tasks)} rebalance dates, B={B_RESAMPLES}, {self.n_jobs} workers")
        recs = []
        with ProcessPoolExecutor(max_workers=self.n_jobs, initializer=_init_worker,
                                 initargs=(self.returns,)) as ex:
            for k, rec in enumerate(ex.map(_date_task, tasks, chunksize=2)):
                if rec is not None:
                    recs.append(rec)
                if (k + 1) % 24 == 0 and rec is not None:
                    p = rec['pairs']['MinVar vs EW']
                    print(f"  {rec['date']:%Y-%m}: N={rec['n_assets']}, "
                          f"MinVar/EW δ_R={p['delta_r']:.3f}, D²={p['D2']:.3g}, V̂={p['V_hat']:.3g}",
                          flush=True)
        self.date_records = recs

        all_results = {}
        for pair_key in recs[0]['pairs']:
            records = []
            D2_hist = []
            for rec in recs:
                p = rec['pairs'][pair_key]
                D2_hist.append(p['D2'])
                delta_p = compute_gate_p(p['D2'], D2_hist[:-1], GATE_P_DELTA_MAX, GATE_P_H)
                vix = np.nan
                if self.vix is not None:
                    v = self.vix.loc[:rec['date']]
                    if len(v) and (rec['date'] - v.index[-1]).days <= 7:
                        vix = float(v.iloc[-1])
                records.append(dict(date=rec['date'], tickers=rec['tickers'],
                                    n_assets=rec['n_assets'], delta_p=delta_p,
                                    rv21=rec['rv21'], vix=vix, **p))
            all_results[pair_key] = self._compute_returns(records)
        return all_results

    def _compute_returns(self, records: List[Dict]) -> Dict:
        """Monthly returns for all rules with daily drift and ticker-aligned costs."""
        # Matched-average blend uses mean δ_R over the evaluated months (hindsight)
        avg_delta_r = float(np.mean([r['delta_r'] for r in records[:-1]]))

        out_g = {r: [] for r in RULES}
        out_n = {r: [] for r in RULES}
        out_to = {r: [] for r in RULES}
        series = {k: [] for k in ['dates', 'delta_r', 'delta_p', 'D2', 'V_hat',
                                  'S_hat', 'n_assets', 'rv21', 'vix']}
        prev = {r: pd.Series(dtype=float) for r in RULES}

        for t in range(len(records) - 1):
            rec, rec_next = records[t], records[t + 1]
            date, date_next = rec['date'], rec_next['date']
            tickers = rec['tickers']
            daily = self.returns.loc[(self.returns.index > date) &
                                     (self.returns.index <= date_next), tickers]
            if len(daily) == 0:
                continue

            series['dates'].append(date_next)
            for k in ['delta_r', 'delta_p', 'D2', 'V_hat', 'S_hat', 'n_assets', 'rv21', 'vix']:
                series[k].append(rec[k])

            w_A, w_R, dr, dp = rec['w_A'], rec['w_R'], rec['delta_r'], rec['delta_p']
            targets = {
                'Optimised': w_A,
                'Naive': w_R,
                'Fixed_0.5': 0.5 * w_A + 0.5 * w_R,
                'Matched_avg': avg_delta_r * w_A + (1 - avg_delta_r) * w_R,
                'Gate_R': dr * w_A + (1 - dr) * w_R,
                'Gate_P': dp * w_A + (1 - dp) * w_R,
            }
            daily_r = np.nan_to_num(daily.values, nan=0.0)

            for rule in RULES:
                w = pd.Series(targets[rule], index=tickers)
                allidx = w.index.union(prev[rule].index)
                dw = w.reindex(allidx, fill_value=0.0) - prev[rule].reindex(allidx, fill_value=0.0)
                buys, sells = dw.clip(lower=0).sum(), (-dw).clip(lower=0).sum()
                out_to[rule].append(float(np.abs(dw).sum()))
                cost = COST_BUY * buys + COST_SELL * sells

                wc = w.values.copy()
                gross = 1.0
                for d in range(len(daily_r)):
                    pr = wc @ daily_r[d]
                    gross *= (1 + pr)
                    wc = wc * (1 + daily_r[d])
                    s = wc.sum()
                    if s > 0:
                        wc = wc / s
                g = gross - 1.0
                out_g[rule].append(g)
                out_n[rule].append(g - cost)
                prev[rule] = pd.Series(wc, index=tickers)

        return {
            'dates': series['dates'],
            'returns_gross': out_g,
            'returns_net': out_n,
            'turnover': out_to,
            'delta_r': series['delta_r'],
            'delta_p': series['delta_p'],
            'D2': series['D2'],
            'V_hat': series['V_hat'],
            'S_hat': series['S_hat'],
            'n_assets': series['n_assets'],
            'rv21': series['rv21'],
            'vix': series['vix'],
            'avg_delta_r': avg_delta_r,
        }
