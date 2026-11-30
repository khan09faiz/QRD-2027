"""
Main Backtest Engine for Gate-R
===============================
Monthly rebalancing with daily drift, transaction costs,
and all combining rules evaluated simultaneously.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from bootstrap import compute_gate_r, compute_gate_p, compute_metric_matrix
from strategies import OPTIMISER_FUNCS, BENCHMARK_FUNCS
from config import (
    WINDOW, B_RESAMPLES, MEAN_BLOCK_LEN, BOOTSTRAP_SEED,
    GATE_P_DELTA_MAX, GATE_P_H,
    COST_BUY, COST_SELL, RF_DAILY, RF_MONTHLY,
)
import warnings


class BacktestEngine:
    """
    Run the full backtest for all strategy pairs and combining rules.
    """

    def __init__(self, prices: pd.DataFrame, universe_name: str = "nifty50"):
        """
        Parameters
        ----------
        prices : DataFrame
            Daily adjusted close prices, columns = tickers, index = dates.
            Only stocks in the current universe at each rebalancing date.
        universe_name : str
            For labelling.
        """
        self.prices = prices
        self.universe_name = universe_name
        self.returns = prices.pct_change().dropna(how='all')

        # Monthly rebalancing dates (last trading day of each month)
        self.rebal_dates = self.returns.resample('ME').last().index
        # Filter to dates where we have enough history
        min_date = self.returns.index[WINDOW]
        self.rebal_dates = self.rebal_dates[self.rebal_dates >= min_date]

    def _get_window(self, date: pd.Timestamp, tickers: List[str]) -> Optional[np.ndarray]:
        """Get the trailing WINDOW days of returns for given tickers, up to date."""
        mask = self.returns.index <= date
        rets = self.returns.loc[mask, tickers].dropna(axis=1, how='any')

        if len(rets) < WINDOW:
            return None

        R = rets.iloc[-WINDOW:].values
        # Excess returns
        R = R - RF_DAILY

        # Check for sufficient variation
        if np.any(R.std(axis=0) < 1e-10):
            # Remove zero-variance columns
            good = R.std(axis=0) >= 1e-10
            if good.sum() < 5:
                return None
            R = R[:, good]

        return R

    def _get_universe(self, date: pd.Timestamp) -> List[str]:
        """
        Get the list of tickers in the universe at a given date.
        Uses stocks that have prices available for the full window.
        """
        mask = self.returns.index <= date
        rets = self.returns.loc[mask]
        if len(rets) < WINDOW:
            return []

        window_rets = rets.iloc[-WINDOW:]
        # Stocks with no missing data in the window
        valid = window_rets.columns[window_rets.notna().all()].tolist()
        # Also require non-zero variance
        valid = [t for t in valid if window_rets[t].std() > 1e-10]
        return valid

    def run(self) -> Dict:
        """
        Run the full backtest.

        Returns
        -------
        results : dict
            Keyed by (optimiser_name, benchmark_name).
            Each value is a dict of time series for each combining rule.
        """
        all_results = {}

        for opt_name, opt_func in OPTIMISER_FUNCS.items():
            for bench_name, bench_func in BENCHMARK_FUNCS.items():
                pair_key = f"{opt_name} vs {bench_name}"
                print(f"\n{'='*60}")
                print(f"  Running: {pair_key} ({self.universe_name})")
                print(f"{'='*60}")

                result = self._run_pair(opt_name, opt_func, bench_name, bench_func)
                all_results[pair_key] = result

        return all_results

    def _run_pair(self, opt_name, opt_func, bench_name, bench_func) -> Dict:
        """Run backtest for one (optimiser, benchmark) pair."""

        # Storage
        records = []
        D2_history = []  # For Gate-P percentile

        for i, date in enumerate(self.rebal_dates):
            tickers = self._get_universe(date)
            if len(tickers) < 10:
                continue

            R = self._get_window(date, tickers)
            if R is None:
                continue

            N = R.shape[1]

            # Compute metric matrix (Ledoit-Wolf)
            metric_cov = compute_metric_matrix(R)

            # Compute Gate-R
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gate_r_result = compute_gate_r(
                    R, opt_func, bench_func, metric_cov,
                    B=B_RESAMPLES, mean_block=MEAN_BLOCK_LEN,
                    seed=BOOTSTRAP_SEED + i,
                )

            w_A = gate_r_result['w_A']
            w_R = gate_r_result['w_R']
            delta_r = gate_r_result['delta_r']
            D2 = gate_r_result['D2']
            V_hat = gate_r_result['V_hat']
            S_hat = gate_r_result['S_hat']

            # Gate-P
            D2_history.append(D2)
            delta_p = compute_gate_p(D2, D2_history[:-1],
                                     GATE_P_DELTA_MAX, GATE_P_H)

            # All combining rules
            weights = {
                'Optimised':     w_A,
                'Naive':         w_R,
                'Fixed_0.5':     0.5 * w_A + 0.5 * w_R,
                'Gate_R':        delta_r * w_A + (1 - delta_r) * w_R,
                'Gate_P':        delta_p * w_A + (1 - delta_p) * w_R,
            }

            records.append({
                'date': date,
                'n_assets': N,
                'delta_r': delta_r,
                'delta_p': delta_p,
                'D2': D2,
                'V_hat': V_hat,
                'S_hat': S_hat,
                'tickers': tickers,
                'weights': weights,
            })

            if (i + 1) % 12 == 0:
                print(f"  {date.strftime('%Y-%m')}: N={N}, δ_R={delta_r:.3f}, "
                      f"δ_P={delta_p:.3f}, D²={D2:.6f}, V̂={V_hat:.6f}")

        if len(records) < 12:
            print(f"  WARNING: Only {len(records)} months — skipping")
            return {}

        # Compute portfolio returns with daily drift and transaction costs
        return self._compute_returns(records)

    def _compute_returns(self, records: List[Dict]) -> Dict:
        """
        Compute monthly returns for all combining rules.
        Accounts for weight drift and transaction costs.
        """
        rule_names = ['Optimised', 'Naive', 'Fixed_0.5', 'Gate_R', 'Gate_P']

        # Output storage
        monthly_returns_gross = {r: [] for r in rule_names}
        monthly_returns_net = {r: [] for r in rule_names}
        monthly_turnover = {r: [] for r in rule_names}
        dates = []
        deltas_r = []
        deltas_p = []
        D2_series = []
        V_hat_series = []
        S_hat_series = []
        n_assets = []

        # Previous drifted weights (initialised to None)
        prev_drifted = {r: None for r in rule_names}

        for t in range(len(records) - 1):
            rec = records[t]
            rec_next = records[t + 1]
            date = rec['date']
            date_next = rec_next['date']
            tickers = rec['tickers']
            tickers_next = rec_next['tickers']

            # Daily returns between rebalancing dates
            mask = (self.returns.index > date) & (self.returns.index <= date_next)
            daily_rets = self.returns.loc[mask]

            if len(daily_rets) == 0:
                continue

            dates.append(date_next)
            deltas_r.append(rec['delta_r'])
            deltas_p.append(rec['delta_p'])
            D2_series.append(rec['D2'])
            V_hat_series.append(rec['V_hat'])
            S_hat_series.append(rec['S_hat'])
            n_assets.append(rec['n_assets'])

            for rule in rule_names:
                w_target = rec['weights'][rule]

                # Map weights to current tickers
                w = np.zeros(len(tickers))
                for i, ticker in enumerate(tickers):
                    w[i] = w_target[i] if i < len(w_target) else 0.0

                # Turnover vs drifted weights
                if prev_drifted[rule] is not None and set(tickers) == set(prev_drifted[rule][1]):
                    w_prev = prev_drifted[rule][0]
                    turnover = np.sum(np.abs(w - w_prev))
                else:
                    turnover = np.sum(np.abs(w - np.ones(len(tickers))/len(tickers)))

                monthly_turnover[rule].append(turnover)

                # Transaction costs
                delta_w = w - (prev_drifted[rule][0] if prev_drifted[rule] is not None
                              and set(tickers) == set(prev_drifted[rule][1])
                              else np.ones(len(tickers))/len(tickers))
                buys = np.maximum(delta_w, 0)
                sells = np.maximum(-delta_w, 0)
                cost = COST_BUY * buys.sum() + COST_SELL * sells.sum()

                # Monthly return with daily drift
                # Get daily returns for these tickers
                avail_tickers = [t for t in tickers if t in daily_rets.columns]
                if len(avail_tickers) < len(tickers):
                    # Handle missing tickers
                    w_adj = np.zeros(len(avail_tickers))
                    for i, ticker in enumerate(avail_tickers):
                        idx = tickers.index(ticker)
                        w_adj[i] = w[idx]
                    if w_adj.sum() > 0:
                        w_adj = w_adj / w_adj.sum()
                    daily_r = daily_rets[avail_tickers].values
                else:
                    w_adj = w
                    daily_r = daily_rets[tickers].values

                # Simulate daily drift
                w_current = w_adj.copy()
                gross_return = 1.0
                for d in range(len(daily_r)):
                    day_ret = daily_r[d]
                    # Handle NaN
                    day_ret = np.nan_to_num(day_ret, nan=0.0)
                    port_ret = w_current @ day_ret
                    gross_return *= (1 + port_ret)
                    # Drift weights
                    w_current = w_current * (1 + day_ret)
                    w_sum = w_current.sum()
                    if w_sum > 0:
                        w_current = w_current / w_sum

                monthly_ret_gross = gross_return - 1.0
                monthly_ret_net = monthly_ret_gross - cost

                monthly_returns_gross[rule].append(monthly_ret_gross)
                monthly_returns_net[rule].append(monthly_ret_net)

                # Store drifted weights for next month
                # Map back to full ticker list for next period
                prev_drifted[rule] = (w_current, avail_tickers if len(avail_tickers) < len(tickers) else tickers)

        # Add matched-average blend (uses hindsight)
        avg_delta_r = np.mean(deltas_r) if deltas_r else 0.5
        # We'd need to re-run the backtest with constant delta = avg_delta_r
        # For now, store the average and note it needs a separate run

        return {
            'dates': dates,
            'returns_gross': monthly_returns_gross,
            'returns_net': monthly_returns_net,
            'turnover': monthly_turnover,
            'delta_r': deltas_r,
            'delta_p': deltas_p,
            'D2': D2_series,
            'V_hat': V_hat_series,
            'S_hat': S_hat_series,
            'n_assets': n_assets,
            'avg_delta_r': avg_delta_r,
        }
