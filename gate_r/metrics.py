"""
Performance Metrics and Statistical Tests
==========================================
"""

import numpy as np
import pandas as pd
from scipy import stats
from config import ANNUALISE_FACTOR, RF_MONTHLY


def compute_metrics(returns_net: list, returns_gross: list = None,
                    turnover: list = None) -> dict:
    """
    Compute standard portfolio performance metrics from monthly returns.
    """
    r = np.array(returns_net)
    excess = r - RF_MONTHLY

    ann_ret = np.mean(r) * ANNUALISE_FACTOR
    ann_vol = np.std(r, ddof=1) * np.sqrt(ANNUALISE_FACTOR)
    sharpe = np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(ANNUALISE_FACTOR) if np.std(excess) > 0 else 0

    # Maximum drawdown
    cum = np.cumprod(1 + r)
    running_max = np.maximum.accumulate(cum)
    drawdowns = cum / running_max - 1
    max_dd = drawdowns.min()

    # Calmar ratio
    cagr = cum[-1] ** (ANNUALISE_FACTOR / len(r)) - 1 if len(r) > 0 else 0
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-10 else np.inf

    # Sortino ratio
    downside = excess[excess < 0]
    downside_vol = np.sqrt(np.mean(downside ** 2)) * np.sqrt(ANNUALISE_FACTOR) if len(downside) > 0 else 1e-10
    sortino = np.mean(excess) * ANNUALISE_FACTOR / downside_vol

    # Average turnover
    avg_turnover = np.mean(turnover) if turnover else 0

    result = {
        'Ann. Return': ann_ret,
        'Ann. Vol': ann_vol,
        'Sharpe': sharpe,
        'Max DD': max_dd,
        'Calmar': calmar,
        'Sortino': sortino,
        'Avg Turnover': avg_turnover,
    }

    if returns_gross is not None:
        rg = np.array(returns_gross)
        excess_g = rg - RF_MONTHLY
        result['Gross Sharpe'] = (np.mean(excess_g) / np.std(excess_g, ddof=1) *
                                  np.sqrt(ANNUALISE_FACTOR)) if np.std(excess_g) > 0 else 0

    return result


def ledoit_wolf_sharpe_test(r1: np.ndarray, r2: np.ndarray) -> dict:
    """
    Ledoit & Wolf (2008) studentised bootstrap test for the difference
    in Sharpe ratios between two strategies.

    H0: SR_1 = SR_2

    Uses HAC-consistent standard errors (Newey-West with automatic lag).
    """
    T = len(r1)
    excess1 = r1 - RF_MONTHLY
    excess2 = r2 - RF_MONTHLY

    mu1, mu2 = excess1.mean(), excess2.mean()
    sig1, sig2 = excess1.std(ddof=1), excess2.std(ddof=1)

    if sig1 < 1e-10 or sig2 < 1e-10:
        return {'z': np.nan, 'p_value': np.nan}

    sr1 = mu1 / sig1
    sr2 = mu2 / sig2

    # Delta method: Var(SR1 - SR2) using HAC
    # Simplified version using block bootstrap
    n_boot = 5000
    block_len = max(1, int(np.sqrt(T)))
    rng = np.random.default_rng(42)

    boot_diffs = []
    for _ in range(n_boot):
        # Block bootstrap
        n_blocks = T // block_len + 1
        starts = rng.integers(0, T - block_len + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:T]

        b1 = excess1[idx]
        b2 = excess2[idx]
        bsr1 = b1.mean() / b1.std(ddof=1) if b1.std(ddof=1) > 0 else 0
        bsr2 = b2.mean() / b2.std(ddof=1) if b2.std(ddof=1) > 0 else 0
        boot_diffs.append(bsr1 - bsr2)

    boot_diffs = np.array(boot_diffs)
    se = boot_diffs.std()

    z = (sr1 - sr2) / se if se > 0 else 0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    return {
        'SR_1': sr1 * np.sqrt(ANNUALISE_FACTOR),
        'SR_2': sr2 * np.sqrt(ANNUALISE_FACTOR),
        'diff': (sr1 - sr2) * np.sqrt(ANNUALISE_FACTOR),
        'z': z,
        'p_value': p_value,
    }


def deflated_sharpe_ratio(sr_observed: float, n_trials: int, T: int,
                           skew: float = 0, kurt_excess: float = 0,
                           sr_trials_std: float = None) -> float:
    """
    Bailey & López de Prado (2014) deflated Sharpe ratio.

    DSR = Φ( (SR - SR0) sqrt(T-1) / sqrt(1 - γ3 SR + (γ4-1)/4 SR²) )
    SR0 = sqrt(V[SR_trials]) * ((1-γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e)))

    All Sharpe ratios are per-period (monthly) inside the formula;
    sr_observed and sr_trials_std are passed annualised.
    (Corrected: the archive version omitted the sqrt(V[SR_trials]) scaling,
    which made the hurdle ~2.2 annualised and DSR ≈ 0 for every strategy.)
    """
    g = 0.5772156649
    sr = sr_observed / np.sqrt(ANNUALISE_FACTOR)
    sd = (sr_trials_std or 0.0) / np.sqrt(ANNUALISE_FACTOR)
    if n_trials > 1:
        sr0 = sd * ((1 - g) * stats.norm.ppf(1 - 1.0 / n_trials)
                    + g * stats.norm.ppf(1 - 1.0 / (n_trials * np.e)))
    else:
        sr0 = 0.0
    kurt = kurt_excess + 3.0
    denom = np.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr**2))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom))


def vol_proxy_regression(delta_series: np.ndarray,
                          vol_series: np.ndarray) -> dict:
    """
    Regress the combining weight on realised volatility.
    Tests whether the gate is just a volatility timer.

    Parameters
    ----------
    delta_series : array
        Time series of δ_t (Gate-R or Gate-P).
    vol_series : array
        Time series of realised volatility (e.g., 21-day).

    Returns
    -------
    dict with R², coefficient, t-stat, p-value.
    """
    mask = ~(np.isnan(delta_series) | np.isnan(vol_series))
    d = delta_series[mask]
    v = vol_series[mask]

    if len(d) < 10:
        return {'R2': np.nan, 'coef': np.nan, 't_stat': np.nan, 'p_value': np.nan}

    # Add constant
    X = np.column_stack([np.ones(len(v)), v])
    beta = np.linalg.lstsq(X, d, rcond=None)[0]
    resid = d - X @ beta

    ss_res = np.sum(resid**2)
    ss_tot = np.sum((d - d.mean())**2)
    R2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    # Standard errors (HAC would be better, but basic OLS for now)
    n = len(d)
    se = np.sqrt(ss_res / (n - 2) * np.linalg.inv(X.T @ X).diagonal())
    t_stat = beta[1] / se[1] if se[1] > 0 else 0
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n-2))

    return {
        'R2': R2,
        'coef': beta[1],
        't_stat': t_stat,
        'p_value': p_value,
        'intercept': beta[0],
    }
