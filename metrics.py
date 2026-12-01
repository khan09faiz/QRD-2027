"""Performance metrics and statistical tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg


def _arr(x) -> np.ndarray:
    a = np.asarray(x, float)
    return a[np.isfinite(a)]


def annualised_return(monthly_returns: pd.Series | np.ndarray) -> float:
    r = _arr(monthly_returns)
    return float(np.prod(1 + r) ** (12 / len(r)) - 1) if len(r) else np.nan


def annualised_vol(monthly_returns: pd.Series | np.ndarray) -> float:
    return float(np.std(_arr(monthly_returns), ddof=1) * np.sqrt(12))


def sharpe_ratio(monthly_returns: pd.Series | np.ndarray, rf_monthly: float = cfg.RF_MONTHLY) -> float:
    ex = _arr(monthly_returns) - rf_monthly
    sd = np.std(ex, ddof=1)
    return float(ex.mean() / sd * np.sqrt(12)) if sd > 0 else np.nan


def max_drawdown(monthly_returns: pd.Series | np.ndarray) -> float:
    wealth = np.cumprod(1 + _arr(monthly_returns))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float(np.min(wealth / peak - 1))


def calmar_ratio(monthly_returns: pd.Series | np.ndarray) -> float:
    mdd = max_drawdown(monthly_returns)
    return float(annualised_return(monthly_returns) / abs(mdd)) if mdd < 0 else np.nan


def avg_monthly_turnover(weights_history: pd.Series | pd.DataFrame) -> float:
    """Mean one-way turnover Σ|Δw|.

    Accepts either a Series of realised (drift-adjusted) turnover, or a DataFrame of
    target weights (rows = rebalance dates), in which case drift is ignored.
    """
    if isinstance(weights_history, pd.Series):
        return float(weights_history.iloc[1:].mean())
    W = pd.DataFrame(weights_history).fillna(0.0)
    return float(W.diff().abs().sum(axis=1).iloc[1:].mean())


def net_returns(monthly_returns: pd.Series | np.ndarray, turnover: pd.Series | np.ndarray,
                tc_roundtrip: float = cfg.TC_ROUNDTRIP) -> pd.Series:
    r = pd.Series(monthly_returns)
    to = pd.Series(turnover).reindex(r.index).fillna(0.0)
    return (1 + r) * (1 - to * tc_roundtrip / 2) - 1


def net_sharpe(monthly_returns: pd.Series | np.ndarray, turnover: pd.Series | np.ndarray,
               tc_roundtrip: float = cfg.TC_ROUNDTRIP,
               rf_monthly: float = cfg.RF_MONTHLY) -> float:
    """Sharpe ratio of gross returns after deducting turnover × TC_roundtrip / 2."""
    return sharpe_ratio(net_returns(monthly_returns, turnover, tc_roundtrip), rf_monthly)


# ---------------------------------------------------------------------------
# Ledoit & Wolf (2008) HAC test for equality of Sharpe ratios
# ---------------------------------------------------------------------------
def _qs_kernel(x: np.ndarray) -> np.ndarray:
    out = np.ones_like(x)
    nz = x != 0
    z = 6 * np.pi * x[nz] / 5
    out[nz] = 25 / (12 * np.pi ** 2 * x[nz] ** 2) * (np.sin(z) / z - np.cos(z))
    return out


def _hac_qs(y: np.ndarray) -> np.ndarray:
    """Quadratic-spectral HAC covariance with Andrews (1991) AR(1) plug-in bandwidth."""
    T, k = y.shape
    num = den = 0.0
    for j in range(k):
        x0, x1 = y[:-1, j], y[1:, j]
        rho = np.clip(np.dot(x0, x1) / np.dot(x0, x0), -0.97, 0.97)
        s2 = np.mean((x1 - rho * x0) ** 2)
        num += 4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8
        den += s2 ** 2 / (1 - rho) ** 4
    alpha2 = num / den if den > 0 else 0.0
    S_T = 1.3221 * (alpha2 * T) ** 0.2
    psi = y.T @ y / T
    if S_T > 0:
        lags = np.arange(1, T)
        kw = _qs_kernel(lags / S_T)
        for j, w in zip(lags, kw):
            G = y[j:].T @ y[:-j] / T
            psi += w * (G + G.T)
    return psi * T / (T - k)


def ledoit_wolf_sharpe_test(returns_a: pd.Series | np.ndarray, returns_b: pd.Series | np.ndarray,
                            rf_monthly: float = cfg.RF_MONTHLY) -> tuple[float, float]:
    """H0: SR_a = SR_b. Returns (z statistic, two-sided p-value).

    Delta method on (μ_a, μ_b, E[r_a²], E[r_b²]) with a QS-kernel HAC estimate of
    the long-run covariance (Ledoit & Wolf 2008, Section 3.1).
    """
    df = pd.concat([pd.Series(returns_a), pd.Series(returns_b)], axis=1).dropna()
    x = df.values - rf_monthly
    T = len(x)
    mu = x.mean(0)
    gam = (x ** 2).mean(0)
    var = gam - mu ** 2
    diff = mu[0] / np.sqrt(var[0]) - mu[1] / np.sqrt(var[1])
    y = np.column_stack([x[:, 0] - mu[0], x[:, 1] - mu[1], x[:, 0] ** 2 - gam[0], x[:, 1] ** 2 - gam[1]])
    psi = _hac_qs(y)
    grad = np.array([
        gam[0] / var[0] ** 1.5, -gam[1] / var[1] ** 1.5,
        -mu[0] / (2 * var[0] ** 1.5), mu[1] / (2 * var[1] ** 1.5),
    ])
    se = np.sqrt(max(grad @ psi @ grad, 1e-300) / T)
    z = diff / se
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


# ---------------------------------------------------------------------------
# Deflated Sharpe Ratio (Bailey & López de Prado 2014)
# ---------------------------------------------------------------------------
def deflated_sharpe_ratio(sharpe: float, n_trials: int, T: int, skew: float, kurtosis: float,
                          sr_std_trials: float | None = None) -> float:
    """Probability that the true (per-period) Sharpe exceeds the expected maximum
    Sharpe of `n_trials` unskilled strategies.

    `sharpe` must be in the same (non-annualised) frequency as T. `kurtosis` is the
    raw (non-excess) kurtosis. `sr_std_trials` is the cross-sectional std of the
    trials' Sharpe ratios; if omitted, the null std 1/sqrt(T-1) is used.
    """
    gamma = 0.5772156649015329
    if sr_std_trials is None or not np.isfinite(sr_std_trials):
        sr_std_trials = 1.0 / np.sqrt(T - 1)
    if n_trials > 1:
        sr0 = sr_std_trials * ((1 - gamma) * stats.norm.ppf(1 - 1 / n_trials)
                               + gamma * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    else:
        sr0 = 0.0
    denom = np.sqrt(max(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe ** 2, 1e-12))
    return float(stats.norm.cdf((sharpe - sr0) * np.sqrt(T - 1) / denom))


def certainty_equivalent(monthly_returns: pd.Series | np.ndarray,
                         gamma: float = cfg.CER_GAMMA) -> float:
    """Annualised certainty-equivalent return: CER = mu - (gamma/2)*sigma^2."""
    mu = annualised_return(monthly_returns)
    sigma2 = annualised_vol(monthly_returns) ** 2
    return float(mu - 0.5 * gamma * sigma2)


def summary_metrics(net: pd.Series, gross: pd.Series, turnover: pd.Series) -> dict:
    return {
        "Ann. Return": annualised_return(gross),
        "Ann. Vol": annualised_vol(gross),
        "Sharpe": sharpe_ratio(gross),
        "Max DD": max_drawdown(gross),
        "Calmar": calmar_ratio(gross),
        "Avg Turnover": avg_monthly_turnover(turnover),
        "Net Ann. Return": annualised_return(net),
        "Net Sharpe": net_sharpe(gross, turnover),
    }
