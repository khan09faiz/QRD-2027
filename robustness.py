"""Robustness checks for the disagreement gate."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config as cfg
from data_loader import compute_returns
from disagreement_gate import percentile_rank
from metrics import sharpe_ratio

log = logging.getLogger(__name__)


def _ols(y: np.ndarray, X: np.ndarray) -> dict:
    """OLS with intercept; returns params, t-stats (classical SEs), R² and adj. R²."""
    Xc = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    e = y - Xc @ beta
    n, k = Xc.shape
    s2 = e @ e / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xc.T @ Xc)))
    tss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - (e @ e) / tss
    return {"params": beta, "t": beta / se, "r2": r2, "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k), "n": n}


def run_sensitivity_delta_max(backtest, grid=cfg.DELTA_MAX_GRID) -> pd.DataFrame:
    """Net Sharpe of the gated strategy for each pair × δ_max."""
    out = {}
    for pair, _, _ in backtest.pairs:
        out[pair] = {dm: sharpe_ratio(backtest.run_gated(pair, delta_max=dm)["net"]) for dm in grid}
    df = pd.DataFrame(out).T
    df.columns = [f"delta_max={c}" for c in df.columns]
    return df


def run_sensitivity_lookback(backtest, grid=cfg.LOOKBACK_GRID) -> pd.DataFrame:
    """Net Sharpe of the gated strategy for each pair × lookback H (months)."""
    out = {}
    for pair, _, _ in backtest.pairs:
        out[pair] = {h: sharpe_ratio(backtest.run_gated(pair, lookback=h)["net"]) for h in grid}
    df = pd.DataFrame(out).T
    df.columns = [f"H={c}" for c in df.columns]
    return df


def run_alternative_distances(backtest) -> pd.DataFrame:
    """Net Sharpe and mean δ of the gated strategy under each distance; plus rank
    correlation of each distance's D_t with the Mahalanobis D_t."""
    rows = []
    for pair, a, r in backtest.pairs:
        base = backtest.disagreement_series(a.__name__, r.__name__, "mahalanobis")
        row = {"pair": pair}
        for dist in ("mahalanobis", "euclidean", "cosine"):
            res = backtest.run_gated(pair, distance=dist)
            row[f"{dist}_net_sharpe"] = sharpe_ratio(res["net"])
            row[f"{dist}_mean_delta"] = float(res["delta"].mean())
            if dist != "mahalanobis":
                d = backtest.disagreement_series(a.__name__, r.__name__, dist)
                row[f"{dist}_spearman_vs_mahal"] = float(base.corr(d, method="spearman"))
        rows.append(row)
    return pd.DataFrame(rows).set_index("pair")


def volatility_proxies(backtest, index_prices: pd.Series | None) -> pd.DataFrame:
    """Month-end realised vol (63d) and VIX proxy (21d rolling std), annualised.

    Uses Nifty 50 index returns; dates before the index history begins are filled
    with the equal-weighted universe return as a proxy.
    """
    ew = backtest.returns.mean(axis=1)
    if index_prices is not None and len(index_prices) > 0:
        idx_ret = compute_returns(index_prices.to_frame()).iloc[:, 0]
        mkt = idx_ret.reindex(ew.index).combine_first(ew)
        mkt.loc[: idx_ret.index.min()] = ew.loc[: idx_ret.index.min()]
    else:
        log.warning("No index data; using equal-weighted universe as market proxy.")
        mkt = ew
    vix = mkt.rolling(21).std() * np.sqrt(252)
    rv = mkt.rolling(63).std() * np.sqrt(252)
    daily = pd.DataFrame({"mkt_ret": mkt, "vix_proxy": vix, "realised_vol": rv})
    return daily


def _orthogonal_gate(D: pd.Series, X: pd.DataFrame, delta_max: float, lookback: int) -> pd.Series:
    """At each t, regress D on vol over the trailing window [t-H, t] (no look-ahead),
    take the residual at t and rank it against the window's earlier residuals."""
    deltas = {}
    Dv, Xv = D.values, np.column_stack([np.ones(len(X)), X.values])
    for i, t in enumerate(D.index):
        lo = max(0, i - lookback)
        y, x = Dv[lo: i + 1], Xv[lo: i + 1]
        ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
        if ok.sum() < max(cfg.MIN_GATE_HISTORY, x.shape[1] + 2) or not ok[-1]:
            deltas[t] = delta_max * 0.5
            continue
        beta, *_ = np.linalg.lstsq(x[ok], y[ok], rcond=None)
        e = y[ok] - x[ok] @ beta
        deltas[t] = delta_max * (1 - percentile_rank(e[:-1], e[-1]))
    return pd.Series(deltas)


def run_volatility_proxy_test(backtest, prices=None, index_prices: pd.Series | None = None) -> dict:
    """Is D_t just volatility in disguise?"""
    vol = volatility_proxies(backtest, index_prices)
    vol_m = vol.reindex(backtest.rebal_dates)[["realised_vol", "vix_proxy"]]
    r2_rows, perf_rows = [], []
    for pair, a, r in backtest.pairs:
        D = backtest.disagreement_series(a.__name__, r.__name__, "mahalanobis")
        df = pd.concat([D.rename("D"), vol_m], axis=1).loc[cfg.OOS_START:].dropna()
        ols = _ols(df["D"].values, df[["realised_vol", "vix_proxy"]].values)
        r2_rows.append({"pair": pair, "R2": ols["r2"], "adj_R2": ols["adj_r2"],
                        "beta_realised_vol": ols["params"][1], "beta_vix_proxy": ols["params"][2],
                        "t_realised_vol": ols["t"][1], "t_vix_proxy": ols["t"][2], "n_obs": ols["n"]})

        gated = backtest.run_gated(pair)
        vol_gate = backtest.gate_from_signal(vol_m["vix_proxy"], backtest.delta_max, backtest.lookback)
        vol_res = backtest.run_gated(pair, delta_series=vol_gate["delta"])
        orth_delta = _orthogonal_gate(D, vol_m.reindex(D.index), backtest.delta_max, backtest.lookback)
        orth_res = backtest.run_gated(pair, delta_series=orth_delta)
        perf_rows.append({
            "pair": pair,
            "disagreement_gate_net_sharpe": sharpe_ratio(gated["net"]),
            "volatility_gate_net_sharpe": sharpe_ratio(vol_res["net"]),
            "orthogonalised_gate_net_sharpe": sharpe_ratio(orth_res["net"]),
            "corr_delta_D_vs_vol": float(gated["delta"].corr(vol_res["delta"])),
        })
    return {
        "r2": pd.DataFrame(r2_rows).set_index("pair"),
        "performance": pd.DataFrame(perf_rows).set_index("pair"),
        "vol_daily": vol,
    }
