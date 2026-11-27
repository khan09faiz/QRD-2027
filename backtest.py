"""Monthly-rebalanced backtest of aggressive / robust / static / disagreement-gated portfolios."""
from __future__ import annotations

import hashlib
import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

import config as cfg
from data_loader import compute_returns
from disagreement_gate import DISTANCES, blend_weights, compute_gate

log = logging.getLogger(__name__)


def _label(fn) -> str:
    return cfg.STRATEGY_LABELS.get(fn.__name__, fn.__name__)


class Backtest:
    """
    Parameters
    ----------
    prices : DataFrame of daily adjusted closes (date index, ticker columns).
    pairs  : list of (pair_name, aggressive_fn, robust_fn).

    Timing: weights are formed at the close of each month-end trading day t from
    data up to and including t, then held (drifting, buy-and-hold) over the
    following month. Monthly returns are compounded from daily portfolio returns.
    """

    def __init__(self, prices: pd.DataFrame, pairs, use_cache: bool = True,
                 delta_max: float = cfg.DELTA_MAX, lookback: int = cfg.LOOKBACK_H):
        self.prices = prices.loc[cfg.START_DATE: cfg.END_DATE]
        self.returns = compute_returns(self.prices)
        self.tickers = list(self.returns.columns)
        self.pairs = pairs
        self.delta_max = delta_max
        self.lookback = lookback
        self.use_cache = use_cache

        self.strategies = {}
        for _, a, r in pairs:
            self.strategies[a.__name__] = a
            self.strategies[r.__name__] = r

        idx = self.returns.index
        self.month_ends = pd.Series(idx, index=idx).groupby(idx.to_period("M")).max().tolist()

        self.weights: dict[str, pd.DataFrame] = {}
        self.covs: dict[pd.Timestamp, tuple[list[str], np.ndarray]] = {}
        self._prepare_weights()
        self._prepare_holding_periods()
        self._dist_cache: dict = {}

    # ------------------------------------------------------------------ weights
    def _cache_key(self) -> str:
        h = hashlib.sha256()
        h.update(cfg.CACHE_VERSION.encode())
        h.update(",".join(self.tickers).encode())
        h.update(str(self.returns.shape).encode())
        h.update(str(self.returns.index[[0, -1]].tolist()).encode())
        h.update(f"{np.nansum(self.returns.values):.10f}".encode())
        h.update(",".join(sorted(self.strategies)).encode())
        h.update(f"{cfg.COV_WINDOW}-{cfg.MIN_OBS}-{cfg.RF_ANNUAL}".encode())
        return h.hexdigest()

    def _eligible_window(self, t: pd.Timestamp):
        loc = self.returns.index.get_loc(t)
        window = self.returns.iloc[max(0, loc - cfg.COV_WINDOW + 1): loc + 1]
        price_t = self.prices.loc[t]
        counts = window.notna().sum()
        zero_frac = window.eq(0).sum() / counts.clip(lower=1)
        elig = [c for c in self.tickers
                if counts[c] >= cfg.MIN_OBS and zero_frac[c] < 0.5   # guard against stale data
                and np.isfinite(price_t.get(c, np.nan))]
        if len(elig) < 2:
            return None, None
        w = window[elig].dropna(how="any")
        if len(w) < cfg.MIN_OBS:
            w = window[elig].fillna(0.0)
        return elig, w

    def _prepare_weights(self):
        key = self._cache_key()
        if self.use_cache and cfg.WEIGHTS_CACHE.exists():
            try:
                with open(cfg.WEIGHTS_CACHE, "rb") as f:
                    blob = pickle.load(f)
                if blob.get("key") == key:
                    self.weights, self.covs = blob["weights"], blob["covs"]
                    self.rebal_dates = blob["rebal_dates"]
                    self.fallbacks = blob.get("fallbacks", {})
                    log.info("Loaded cached weights (%d rebalance dates).", len(self.rebal_dates))
                    return
            except Exception as exc:  # noqa: BLE001
                log.warning("Weight cache unreadable (%s); recomputing.", exc)

        import strategies as strat
        strat.FALLBACK_COUNTS.clear()
        rows = {name: {} for name in self.strategies}
        rebal_dates = []
        for t in self.month_ends:
            elig, window = self._eligible_window(t)
            if elig is None:
                continue
            cov = LedoitWolf().fit(window.values).covariance_
            self.covs[t] = (elig, cov)
            rebal_dates.append(t)
            for name, fn in self.strategies.items():
                try:
                    w = np.asarray(fn(window, cov), float)
                    if not (np.all(np.isfinite(w)) and np.all(w >= -1e-10) and abs(w.sum() - 1) < 1e-6):
                        raise ValueError("invalid weights")
                except Exception as exc:  # noqa: BLE001
                    log.warning("%s failed at %s (%s); using equal weight", name, t.date(), exc)
                    strat.FALLBACK_COUNTS[name] = strat.FALLBACK_COUNTS.get(name, 0) + 1
                    w = np.full(len(elig), 1.0 / len(elig))
                rows[name][t] = pd.Series(w, index=elig)
        self.rebal_dates = rebal_dates
        self.weights = {n: pd.DataFrame(r).T.reindex(columns=self.tickers).fillna(0.0)
                        for n, r in rows.items()}
        self.fallbacks = dict(strat.FALLBACK_COUNTS)
        with open(cfg.WEIGHTS_CACHE, "wb") as f:
            pickle.dump({"key": key, "weights": self.weights, "covs": self.covs,
                         "rebal_dates": self.rebal_dates, "fallbacks": self.fallbacks}, f)
        log.info("Computed and cached weights for %d rebalance dates.", len(rebal_dates))

    # ------------------------------------------------------ holding periods
    def _prepare_holding_periods(self):
        oos = pd.Timestamp(cfg.OOS_START)
        pre = [d for d in self.rebal_dates if d < oos]
        post = [d for d in self.rebal_dates if d >= oos]
        sim_dates = (pre[-1:] + post)[:-1]  # last month-end has no holding period
        self.sim_dates = sim_dates
        self.holding = []
        all_dates = self.rebal_dates
        for t in sim_dates:
            t_next = all_dates[all_dates.index(t) + 1]
            R = self.returns.loc[(self.returns.index > t) & (self.returns.index <= t_next)]
            self.holding.append((t, t_next, R.index, np.nan_to_num(R.values, nan=0.0)))
        self.month_index = pd.DatetimeIndex([h[1] for h in self.holding])

    # ------------------------------------------------------------ simulate
    def simulate(self, weights: pd.DataFrame) -> dict:
        """Buy-and-hold within month, rebalance at month-end; costs on turnover."""
        W = weights.reindex(index=self.sim_dates, columns=self.tickers).fillna(0.0).values
        gross, net, turn, daily = [], [], [], []
        prev_drift = None
        for k, (t, t_next, days, R) in enumerate(self.holding):
            w = W[k]
            # Initial portfolio set-up is excluded from turnover.
            to = 0.0 if prev_drift is None else float(np.abs(w - prev_drift).sum())
            tc = to * cfg.TC_ROUNDTRIP / 2.0
            cum = np.cumprod(1.0 + R, axis=0)
            V = cum @ w
            d = V / np.concatenate([[1.0], V[:-1]]) - 1.0
            g = V[-1] - 1.0
            prev_drift = w * cum[-1] / V[-1] if V[-1] > 0 else w
            d_net = d.copy()
            d_net[0] = (1 + d_net[0]) * (1 - tc) - 1
            gross.append(g)
            net.append((1 + g) * (1 - tc) - 1)
            turn.append(to)
            daily.append(pd.Series(d_net, index=days))
        idx = self.month_index
        return {
            "gross": pd.Series(gross, index=idx),
            "net": pd.Series(net, index=idx),
            "turnover": pd.Series(turn, index=idx),
            "daily_net": pd.concat(daily),
            "weights": pd.DataFrame(W, index=pd.DatetimeIndex(self.sim_dates), columns=self.tickers),
        }

    # ------------------------------------------------------------ gate
    def disagreement_series(self, agg: str, rob: str, distance: str = "mahalanobis") -> pd.Series:
        key = (agg, rob, distance)
        if key not in self._dist_cache:
            fn = DISTANCES[distance]
            vals = {}
            for t in self.rebal_dates:
                elig, cov = self.covs[t]
                wa = self.weights[agg].loc[t, elig].values
                wr = self.weights[rob].loc[t, elig].values
                vals[t] = fn(wa, wr, cov)
            self._dist_cache[key] = pd.Series(vals)
        return self._dist_cache[key]

    @staticmethod
    def gate_from_signal(signal: pd.Series, delta_max: float, lookback: int) -> pd.DataFrame:
        """Trailing-window percentile gate on any signal (D_t, vol, residual...)."""
        from disagreement_gate import percentile_rank
        vals = signal.values
        p, delta = [], []
        for i in range(len(vals)):
            hist = vals[max(0, i - lookback): i]
            hist = hist[np.isfinite(hist)]
            if len(hist) < min(cfg.MIN_GATE_HISTORY, lookback) or not np.isfinite(vals[i]):
                p.append(0.5)
                delta.append(delta_max * 0.5)
            else:
                p.append(percentile_rank(hist, vals[i]))
                delta.append(compute_gate(list(hist), vals[i], delta_max))
        return pd.DataFrame({"D": vals, "p": p, "delta": delta}, index=signal.index)

    def blend(self, agg: str, rob: str, delta: pd.Series) -> pd.DataFrame:
        dates = self.sim_dates
        Wa = self.weights[agg].loc[dates]
        Wr = self.weights[rob].loc[dates]
        d = delta.reindex(dates).values[:, None]
        return pd.DataFrame(blend_weights(Wa.values, Wr.values, d), index=dates, columns=self.tickers)

    def run_gated(self, pair_name: str, delta_max: float | None = None, lookback: int | None = None,
                  distance: str = "mahalanobis", delta_series: pd.Series | None = None) -> dict:
        _, a, r = next(p for p in self.pairs if p[0] == pair_name)
        delta_max = self.delta_max if delta_max is None else delta_max
        lookback = self.lookback if lookback is None else lookback
        if delta_series is None:
            gate = self.gate_from_signal(self.disagreement_series(a.__name__, r.__name__, distance),
                                         delta_max, lookback)
            delta_series = gate["delta"]
        else:
            gate = None
        res = self.simulate(self.blend(a.__name__, r.__name__, delta_series))
        res["gate"] = gate
        res["delta"] = delta_series.reindex(self.sim_dates)
        return res

    # ------------------------------------------------------------ main
    def run_full(self) -> dict:
        out = {k: {} for k in ("net", "gross", "turnover", "daily_net", "weights")}
        out["gate"] = {}
        for pair_name, a, r in self.pairs:
            an, rn = a.__name__, r.__name__
            gate = self.gate_from_signal(self.disagreement_series(an, rn), self.delta_max, self.lookback)
            out["gate"][pair_name] = gate
            variants = {
                "Aggressive": self.weights[an].loc[self.sim_dates],
                "Robust": self.weights[rn].loc[self.sim_dates],
                "Static": self.blend(an, rn, pd.Series(cfg.STATIC_DELTA, index=self.sim_dates)),
                "Gated": self.blend(an, rn, gate["delta"]),
            }
            for v, W in variants.items():
                sim = self.simulate(W)
                for k in ("net", "gross", "turnover", "daily_net", "weights"):
                    out[k][(pair_name, v)] = sim[k]
        out["fallbacks"] = self.fallbacks
        out["n_assets"] = pd.Series({t: len(self.covs[t][0]) for t in self.sim_dates})
        return out

    def run(self) -> dict:
        """Dict of monthly net-of-cost return Series keyed by (pair, variant)."""
        return self.run_full()["net"]
