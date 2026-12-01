"""Build result tables from results/backtest_results.pkl."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from scipy import stats

import config as cfg
import robustness
from disagreement_gate import stationary_bootstrap_indices
from metrics import (annualised_return, annualised_vol, deflated_sharpe_ratio,
                     ledoit_wolf_sharpe_test, max_drawdown, sharpe_ratio, summary_metrics)


def load_results() -> dict:
    with open(cfg.RESULTS_PICKLE, "rb") as f:
        return pickle.load(f)


def common_start(res) -> pd.Timestamp:
    """First month in which every variant exists (Gate-P needs H months of history, §5.2)."""
    return max(s.index[0] for s in res["net"].values())


def table1_main(res, start=None) -> pd.DataFrame:
    rows = []
    for (pair, v), net in res["net"].items():
        net, gross, to = (x.loc[start:] for x in (net, res["gross"][(pair, v)], res["turnover"][(pair, v)]))
        m = summary_metrics(net, gross, to)
        idx = res["weights"][(pair, v)].index
        delta = {"Aggressive": 1.0, "Robust": 0.0, "Static": cfg.STATIC_DELTA,
                 "Gate-P": res["gate"][pair]["delta"].reindex(idx).mean(),
                 "Gate-R": res["gate_r"][pair]["delta"].reindex(idx).mean(),
                 "Matched": res["gate_r"][pair]["delta"].reindex(idx).mean()}[v]
        rows.append({"Pair": pair, "Variant": v, "Start": net.index[0].date(), "Months": len(net),
                     **m, "Mean delta": float(delta)})
    return pd.DataFrame(rows)


def table2_sharpe_tests(res, main: str = cfg.MAIN_VARIANT) -> pd.DataFrame:
    rows = []
    for pair in res["gate"]:
        g = res["net"][(pair, main)]
        for other in (v for v in cfg.VARIANTS if v != main):
            o = res["net"][(pair, other)]
            common = g.index.intersection(o.index)   # Gate-P comparisons: common period (§5.2)
            g_c, o_c = g.reindex(common), o.reindex(common)
            z, p = ledoit_wolf_sharpe_test(g_c, o_c)
            rows.append({"Pair": pair, "Comparison": f"{main} vs {other}", "Months": len(common),
                         f"SR {main}": sharpe_ratio(g_c), "SR Other": sharpe_ratio(o_c),
                         "SR Diff": sharpe_ratio(g_c) - sharpe_ratio(o_c), "z": z, "p-value": p})
    return pd.DataFrame(rows)


def _distinct_keys(net: dict) -> list:
    """Drop duplicate return series (e.g. the same Robust portfolio in five pairs)."""
    seen, keys = set(), []
    for k, s in net.items():
        sig = tuple(np.round(s.values, 10))
        if sig not in seen:
            seen.add(sig)
            keys.append(k)
    return keys


def table3_deflated(res) -> pd.DataFrame:
    keys = _distinct_keys(res["net"])  # each distinct strategy is one trial
    srs_m = {k: sharpe_ratio(res["net"][k]) / np.sqrt(12) for k in keys}  # monthly SR
    sr_std = float(np.std(list(srs_m.values()), ddof=1))
    n_trials = len(keys)
    rows = []
    for k in keys:
        ex = res["net"][k] - cfg.RF_MONTHLY
        sk = float(stats.skew(ex))
        ku = float(stats.kurtosis(ex, fisher=False))
        rows.append({"Pair": k[0], "Variant": k[1], "SR (ann.)": srs_m[k] * np.sqrt(12),
                     "SR (monthly)": srs_m[k], "T": len(ex), "Skew": sk, "Kurtosis": ku,
                     "N trials": n_trials, "SR std across trials": sr_std,
                     "DSR": deflated_sharpe_ratio(srs_m[k], n_trials, len(ex), sk, ku, sr_std)})
    return pd.DataFrame(rows)


def table5_subperiods(res) -> pd.DataFrame:
    rows = []
    for (pair, v), net in res["net"].items():
        for name, (a, b) in cfg.SUBPERIODS.items():
            s = net.loc[a:b]
            if len(s) < 3 or net.index[0] > pd.Timestamp(a) + pd.offsets.MonthEnd(1):
                continue   # the variant does not cover the whole sub-period
            rows.append({"Pair": pair, "Variant": v, "Period": name, "Months": len(s),
                         "Ann. Return": annualised_return(s), "Ann. Vol": annualised_vol(s),
                         "Net Sharpe": sharpe_ratio(s), "Max DD": max_drawdown(s)})
    return pd.DataFrame(rows)


def _pooled_series(res: dict, variant: str, pairs: list[str]) -> pd.Series:
    """Equal-weighted mean of the net return series across pairs for one variant,
    on the common index where all of them are defined."""
    series = [res["net"][(p, variant)] for p in pairs]
    common = series[0].index
    for s in series[1:]:
        common = common.intersection(s.index)
    return pd.concat([s.reindex(common) for s in series], axis=1).mean(axis=1)


def bootstrap_ci(series: pd.Series, stat_func, n_boot: int = cfg.CI_B,
                 block: float = cfg.CI_BLOCK_MONTHS, ci: float = cfg.CI_LEVEL,
                 seed: int = cfg.BOOT_SEED) -> tuple[float, float]:
    """Empirical (1-ci)/2, 1-(1-ci)/2 percentiles of stat_func under the stationary
    block bootstrap over time (Politis & Romano 1994)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(series, float)
    T = len(x)
    idx = stationary_bootstrap_indices(T, block, n_boot, rng)
    stats_ = np.array([stat_func(x[idx[b]]) for b in range(n_boot)])
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(stats_, [alpha, 1 - alpha])
    return float(lo), float(hi)


def table13_bootstrap_ci(res: dict, main: str = cfg.MAIN_VARIANT) -> pd.DataFrame:
    """95% block-bootstrap CIs for the mean net Sharpe per variant (pooled equally
    across pairs), and for the Sharpe difference Gate-R minus Static / Gate-R minus
    Gate-P on that same pooled series."""
    pairs = list(res["gate"].keys())
    sr = lambda x: sharpe_ratio(x) if len(x) > 2 else np.nan  # noqa: E731
    rows = []
    pooled = {v: _pooled_series(res, v, pairs) for v in cfg.VARIANTS}
    for v, s in pooled.items():
        lo, hi = bootstrap_ci(s, sr)
        rows.append({"Target": f"Mean Net Sharpe ({v})", "Estimate": sr(s.values),
                     "CI Low": lo, "CI High": hi})
    for other in ("Static", "Gate-P"):
        common = pooled[main].index.intersection(pooled[other].index)
        g, o = pooled[main].reindex(common).values, pooled[other].reindex(common).values
        T = len(g)
        rng = np.random.default_rng(cfg.BOOT_SEED)
        idx = stationary_bootstrap_indices(T, cfg.CI_BLOCK_MONTHS, cfg.CI_B, rng)
        diffs = np.array([sr(g[idx[b]]) - sr(o[idx[b]]) for b in range(cfg.CI_B)])
        alpha = (1 - cfg.CI_LEVEL) / 2
        lo, hi = np.quantile(diffs, [alpha, 1 - alpha])
        rows.append({"Target": f"SR Diff ({main} minus {other})", "Estimate": sr(g) - sr(o),
                     "CI Low": float(lo), "CI High": float(hi)})
    return pd.DataFrame(rows)


def main(res: dict | None = None) -> dict:
    res = res or load_results()
    out = cfg.RESULTS_DIR
    tables = {
        "table1": table1_main(res),
        "table1_common": table1_main(res, start=common_start(res)),
        "table2": table2_sharpe_tests(res),
        "table3": table3_deflated(res),
        "table5": table5_subperiods(res),
    }
    tables["table1"].to_csv(out / "table1_main_results.csv", index=False, float_format="%.6f")
    tables["table1_common"].to_csv(out / "table1b_common_period.csv", index=False, float_format="%.6f")
    tables["table2"].to_csv(out / "table2_sharpe_tests.csv", index=False, float_format="%.6f")
    tables["table3"].to_csv(out / "table3_deflated_sr.csv", index=False, float_format="%.6f")
    tables["table5"].to_csv(out / "table5_subperiods.csv", index=False, float_format="%.6f")

    rob = res.get("robustness", {})
    if rob:
        rob["alt_distances"].to_csv(out / "table6_alt_distances.csv", float_format="%.6f")
        rob["delta_sensitivity"].to_csv(out / "table7_delta_sensitivity.csv", float_format="%.6f")
        rob["lookback_sensitivity"].to_csv(out / "table8_lookback_sensitivity.csv", float_format="%.6f")
        rob["vol_proxy"]["r2"].to_csv(out / "table9_vol_proxy_r2.csv", float_format="%.6f")
        rob["vol_proxy"]["performance"].to_csv(out / "table10_vol_gate_performance.csv", float_format="%.6f")
        if "bps_validation" in rob:
            rob["bps_validation"]["summary"].to_csv(out / "table11_bps_validation.csv", header=["value"],
                                                    float_format="%.6f")
    tables["table12"] = pd.DataFrame({p: g["delta"].describe()[["mean", "std", "min", "max"]]
                                      for p, g in res["gate_r"].items()}).T
    tables["table12"].to_csv(out / "table12_gate_r_delta_by_pair.csv", float_format="%.6f")

    tables["table13"] = table13_bootstrap_ci(res)
    tables["table13"].to_csv(out / "table13_bootstrap_ci.csv", index=False, float_format="%.6f")

    tables["table14"] = robustness.cost_sensitivity(res)
    tables["table14"].to_csv(out / "table14_cost_sensitivity.csv", index=False, float_format="%.6f")
    return tables


if __name__ == "__main__":
    main()
