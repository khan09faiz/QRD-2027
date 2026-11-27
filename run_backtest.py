"""End-to-end driver: data -> backtest -> robustness -> tables -> figures -> summary."""
from __future__ import annotations

import logging
import pickle
import time

import pandas as pd

import config as cfg
import generate_figures
import generate_tables
import robustness
from backtest import Backtest
from data_loader import load_index, load_prices
from strategies import AGGRESSIVE, ROBUST


def setup_logging():
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=[
        logging.FileHandler(cfg.RESULTS_DIR / "backtest.log", mode="w"),
        logging.StreamHandler(),
    ])
    # Optimiser fallbacks go to the log file only; counts are printed in the summary.
    logging.getLogger("strategies").propagate = True
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    for h in logging.getLogger().handlers:
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
            h.setLevel(logging.INFO)
            h.addFilter(lambda r: r.name != "strategies")


def build_pairs():
    return [(f"{cfg.STRATEGY_LABELS[a.__name__]} vs {cfg.STRATEGY_LABELS[r.__name__]}", a, r)
            for a in AGGRESSIVE for r in ROBUST]


def save_csvs(res):
    out = cfg.RESULTS_DIR
    flat = lambda d: pd.DataFrame({f"{p}|{v}": s for (p, v), s in d.items()})  # noqa: E731
    flat(res["net"]).to_csv(out / "monthly_returns_net.csv", float_format="%.8f")
    flat(res["gross"]).to_csv(out / "monthly_returns_gross.csv", float_format="%.8f")
    flat(res["turnover"]).to_csv(out / "monthly_turnover.csv", float_format="%.8f")
    pd.concat({p: g for p, g in res["gate"].items()}, axis=1).to_csv(out / "gate_series.csv", float_format="%.8f")
    res["n_assets"].to_csv(out / "n_assets.csv", header=["n_assets"])


def main():
    setup_logging()
    log = logging.getLogger("run_backtest")
    t0 = time.time()

    prices = load_prices()
    index_prices = load_index()
    log.info("Prices: %d days x %d tickers (%s to %s)", *prices.shape,
             prices.index.min().date(), prices.index.max().date())

    pairs = build_pairs()
    bt = Backtest(prices, pairs)
    res = bt.run_full()
    log.info("Main backtest done (%.1fs)", time.time() - t0)

    res["robustness"] = {
        "delta_sensitivity": robustness.run_sensitivity_delta_max(bt, cfg.DELTA_MAX_GRID),
        "lookback_sensitivity": robustness.run_sensitivity_lookback(bt, cfg.LOOKBACK_GRID),
        "alt_distances": robustness.run_alternative_distances(bt),
        "vol_proxy": robustness.run_volatility_proxy_test(bt, prices, index_prices),
    }
    log.info("Robustness done (%.1fs)", time.time() - t0)

    with open(cfg.RESULTS_PICKLE, "wb") as f:
        pickle.dump(res, f)
    save_csvs(res)
    tables = generate_tables.main(res)
    generate_figures.main(res)

    print_summary(res, tables, bt)
    log.info("Finished in %.1fs", time.time() - t0)


def print_summary(res, tables, bt):
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    t1 = tables["table1"]
    print("\n" + "=" * 100)
    print(f"OOS: {bt.month_index[0].date()} to {bt.month_index[-1].date()} "
          f"({len(bt.month_index)} months) | universe {bt.returns.shape[1]} tickers, "
          f"{int(res['n_assets'].min())}-{int(res['n_assets'].max())} eligible per month")
    print(f"δ_max={cfg.DELTA_MAX}, H={cfg.LOOKBACK_H}m, TC round-trip={cfg.TC_ROUNDTRIP:.3%}, rf={cfg.RF_ANNUAL:.1%}")
    print(f"Optimiser fallbacks to EW: {res['fallbacks'] or 'none'}")
    print("=" * 100)

    print("\nNet Sharpe ratio by pair and variant:")
    piv = t1.pivot(index="Pair", columns="Variant", values="Net Sharpe")[cfg.VARIANTS]
    piv["Gated - best other"] = piv["Gated"] - piv[["Aggressive", "Robust", "Static"]].max(axis=1)
    print(piv.round(3).to_string())

    prim = t1[t1.Pair == cfg.PRIMARY_PAIR].set_index("Variant")
    print(f"\nPrimary pair ({cfg.PRIMARY_PAIR}):")
    print(prim.drop(columns="Pair").round(4).to_string())

    t2 = tables["table2"]
    sig = t2[t2["p-value"] < 0.05]
    print(f"\nLedoit-Wolf Sharpe tests: {len(sig)}/{len(t2)} comparisons significant at 5%")
    if len(sig):
        print(sig[["Pair", "Comparison", "SR Diff", "z", "p-value"]].round(3).to_string(index=False))

    t3 = tables["table3"]
    print("\nDeflated Sharpe (Gated variants, 40 trials):")
    print(t3[t3.Variant == "Gated"][["Pair", "SR (ann.)", "DSR"]].round(3).to_string(index=False))

    rob = res["robustness"]
    print("\nVol-proxy test — R² of D_t on realised vol + VIX proxy (mean across pairs): "
          f"{rob['vol_proxy']['r2']['R2'].mean():.3f}")
    print(rob["vol_proxy"]["performance"].round(3).to_string())
    print("\nδ_max sensitivity (gated net Sharpe):")
    print(rob["delta_sensitivity"].round(3).to_string())
    print("\nLookback sensitivity (gated net Sharpe):")
    print(rob["lookback_sensitivity"].round(3).to_string())
    print(f"\nResults in {cfg.RESULTS_DIR}/, figures in {cfg.FIGURES_DIR}/")


if __name__ == "__main__":
    main()
