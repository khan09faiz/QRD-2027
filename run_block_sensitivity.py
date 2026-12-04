"""Gate-R block-length sensitivity -> results/[nifty100/]table15_block_length.csv.

Slow: one full bootstrap per block length in config.BOOT_BLOCK_GRID. Uses the cached
prices and weights; does not touch results/backtest_results.pkl or the bootstrap cache.
    python run_block_sensitivity.py
    QRD_UNIVERSE=nifty100 python run_block_sensitivity.py
"""
from __future__ import annotations

import logging
import time

import config as cfg
import robustness
from backtest import Backtest
from data_loader import load_prices
from run_backtest import build_pairs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("strategies").setLevel(logging.ERROR)
    t0 = time.time()
    bt = Backtest(load_prices(), build_pairs())
    table = robustness.run_block_length_sensitivity(bt)
    out = cfg.RESULTS_DIR / "table15_block_length.csv"
    table.to_csv(out, float_format="%.6f")
    logging.info("Wrote %s (%.0f s)", out, time.time() - t0)


if __name__ == "__main__":
    main()
