# QRD-2027: Disagreement-Gated Portfolio Blending

Backtest code for the paper *Disagreement-Gated Portfolio Blending* (Nifty 50 and Nifty 100, 2008–2026).

Each month we hold `w = δ·w_A + (1-δ)·w_R`, a blend of an optimised ("aggressive") portfolio `w_A`
and a naive ("robust") one `w_R`. The blend weight δ comes from how much the two disagree compared with
how much the optimiser disagrees with *itself* under bootstrap resampling:

- cross-disagreement `D² = d'Md`, with `d = w_A − w_R` and `M` the Ledoit–Wolf covariance
- self-disagreement `V` = bootstrap variance of `d` measured in the same metric
- **Gate-R:** `δ = max(0, 1 − V/D²)`. Trust the optimiser only as far as its bet exceeds its own noise.

## Quick start

```bash
pip install -r requirements.txt          # Python 3.10+
python -m pytest -q                      # unit tests, synthetic data, ~15 s
python run_backtest.py                   # full run: downloads data, ~minutes first time, then cached
QRD_UNIVERSE=nifty100 python run_backtest.py   # same for Nifty 100 -> results/nifty100/, figures/nifty100/
```

`gate_r/` holds an independent second implementation used to cross-check the main results
(see [gate_r/README_RUN.md](gate_r/README_RUN.md)).

For the Monte Carlo study (paper §4), run `python montecarlo.py`, which writes Tables A–C to `results/`.

Outputs: tables in `results/`, figures in `figures/`. To rebuild them from the saved pickle without
re-running the backtest, use `python generate_tables.py` and `python generate_figures.py`.

## Repository layout

| Path | Contents |
|---|---|
| `config.py` | All parameters (dates, windows, costs, gate settings). Change things here. |
| `data_loader.py`, `strategies.py`, `disagreement_gate.py`, `backtest.py` | Data, weighting rules, gate, simulation |
| `robustness.py`, `metrics.py` | Sensitivity tests, Sharpe tests, deflated Sharpe |
| `generate_tables.py`, `generate_figures.py` | Paper tables and figures |
| `tests/` | Invariants of the gate maths |
| `docs/` | Architecture, research protocol, development workflow |

## Documentation

Start at [docs/README.md](docs/README.md).

## Contributing

Branch from `main` as `feature/<topic>` or `fix/<topic>`, run the tests, and open a PR for review.
Rules that every change must keep: no look-ahead, valid long-only weights, constants only in
`config.py`, and a test for every behaviour change. See [docs/research-protocol.md](docs/research-protocol.md).
