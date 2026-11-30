---
description: Smoke-run the full pipeline with a small bootstrap, writing to data/quick/ so real results and caches are left alone
---
Run a reduced end-to-end backtest as a smoke test (about 2-3 minutes). Real `results/`, `figures/`
and the main caches must not be touched.

Run this from the repo root in the background, with output going to a file (it prints thousands
of SciPy warning lines, so never stream them into the conversation). `$ARGUMENTS` may set the
bootstrap size, default 10:

```bash
python -c "
import sys, config as cfg
q = cfg.DATA_DIR / 'quick'
for d in (q, q / 'results', q / 'figures'): d.mkdir(parents=True, exist_ok=True)
cfg.BOOT_B = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else 10
cfg.RESULTS_DIR, cfg.FIGURES_DIR = q / 'results', q / 'figures'
cfg.RESULTS_PICKLE = cfg.RESULTS_DIR / 'backtest_results.pkl'
cfg.WEIGHTS_CACHE, cfg.BOOT_CACHE = q / 'weights_cache.pkl', q / 'bootstrap_cache.pkl'
import run_backtest; run_backtest.main()
" $ARGUMENTS > data/quick_run.out 2>&1
```

When it finishes, read the output only through grep:
- `grep -E "Finished|Main backtest done|Optimiser fallbacks|OOS:|Traceback|Error" data/quick_run.out`
- `grep -A9 "Net Sharpe by pair" data/quick_run.out` and `grep -A7 "Mean Gate-R" data/quick_run.out`

Report wall time, fallbacks, the "Gate-R - best other" column and any errors. Flag NaN, δ outside
[0,1] or a traceback. With a small B the numbers are only a smoke test, not results.
Finally check `git status --short results figures` is empty.
