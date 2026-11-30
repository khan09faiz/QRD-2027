"""
Main Runner: Gate-R Backtest + Monte Carlo + Tables + Figures
=============================================================
Run this to generate all results for the paper.

Usage:
    python run_all.py --mode monte_carlo    # Run Monte Carlo only
    python run_all.py --mode backtest       # Run empirical backtest only
    python run_all.py --mode all            # Run everything
"""

import argparse
import os
import sys
import json
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from config import RESULTS_DIR, FIGURES_DIR, SUBPERIODS
from monte_carlo import run_all_monte_carlo
from metrics import compute_metrics, ledoit_wolf_sharpe_test, deflated_sharpe_ratio, vol_proxy_regression


def run_monte_carlo():
    """Run Monte Carlo study and save results."""
    print("\n" + "="*70)
    print("  STAGE 1: MONTE CARLO SIMULATION")
    print("="*70)

    results = run_all_monte_carlo()

    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Table A: Bootstrap accuracy
    rows_a = []
    for key in ['S1_N50', 'S1_N100']:
        summary, df = results[key]
        N = 50 if '50' in key else 100
        ba = summary['Bootstrap accuracy']
        rows_a.append({
            'N': N, 'c': N/252,
            'True V': ba['True V'],
            'Mean V̂': ba['Mean V̂'],
            'Relative bias': ba['Relative bias'],
            'RMSE': ba['RMSE(V̂)'],
        })

    table_a = pd.DataFrame(rows_a)
    table_a.to_csv(os.path.join(RESULTS_DIR, 'table_A_bootstrap_accuracy.csv'), index=False)
    print(f"\n  Table A saved: Bootstrap accuracy")
    print(table_a.to_string(index=False))

    # Table B: Losses relative to oracle
    rows_b = []
    for key in ['S1_N50', 'S1_N100']:
        summary, df = results[key]
        N = 50 if '50' in key else 100
        losses = summary['Losses (relative to oracle)']
        row = {'N': N, 'c': N/252}
        row.update(losses)
        rows_b.append(row)

    table_b = pd.DataFrame(rows_b)
    table_b.to_csv(os.path.join(RESULTS_DIR, 'table_B_losses.csv'), index=False)
    print(f"\n  Table B saved: Losses relative to oracle")
    print(table_b.to_string(index=False))

    # Scale invariance check
    s3 = results['S3']
    print(f"\n  Scale Invariance (Proposition 4):")
    for s, r in s3.items():
        print(f"    s={s}: δ = {r['delta_r']:.4f}")

    # Save full simulation data
    for key in ['S1_N50', 'S1_N100']:
        _, df = results[key]
        df.to_csv(os.path.join(RESULTS_DIR, f'monte_carlo_{key}.csv'), index=False)

    print("\n  Monte Carlo complete!")
    return results


def run_backtest():
    """Run empirical backtest and generate all tables."""
    print("\n" + "="*70)
    print("  STAGE 2: EMPIRICAL BACKTEST")
    print("="*70)

    from data_loader import load_nifty50, load_nifty100, load_india_vix
    import pickle
    from backtest import BacktestEngine

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Load data
    print("\n  Loading Nifty 50 data...")
    prices_50 = load_nifty50()

    print("\n  Loading Nifty 100 data...")
    prices_100 = load_nifty100()
    vix = load_india_vix()

    all_results = {}

    # Run backtests
    for prices, name in [(prices_50, "nifty50"), (prices_100, "nifty100")]:
        print(f"\n{'='*60}")
        print(f"  BACKTEST: {name.upper()}")
        print(f"{'='*60}")

        engine = BacktestEngine(prices, universe_name=name, vix=vix)
        results = engine.run()
        all_results[name] = results
        with open(os.path.join(RESULTS_DIR, f'backtest_raw_{name}.pkl'), 'wb') as f:
            pickle.dump(results, f)
        save_series(results, name)

        # Generate performance tables
        generate_tables(results, name)

    # Cross-universe comparison
    generate_cross_universe_tables(all_results)

    # Generate figures
    generate_figures(all_results)

    print("\n  Backtest complete!")
    return all_results


RULES = ['Optimised', 'Naive', 'Fixed_0.5', 'Matched_avg', 'Gate_R', 'Gate_P']
RULE_LABELS = {
    'Optimised': 'Optimised alone',
    'Naive': 'Naive alone',
    'Fixed_0.5': 'Fixed blend (δ=0.5)',
    'Matched_avg': 'Matched-avg blend (δ=mean δ_R)',
    'Gate_R': 'Gate-R (ratio)',
    'Gate_P': 'Gate-P (percentile)',
}


def save_series(results: dict, universe: str):
    """Save monthly net returns and gate series for every pair."""
    ret_cols, gate_cols = {}, {}
    for pair_key, pr in results.items():
        if not pr:
            continue
        idx = pd.DatetimeIndex(pr['dates'])
        for rule in RULES:
            ret_cols[(pair_key, rule)] = pd.Series(pr['returns_net'][rule], index=idx)
        for k in ['delta_r', 'delta_p', 'D2', 'V_hat', 'S_hat', 'n_assets', 'rv21', 'vix']:
            gate_cols[(pair_key, k)] = pd.Series(pr[k], index=idx)
    pd.DataFrame(ret_cols).to_csv(os.path.join(RESULTS_DIR, f'monthly_returns_net_{universe}.csv'))
    pd.DataFrame(gate_cols).to_csv(os.path.join(RESULTS_DIR, f'gate_series_{universe}.csv'))


def _ols(y, X_cols):
    """OLS of y on [1, X_cols] with Newey-West (lag 6) SEs. Returns R², betas, t-stats."""
    from scipy import stats as _st
    X = np.column_stack([np.ones(len(y))] + list(X_cols))
    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
    X, y = X[mask], y[mask]
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    R2 = 1 - (e @ e) / np.sum((y - y.mean())**2)
    XtXi = np.linalg.inv(X.T @ X)
    L = 6
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, L + 1):
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += (1 - l / (L + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    t = beta / se
    p = 2 * (1 - _st.t.cdf(np.abs(t), df=n - k))
    return dict(R2=R2, beta=beta, t=t, p=p, n=n)


def generate_tables(results: dict, universe: str):
    """Generate all result tables for one universe."""
    from scipy import stats as _st

    rules = RULES
    rule_labels = RULE_LABELS
    n_trials = sum(1 for pr in results.values() if pr) * len(rules)

    # Table 2/4: Main performance results
    rows = []
    for pair_key, pair_results in results.items():
        if not pair_results:
            continue
        for rule in rules:
            if rule not in pair_results['returns_net']:
                continue
            metrics = compute_metrics(
                pair_results['returns_net'][rule],
                pair_results['returns_gross'].get(rule),
                pair_results['turnover'].get(rule),
            )
            r_arr = np.array(pair_results['returns_net'][rule])
            rows.append({
                'Pair': pair_key,
                'Rule': rule_labels.get(rule, rule),
                **metrics,
                '_skew': _st.skew(r_arr), '_kurt': _st.kurtosis(r_arr),
                'N months': len(r_arr),
            })

    if rows:
        table_main = pd.DataFrame(rows)
        # Deflated Sharpe: N = all strategy-rule configurations in this
        # universe, V[SR] = their cross-sectional variance.
        sr_sd = table_main['Sharpe'].std(ddof=1)
        table_main['DSR'] = [
            deflated_sharpe_ratio(r.Sharpe, n_trials, r['N months'], r._skew, r._kurt, sr_sd)
            for _, r in table_main.iterrows()]
        table_main = table_main.drop(columns=['_skew', '_kurt'])
        fname = f'table_main_{universe}.csv'
        table_main.to_csv(os.path.join(RESULTS_DIR, fname), index=False)
        print(f"\n  Saved {fname} ({len(rows)} rows)")

    # Table 3: Sharpe ratio tests (Gate-R vs each alternative)
    rows_test = []
    for pair_key, pair_results in results.items():
        if not pair_results or 'Gate_R' not in pair_results['returns_net']:
            continue
        r_gate = np.array(pair_results['returns_net']['Gate_R'])
        for rule in ['Optimised', 'Naive', 'Fixed_0.5', 'Matched_avg', 'Gate_P']:
            if rule not in pair_results['returns_net']:
                continue
            r_alt = np.array(pair_results['returns_net'][rule])
            test = ledoit_wolf_sharpe_test(r_gate, r_alt)
            rows_test.append({
                'Pair': pair_key,
                'Comparison': f'Gate-R vs {rule_labels.get(rule, rule)}',
                'SR Gate-R': test.get('SR_1', np.nan),
                'SR Alt': test.get('SR_2', np.nan),
                'Diff': test.get('diff', np.nan),
                'z-stat': test['z'],
                'p-value': test['p_value'],
            })

    if rows_test:
        table_tests = pd.DataFrame(rows_test)
        fname = f'table_sharpe_tests_{universe}.csv'
        table_tests.to_csv(os.path.join(RESULTS_DIR, fname), index=False)
        print(f"  Saved {fname}")

    # Table 5: Average δ by strategy pair
    rows_delta = []
    for pair_key, pair_results in results.items():
        if not pair_results:
            continue
        rows_delta.append({
            'Pair': pair_key,
            'Mean δ_R': np.mean(pair_results['delta_r']),
            'Std δ_R': np.std(pair_results['delta_r']),
            'Min δ_R': np.min(pair_results['delta_r']),
            'Max δ_R': np.max(pair_results['delta_r']),
            'Mean δ_P': np.mean(pair_results['delta_p']),
            'Mean D²': np.mean(pair_results['D2']),
            'Mean V̂': np.mean(pair_results['V_hat']),
            'Mean Ŝ': np.mean(pair_results['S_hat']),
        })

    if rows_delta:
        table_delta = pd.DataFrame(rows_delta)
        fname = f'table_delta_summary_{universe}.csv'
        table_delta.to_csv(os.path.join(RESULTS_DIR, fname), index=False)
        print(f"  Saved {fname}")

    # Table 6: Volatility proxy regressions (H3)
    # Dependent: δ_R, δ_P, D = sqrt(D²). Regressors: 21-day realised vol of
    # the EW universe and India VIX (from Mar 2008), alone and jointly.
    # Newey-West (6 lags) t-stats.
    rows_vol = []
    for pair_key, pair_results in results.items():
        if not pair_results:
            continue
        rv = np.array(pair_results['rv21'], dtype=float)
        vx = np.array(pair_results['vix'], dtype=float)
        deps = {
            'delta_R': np.array(pair_results['delta_r'], dtype=float),
            'delta_P': np.array(pair_results['delta_p'], dtype=float),
            'D': np.sqrt(np.array(pair_results['D2'], dtype=float)),
        }
        for dep_name, y in deps.items():
            for spec, Xc in [('RV', [rv]), ('VIX', [vx]), ('RV+VIX', [rv, vx])]:
                o = _ols(y, Xc)
                row = {'Pair': pair_key, 'Dependent': dep_name, 'Regressors': spec,
                       'R2': o['R2'], 'N': o['n']}
                names = spec.split('+')
                for j, nm in enumerate(names):
                    row[f'coef_{nm}'] = o['beta'][j + 1]
                    row[f't_{nm}'] = o['t'][j + 1]
                    row[f'p_{nm}'] = o['p'][j + 1]
                rows_vol.append(row)

    if rows_vol:
        table_vol = pd.DataFrame(rows_vol)
        fname = f'table_vol_proxy_{universe}.csv'
        table_vol.to_csv(os.path.join(RESULTS_DIR, fname), index=False)
        print(f"  Saved {fname}")

    # Table 9: Sub-period analysis
    rows_sub = []
    for pair_key, pair_results in results.items():
        if not pair_results:
            continue
        dates = pd.DatetimeIndex(pair_results['dates'])
        for period_name, (start, end) in SUBPERIODS.items():
            mask = (dates >= start) & (dates <= end)
            if mask.sum() < 6:
                continue
            for rule in RULES:
                r = np.array(pair_results['returns_net'][rule])
                r_sub = r[mask]
                if len(r_sub) < 6:
                    continue
                m = compute_metrics(list(r_sub))
                rows_sub.append({
                    'Pair': pair_key,
                    'Period': period_name,
                    'Rule': rule_labels.get(rule, rule),
                    'Sharpe': m['Sharpe'],
                    'Ann. Return': m['Ann. Return'],
                    'Ann. Vol': m['Ann. Vol'],
                    'Max DD': m['Max DD'],
                })

    if rows_sub:
        table_sub = pd.DataFrame(rows_sub)
        fname = f'table_subperiods_{universe}.csv'
        table_sub.to_csv(os.path.join(RESULTS_DIR, fname), index=False)
        print(f"  Saved {fname}")


def generate_cross_universe_tables(all_results: dict):
    """Compare Nifty 50 vs Nifty 100 results."""
    # H4: Gains larger for Nifty 100 (higher c)
    rows = []
    for universe in ['nifty50', 'nifty100']:
        if universe not in all_results:
            continue
        for pair_key, pair_results in all_results[universe].items():
            if not pair_results:
                continue
            m_gate = compute_metrics(pair_results['returns_net'].get('Gate_R', []))
            m_fixed = compute_metrics(pair_results['returns_net'].get('Fixed_0.5', []))
            m_opt = compute_metrics(pair_results['returns_net'].get('Optimised', []))
            m_match = compute_metrics(pair_results['returns_net'].get('Matched_avg', []))
            m_naive = compute_metrics(pair_results['returns_net'].get('Naive', []))

            rows.append({
                'Universe': universe,
                'Pair': pair_key,
                'Sharpe Gate-R': m_gate.get('Sharpe', np.nan),
                'Sharpe Fixed': m_fixed.get('Sharpe', np.nan),
                'Sharpe Optimised': m_opt.get('Sharpe', np.nan),
                'Sharpe Naive': m_naive.get('Sharpe', np.nan),
                'Sharpe Matched-avg': m_match.get('Sharpe', np.nan),
                'Gate-R minus Matched-avg': m_gate.get('Sharpe', 0) - m_match.get('Sharpe', 0),
                'Gate-R minus Naive': m_gate.get('Sharpe', 0) - m_naive.get('Sharpe', 0),
                'Mean N': np.mean(pair_results.get('n_assets', [np.nan])),
                'Gate-R minus Fixed': m_gate.get('Sharpe', 0) - m_fixed.get('Sharpe', 0),
                'Gate-R minus Optimised': m_gate.get('Sharpe', 0) - m_opt.get('Sharpe', 0),
                'Mean δ_R': np.mean(pair_results.get('delta_r', [0])),
            })

    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(os.path.join(RESULTS_DIR, 'table_cross_universe.csv'), index=False)
        print(f"\n  Saved table_cross_universe.csv")


def generate_figures(all_results: dict):
    """Generate all figures for the paper."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({
            'font.size': 11, 'axes.titlesize': 13, 'figure.dpi': 150,
            'figure.figsize': (12, 6),
        })
    except ImportError:
        print("  WARNING: matplotlib not available, skipping figures")
        return

    for universe, results in all_results.items():
        # Pick the best pair for illustration (MinVar vs EW typically)
        demo_pair = None
        for pair_key in ['MinVar vs EW', 'MaxSharpe vs EW']:
            if pair_key in results and results[pair_key]:
                demo_pair = pair_key
                break

        if demo_pair is None:
            continue

        pair_results = results[demo_pair]
        dates = pd.DatetimeIndex(pair_results['dates'])

        # Figure 2: Decomposition of D² into V̂ and Ŝ
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

        D2 = np.array(pair_results['D2'])
        V_hat = np.array(pair_results['V_hat'])
        S_hat = np.array(pair_results['S_hat'])
        delta_r = np.array(pair_results['delta_r'])
        delta_p = np.array(pair_results['delta_p'])

        axes[0].fill_between(dates, 0, V_hat, alpha=0.5, label='Self-disagreement V̂ (noise)')
        axes[0].fill_between(dates, V_hat, D2, alpha=0.5, label='Signal Ŝ = D̂² − V̂')
        axes[0].set_ylabel('Disagreement')
        axes[0].legend(loc='upper right')
        axes[0].set_title(f'Disagreement decomposition — {demo_pair} ({universe})')

        axes[1].plot(dates, delta_r, label='δ̂ (Gate-R)', linewidth=1.5)
        axes[1].plot(dates, delta_p, label='δ_P (Gate-P)', linewidth=1, alpha=0.7)
        axes[1].axhline(0.5, ls='--', color='gray', label='Fixed blend δ=0.5')
        axes[1].set_ylabel('Weight on optimiser')
        axes[1].legend(loc='upper right')

        # Cumulative returns
        for rule, label, lw in [('Gate_R', 'Gate-R', 2), ('Optimised', 'Optimised', 1.5),
                                 ('Fixed_0.5', 'Fixed 0.5', 1), ('Matched_avg', 'Matched-avg', 1), ('Naive', 'Naive', 1),
                                 ('Gate_P', 'Gate-P', 1)]:
            r = np.array(pair_results['returns_net'][rule])
            cum = np.cumprod(1 + r)
            axes[2].plot(dates, cum, label=f'{label}', linewidth=lw)
        axes[2].set_ylabel('Growth of ₹1 (net)')
        axes[2].set_yscale('log')
        axes[2].legend(loc='upper left')

        plt.tight_layout()
        fname = f'figure_decomposition_{universe}.png'
        plt.savefig(os.path.join(FIGURES_DIR, fname), bbox_inches='tight')
        plt.savefig(os.path.join(FIGURES_DIR, fname.replace('.png', '.pdf')), bbox_inches='tight')
        plt.close()
        print(f"  Saved {fname}")

        # Figure: Heatmap of Sharpe ratios
        rules = RULES
        rule_labels = ['Optimised', 'Naive', 'Fixed 0.5', 'Matched-avg', 'Gate-R', 'Gate-P']

        pairs = [k for k in results.keys() if results[k]]
        sharpe_matrix = np.zeros((len(pairs), len(rules)))

        for i, pair_key in enumerate(pairs):
            for j, rule in enumerate(rules):
                r = results[pair_key]['returns_net'].get(rule, [])
                if r:
                    m = compute_metrics(r)
                    sharpe_matrix[i, j] = m['Sharpe']

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(sharpe_matrix, cmap='Blues', aspect='auto')
        ax.set_xticks(range(len(rules)))
        ax.set_xticklabels(rule_labels, rotation=45, ha='right')
        ax.set_yticks(range(len(pairs)))
        ax.set_yticklabels(pairs)

        for i in range(len(pairs)):
            for j in range(len(rules)):
                ax.text(j, i, f'{sharpe_matrix[i,j]:.2f}', ha='center', va='center')

        ax.set_title(f'Net Sharpe ratio — {universe}')
        plt.colorbar(im, label='Net Sharpe')
        plt.tight_layout()
        fname = f'figure_sharpe_heatmap_{universe}.png'
        plt.savefig(os.path.join(FIGURES_DIR, fname), bbox_inches='tight')
        plt.close()
        print(f"  Saved {fname}")


def regenerate_from_pickles():
    """Rebuild all tables/figures from saved backtest_raw_*.pkl (no re-run)."""
    import pickle
    all_results = {}
    for name in ['nifty50', 'nifty100']:
        with open(os.path.join(RESULTS_DIR, f'backtest_raw_{name}.pkl'), 'rb') as f:
            all_results[name] = pickle.load(f)
        generate_tables(all_results[name], name)
    generate_cross_universe_tables(all_results)
    generate_figures(all_results)


def main():
    parser = argparse.ArgumentParser(description='Gate-R Backtest Pipeline')
    parser.add_argument('--mode', choices=['monte_carlo', 'backtest', 'all', 'tables'],
                        default='all', help='What to run')
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    if args.mode in ['monte_carlo', 'all']:
        mc_results = run_monte_carlo()

    if args.mode in ['backtest', 'all']:
        bt_results = run_backtest()

    if args.mode == 'tables':
        regenerate_from_pickles()

    print("\n" + "="*70)
    print("  ALL DONE")
    print("="*70)
    print(f"  Results: {RESULTS_DIR}/")
    print(f"  Figures: {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
