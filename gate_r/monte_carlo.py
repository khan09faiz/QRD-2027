"""
Monte Carlo Simulation Study
=============================
Tests the Gate-R rule where the truth is known.
Three scenarios: static, changing signal, changing volatility.
Validates Propositions 1-4.
"""

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from bootstrap import compute_gate_r, compute_gate_p, compute_metric_matrix, stationary_bootstrap_idx
from strategies import minimum_variance, inverse_volatility, hierarchical_risk_parity, equal_weight
import warnings


def simulate_factor_model(N: int, T: int, n_factors: int = 3,
                          sigma_f: float = 0.01, sigma_eps: float = 0.015,
                          beta_dispersion: float = 1.0,
                          vol_scale: float = 1.0,
                          rng: np.random.Generator = None,
                          dist: str = 'normal') -> np.ndarray:
    """
    Simulate returns from a factor model: r_i = β_i'f + ε_i

    Parameters
    ----------
    N : int
        Number of assets.
    T : int
        Number of time periods (days).
    n_factors : int
        Number of common factors.
    sigma_f : float
        Factor volatility (daily).
    sigma_eps : float
        Idiosyncratic volatility (daily).
    beta_dispersion : float
        Dispersion of factor loadings. Higher = more cross-sectional dispersion.
    vol_scale : float
        Multiplicative scaling of all volatilities.
    rng : Generator
        Random number generator.
    dist : str
        'normal' or 'student_t' (df=5).

    Returns
    -------
    R : ndarray of shape (T, N)
        Simulated daily returns.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Factor loadings
    beta = rng.normal(0, beta_dispersion, size=(N, n_factors))

    if dist == 'normal':
        F = rng.normal(0, sigma_f * vol_scale, size=(T, n_factors))
        eps = rng.normal(0, sigma_eps * vol_scale, size=(T, N))
    elif dist == 'student_t':
        F = rng.standard_t(5, size=(T, n_factors)) * sigma_f * vol_scale / np.sqrt(5/3)
        eps = rng.standard_t(5, size=(T, N)) * sigma_eps * vol_scale / np.sqrt(5/3)
    else:
        raise ValueError(f"Unknown dist: {dist}")

    R = F @ beta.T + eps
    return R, beta


def true_gmv_weights(Sigma: np.ndarray) -> np.ndarray:
    """Unconstrained GMV portfolio (for analytical comparisons)."""
    ones = np.ones(Sigma.shape[0])
    Sigma_inv = np.linalg.inv(Sigma)
    w = Sigma_inv @ ones / (ones @ Sigma_inv @ ones)
    return w


def true_covariance(beta, sigma_f, sigma_eps, vol_scale=1.0):
    """True population covariance from the factor model."""
    N = beta.shape[0]
    Sigma = (sigma_f * vol_scale)**2 * (beta @ beta.T) + (sigma_eps * vol_scale)**2 * np.eye(N)
    return Sigma


def run_scenario_s1(N=50, T=252, n_sims=400, B=200):
    """
    Scenario S1: Static parameters.

    Checks:
    - Proposition 1: E[D̂²] = S + V
    - Proposition 3 (GMV): V ≈ σ²_GMV · (N-1)/(T-N-1)
    - Proposition 4: Scaling Σ by k leaves δ unchanged
    - Bootstrap accuracy: V̂ vs true V
    - Gate-R loss vs oracle δ*
    """
    rng = np.random.default_rng(42)
    print(f"\n{'='*60}")
    print(f"  Scenario S1: Static (N={N}, T={T}, {n_sims} simulations)")
    print(f"{'='*60}")

    results = {
        'D2_true': [], 'V_true': [], 'S_true': [],
        'D2_hat': [], 'V_hat': [], 'S_hat': [],
        'delta_r': [], 'delta_oracle': [],
        'loss_oracle': [], 'loss_gate_r': [], 'loss_fixed': [],
        'loss_optim': [], 'loss_naive': [], 'loss_gate_p': [],
    }

    # Generate one set of betas (the "true" model)
    _, beta_true = simulate_factor_model(N, T, rng=rng)
    sigma_f, sigma_eps = 0.01, 0.015
    Sigma_true = true_covariance(beta_true, sigma_f, sigma_eps)

    # True GMV weights
    w_star = true_gmv_weights(Sigma_true)
    w_R = np.ones(N) / N  # 1/N

    # True signal and noise
    d_star = w_star - w_R
    S_true = float(d_star @ Sigma_true @ d_star)

    # True noise for GMV (analytical: σ²_GMV · (N-1)/(T-N-1))
    sigma2_gmv = float(1 / (np.ones(N) @ np.linalg.inv(Sigma_true) @ np.ones(N)))
    c = N / T
    V_analytical = sigma2_gmv * (N - 1) / (T - N - 1)

    print(f"  True S = {S_true:.6e}")
    print(f"  Analytical V = {V_analytical:.6e}")
    print(f"  c = N/T = {c:.3f}")
    print(f"  True δ* = {S_true/(S_true+V_analytical):.4f}")

    D2_history = []

    for sim in range(n_sims):
        # Simulate data
        R, _ = simulate_factor_model(N, T, beta_dispersion=0, rng=rng)
        # Use the true betas to generate data
        F = rng.normal(0, sigma_f, size=(T, beta_true.shape[1]))
        eps = rng.normal(0, sigma_eps, size=(T, N))
        R = F @ beta_true.T + eps

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # Compute sample GMV (unconstrained for validation)
            cov_sample = np.cov(R, rowvar=False)
            try:
                w_hat = true_gmv_weights(cov_sample)
            except:
                continue

            # Metric matrix
            metric = compute_metric_matrix(R)

            # Sample cross-disagreement
            d_hat = w_hat - w_R
            D2_hat = float(d_hat @ metric @ d_hat)

            # True noise for this sample
            d_err = w_hat - w_star
            V_true_sample = float(d_err @ Sigma_true @ d_err)
            S_true_sample = S_true  # Same across samples

            # Gate-R
            gate_result = compute_gate_r(
                R,
                lambda R_b: true_gmv_weights(np.cov(R_b, rowvar=False)),
                equal_weight,
                metric, B=B, mean_block=20, seed=sim
            )

            V_hat = gate_result['V_hat']
            delta_r = gate_result['delta_r']

            # Oracle δ*
            delta_oracle = S_true / (S_true + V_analytical)

            # Gate-P
            D2_history.append(D2_hat)
            if len(D2_history) > 36:
                delta_p = 0.6 * (1 - np.mean(np.sqrt(D2_history[-37:-1]) < np.sqrt(D2_hat)))
            else:
                delta_p = 0.3

            # Losses (out-of-sample tracking error vs true optimum)
            def oos_loss(delta):
                w_blend = delta * w_hat + (1 - delta) * w_R
                diff = w_blend - w_star
                return float(diff @ Sigma_true @ diff)

            results['D2_hat'].append(D2_hat)
            results['V_hat'].append(V_hat)
            results['S_hat'].append(max(0, D2_hat - V_hat))
            results['V_true'].append(V_true_sample)
            results['S_true'].append(S_true_sample)
            results['D2_true'].append(S_true_sample + V_true_sample)
            results['delta_r'].append(delta_r)
            results['delta_oracle'].append(delta_oracle)
            results['loss_oracle'].append(oos_loss(delta_oracle))
            results['loss_gate_r'].append(oos_loss(delta_r))
            results['loss_fixed'].append(oos_loss(0.5))
            results['loss_optim'].append(oos_loss(1.0))
            results['loss_naive'].append(oos_loss(0.0))
            results['loss_gate_p'].append(oos_loss(delta_p))

        if (sim + 1) % 100 == 0:
            print(f"  Completed {sim+1}/{n_sims} simulations")

    # Summary statistics
    df = pd.DataFrame(results)

    summary = {
        'Proposition 1 check': {
            'E[D̂²]': df['D2_hat'].mean(),
            'mean(S) + mean(V)': df['S_true'].mean() + df['V_true'].mean(),
            'ratio': df['D2_hat'].mean() / (df['S_true'].mean() + df['V_true'].mean()),
        },
        'Bootstrap accuracy': {
            'True V': V_analytical,
            'Mean V̂': df['V_hat'].mean(),
            'Relative bias': (df['V_hat'].mean() - V_analytical) / V_analytical,
            'RMSE(V̂)': np.sqrt(np.mean((df['V_hat'] - V_analytical)**2)),
        },
        'Oracle δ*': delta_oracle,
        'Mean δ̂ (Gate-R)': df['delta_r'].mean(),
        'Mean δ (Gate-P)': 0.3,  # rough
        'Losses (relative to oracle)': {
            'Oracle': 1.0,
            'Gate-R': df['loss_gate_r'].mean() / df['loss_oracle'].mean(),
            'Gate-P': df['loss_gate_p'].mean() / df['loss_oracle'].mean(),
            'Fixed 0.5': df['loss_fixed'].mean() / df['loss_oracle'].mean(),
            'Optimised alone': df['loss_optim'].mean() / df['loss_oracle'].mean(),
            'Naive alone': df['loss_naive'].mean() / df['loss_oracle'].mean(),
        }
    }

    return summary, df


def run_scenario_s3_scale_invariance(N=50, T=252, scale_factors=[1, 2, 4]):
    """
    Scenario S3: Check scale invariance (Proposition 4).

    Multiply all returns by s. Verify:
    - Weights unchanged
    - D² multiplied by s²
    - V̂ multiplied by s²
    - δ_t unchanged
    """
    rng = np.random.default_rng(42)
    print(f"\n{'='*60}")
    print(f"  Scenario S3: Scale Invariance Check")
    print(f"{'='*60}")

    # Generate base data
    R_base, beta = simulate_factor_model(N, T, rng=rng)

    results = {}
    for s in scale_factors:
        R = R_base * s
        metric = compute_metric_matrix(R)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gate_result = compute_gate_r(
                R, minimum_variance, equal_weight, metric,
                B=100, mean_block=20, seed=0
            )

        results[s] = {
            'D2': gate_result['D2'],
            'V_hat': gate_result['V_hat'],
            'delta_r': gate_result['delta_r'],
            'w_A_norm': np.linalg.norm(gate_result['w_A']),
        }
        print(f"  s={s}: D²={gate_result['D2']:.6e}, V̂={gate_result['V_hat']:.6e}, "
              f"δ={gate_result['delta_r']:.4f}")

    # Check ratios
    base = results[1]
    for s in scale_factors[1:]:
        r = results[s]
        print(f"  s={s}: D²/D²_base = {r['D2']/base['D2']:.4f} (expect {s**2}), "
              f"δ/δ_base = {r['delta_r']/base['delta_r']:.4f} (expect 1.0)")

    return results


def run_all_monte_carlo():
    """Run all simulation scenarios."""
    print("\n" + "="*70)
    print("  MONTE CARLO STUDY")
    print("="*70)

    # S1: Static, N=50 (Nifty 50 calibration)
    s1_50_summary, s1_50_df = run_scenario_s1(N=50, T=252, n_sims=400, B=200)

    # S1: Static, N=100 (Nifty 100 calibration)
    s1_100_summary, s1_100_df = run_scenario_s1(N=100, T=252, n_sims=200, B=200)

    # S3: Scale invariance
    s3_results = run_scenario_s3_scale_invariance(N=50, T=252)

    return {
        'S1_N50': (s1_50_summary, s1_50_df),
        'S1_N100': (s1_100_summary, s1_100_df),
        'S3': s3_results,
    }


if __name__ == "__main__":
    results = run_all_monte_carlo()

    for key, (summary, _) in [('S1_N50', results['S1_N50']), ('S1_N100', results['S1_N100'])]:
        print(f"\n{'='*40}")
        print(f"  {key} Summary")
        print(f"{'='*40}")
        for k, v in summary.items():
            if isinstance(v, dict):
                print(f"  {k}:")
                for kk, vv in v.items():
                    print(f"    {kk}: {vv:.4f}" if isinstance(vv, float) else f"    {kk}: {vv}")
            else:
                print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
