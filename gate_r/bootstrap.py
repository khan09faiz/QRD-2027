"""
Stationary Bootstrap and Self-Disagreement Estimation
=====================================================
Core of the Gate-R rule: measures how much the optimiser disagrees
with itself across bootstrap resamples of the estimation window.
"""

import numpy as np
from sklearn.covariance import LedoitWolf


def stationary_bootstrap_idx(T: int, mean_block: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate indices for one stationary bootstrap resample.

    Politis & Romano (1994): at each step, with probability 1/mean_block
    start a new block at a random position; otherwise continue the current block.
    Rows are resampled as whole days to preserve cross-asset correlations.

    Parameters
    ----------
    T : int
        Number of observations (days) in the window.
    mean_block : int
        Expected block length. 20 ≈ 1 trading month.
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    idx : ndarray of shape (T,)
        Bootstrap resample indices.
    """
    idx = np.empty(T, dtype=int)
    idx[0] = rng.integers(T)
    p_new = 1.0 / mean_block
    for t in range(1, T):
        if rng.random() < p_new:
            idx[t] = rng.integers(T)
        else:
            idx[t] = (idx[t - 1] + 1) % T
    return idx


def compute_gate_r(
    R: np.ndarray,
    optimiser_func,
    benchmark_func,
    metric_cov: np.ndarray,
    B: int = 200,
    mean_block: int = 20,
    seed: int = 42,
) -> dict:
    """
    Compute the Gate-R combining weight for one (optimiser, benchmark) pair.

    δ_t = max(0, 1 - V̂_t / D̂²_t)

    where:
    - D̂²_t = (w^A - w^R)' Σ̂ (w^A - w^R)   [cross-disagreement]
    - V̂_t  = mean_b (w^A_b - w̄^A)' Σ̂ (w^A_b - w̄^A)  [self-disagreement]

    Parameters
    ----------
    R : ndarray of shape (T, N)
        Daily excess returns in the estimation window.
    optimiser_func : callable
        Takes R (T×N) → weights (N,). Must handle edge cases.
    benchmark_func : callable
        Takes R (T×N) → weights (N,). For 1/N, ignores R.
    metric_cov : ndarray of shape (N, N)
        Ledoit-Wolf covariance estimate (the "metric matrix").
    B : int
        Number of bootstrap resamples.
    mean_block : int
        Mean block length for stationary bootstrap.
    seed : int
        Random seed.

    Returns
    -------
    result : dict with keys:
        'delta_r'   : float, the combining weight on the optimised portfolio
        'D2'        : float, cross-disagreement
        'V_hat'     : float, self-disagreement (noise estimate)
        'S_hat'     : float, estimated signal = max(0, D2 - V_hat)
        'w_A'       : ndarray, optimised weights
        'w_R'       : ndarray, benchmark weights
        'w_blend'   : ndarray, Gate-R blended weights
    """
    rng = np.random.default_rng(seed)
    T, N = R.shape

    # Compute optimised and benchmark weights
    w_A = optimiser_func(R)
    w_R = benchmark_func(R)

    # Cross-disagreement: D̂² = d' Σ̂ d
    d = w_A - w_R
    D2 = float(d @ metric_cov @ d)

    if D2 <= 1e-16:
        # Portfolios are identical → no blending needed
        return {
            'delta_r': 0.0, 'D2': D2, 'V_hat': 0.0, 'S_hat': 0.0,
            'w_A': w_A, 'w_R': w_R, 'w_blend': w_R.copy(),
        }

    # Bootstrap: re-run optimiser on B resamples
    # We also re-run benchmark for ERC (which depends on data)
    W_A = np.zeros((B, N))
    W_R = np.zeros((B, N))

    for b in range(B):
        idx = stationary_bootstrap_idx(T, mean_block, rng)
        R_b = R[idx]
        try:
            W_A[b] = optimiser_func(R_b)
            W_R[b] = benchmark_func(R_b)
        except Exception:
            # If optimisation fails on a resample, use the original
            W_A[b] = w_A
            W_R[b] = w_R

    # Self-disagreement: V̂ = mean_b ‖d_b - d̄‖²_Σ̂
    # where d_b = w^A_b - w^R_b, d̄ = mean of d_b
    D_boots = W_A - W_R                     # (B, N)
    D_bar = D_boots.mean(axis=0)             # (N,)
    dev = D_boots - D_bar                    # (B, N)
    # V̂ = mean of dev_b' Σ̂ dev_b
    V_hat = float(np.mean(np.einsum('bi,ij,bj->b', dev, metric_cov, dev)))

    # Gate-R weight
    delta_r = max(0.0, 1.0 - V_hat / D2)

    # Signal estimate
    S_hat = max(0.0, D2 - V_hat)

    # Blended weights
    w_blend = delta_r * w_A + (1.0 - delta_r) * w_R

    return {
        'delta_r': delta_r,
        'D2': D2,
        'V_hat': V_hat,
        'S_hat': S_hat,
        'w_A': w_A,
        'w_R': w_R,
        'w_blend': w_blend,
    }


def compute_gate_p(
    D2_t: float,
    D2_history: list,
    delta_max: float = 0.6,
    H: int = 36,
) -> float:
    """
    Compute the Gate-P (old percentile gate) combining weight.

    δ^P_t = δ_max · (1 - p_t)
    p_t = fraction of past H values of D that are < D_t

    Parameters
    ----------
    D2_t : float
        Current cross-disagreement (D²).
    D2_history : list of float
        Past values of D² (at least H values needed).
    delta_max : float
        Maximum weight on the optimised portfolio.
    H : int
        Lookback window in months.

    Returns
    -------
    delta_p : float
        Gate-P combining weight.
    """
    if len(D2_history) < H:
        return delta_max * 0.5  # Default when not enough history

    D_t = np.sqrt(D2_t)
    past_D = np.sqrt(np.array(D2_history[-H:]))
    p_t = np.mean(past_D < D_t)
    delta_p = delta_max * (1.0 - p_t)
    return delta_p


def compute_metric_matrix(R: np.ndarray) -> np.ndarray:
    """
    Compute the Ledoit-Wolf shrinkage covariance estimate.
    Used as the metric matrix for measuring disagreement.
    Shrinks toward a scaled identity target.

    Parameters
    ----------
    R : ndarray of shape (T, N)
        Daily returns.

    Returns
    -------
    Sigma_hat : ndarray of shape (N, N)
        Ledoit-Wolf covariance estimate.
    """
    lw = LedoitWolf()
    lw.fit(R)
    return lw.covariance_
