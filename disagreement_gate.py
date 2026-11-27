"""Disagreement measures between aggressive and robust weights, and the gate.

The gate sets the weight on the aggressive portfolio:
    w_t = δ_t · w_A + (1 − δ_t) · w_R,   δ_t = δ_max · (1 − p_t),
where p_t is the percentile rank of today's disagreement D_t within its trailing
history. High disagreement -> lean on the robust (naive) portfolio.
"""
from __future__ import annotations

import numpy as np


def mahalanobis_distance(w_a, w_r, cov) -> float:
    """Covariance-weighted distance sqrt(Δw' Σ Δw).

    In weight space the natural metric is Σ (weights are dual to returns, whose
    metric is Σ⁻¹), so this is the Mahalanobis norm of the weight difference and
    equals the ex-ante tracking error between the two portfolios (daily units).
    """
    d = np.asarray(w_a, float) - np.asarray(w_r, float)
    return float(np.sqrt(max(d @ np.asarray(cov) @ d, 0.0)))


def euclidean_distance(w_a, w_r) -> float:
    return float(np.linalg.norm(np.asarray(w_a, float) - np.asarray(w_r, float)))


def cosine_dissimilarity(w_a, w_r) -> float:
    a, r = np.asarray(w_a, float), np.asarray(w_r, float)
    denom = np.linalg.norm(a) * np.linalg.norm(r)
    return float(1.0 - (a @ r) / denom) if denom > 0 else 0.0


def percentile_rank(history, current: float) -> float:
    """Mid-rank percentile of `current` within `history` (in [0, 1])."""
    h = np.asarray(history, float)
    h = h[np.isfinite(h)]
    if h.size == 0:
        return 0.5
    return float((np.sum(h < current) + 0.5 * np.sum(h == current)) / h.size)


def compute_gate(d_history: list, d_current: float, delta_max: float) -> float:
    """δ_t = δ_max · (1 − p_t), p_t = percentile rank of d_current vs d_history."""
    p_t = percentile_rank(d_history, d_current)
    return float(delta_max * (1.0 - p_t))


def blend_weights(w_a, w_r, delta_t: float) -> np.ndarray:
    """δ_t on the aggressive portfolio, (1 − δ_t) on the robust one."""
    return delta_t * np.asarray(w_a, float) + (1.0 - delta_t) * np.asarray(w_r, float)


DISTANCES = {
    "mahalanobis": lambda a, r, cov: mahalanobis_distance(a, r, cov),
    "euclidean": lambda a, r, cov: euclidean_distance(a, r),
    "cosine": lambda a, r, cov: cosine_dissimilarity(a, r),
}
