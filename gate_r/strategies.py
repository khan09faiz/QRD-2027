"""
Portfolio Optimisation Strategies
=================================
Five optimisers + two naive benchmarks.
All optimised portfolios are long-only and fully invested (w ≥ 0, 1'w = 1).
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
import warnings


# ═══════════════════════════════════════════════════════════════════════
# NAIVE BENCHMARKS
# ═══════════════════════════════════════════════════════════════════════

def equal_weight(R: np.ndarray) -> np.ndarray:
    """1/N portfolio. Ignores data."""
    N = R.shape[1]
    return np.ones(N) / N


def equal_risk_contribution(R: np.ndarray) -> np.ndarray:
    """
    Equal Risk Contribution (ERC) portfolio.
    Maillard, Roncalli & Teiletche (2010).
    Each asset contributes equally to total portfolio risk.

    Uses sample covariance. Long-only by construction.
    """
    N = R.shape[1]
    cov = np.cov(R, rowvar=False)

    def risk_budget_obj(w):
        sigma = np.sqrt(w @ cov @ w)
        if sigma < 1e-12:
            return 1e10
        marginal = cov @ w
        rc = w * marginal / sigma
        # Minimise sum of squared differences in risk contributions
        rc_target = sigma / N
        return np.sum((rc - rc_target) ** 2)

    w0 = np.ones(N) / N
    bounds = [(1e-6, 1.0)] * N
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(risk_budget_obj, w0, method='SLSQP',
                       bounds=bounds, constraints=constraints,
                       options={'maxiter': 1000, 'ftol': 1e-12})

    if res.success:
        w = np.maximum(res.x, 0)
        return w / w.sum()
    else:
        # Fallback to inverse volatility (a reasonable ERC approximation)
        return inverse_volatility(R)


# ═══════════════════════════════════════════════════════════════════════
# OPTIMISED STRATEGIES
# ═══════════════════════════════════════════════════════════════════════

def minimum_variance(R: np.ndarray) -> np.ndarray:
    """
    Long-only minimum variance portfolio using sample covariance.
    min w'Σw  s.t.  w ≥ 0, 1'w = 1
    """
    N = R.shape[1]
    cov = np.cov(R, rowvar=False)

    def obj(w):
        return w @ cov @ w

    def grad(w):
        return 2 * cov @ w

    w0 = np.ones(N) / N
    bounds = [(0.0, 1.0)] * N
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

    res = minimize(obj, w0, jac=grad, method='SLSQP',
                   bounds=bounds, constraints=constraints,
                   options={'maxiter': 1000, 'ftol': 1e-14})

    w = np.maximum(res.x, 0)
    return w / w.sum()


def lw_minimum_variance(R: np.ndarray) -> np.ndarray:
    """
    Long-only minimum variance using Ledoit-Wolf shrinkage covariance.
    Shrinks toward scaled identity (sklearn default).
    """
    N = R.shape[1]
    lw = LedoitWolf()
    lw.fit(R)
    cov = lw.covariance_

    def obj(w):
        return w @ cov @ w

    def grad(w):
        return 2 * cov @ w

    w0 = np.ones(N) / N
    bounds = [(0.0, 1.0)] * N
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

    res = minimize(obj, w0, jac=grad, method='SLSQP',
                   bounds=bounds, constraints=constraints,
                   options={'maxiter': 1000, 'ftol': 1e-14})

    w = np.maximum(res.x, 0)
    return w / w.sum()


def max_sharpe(R: np.ndarray) -> np.ndarray:
    """
    Long-only maximum Sharpe ratio (tangency) portfolio.
    Uses sample mean and covariance.
    max  μ'w / sqrt(w'Σw)   s.t.  w ≥ 0, 1'w = 1

    Equivalent to: min w'Σw / (μ'w)² when μ'w > 0.
    """
    N = R.shape[1]
    mu = R.mean(axis=0)
    cov = np.cov(R, rowvar=False)

    # If all expected returns are non-positive, fall back to min-var
    if mu.max() <= 0:
        return minimum_variance(R)

    def neg_sharpe(w):
        port_ret = mu @ w
        port_vol = np.sqrt(w @ cov @ w)
        if port_vol < 1e-12:
            return 1e10
        return -port_ret / port_vol

    w0 = np.ones(N) / N
    bounds = [(0.0, 1.0)] * N
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

    # Try multiple starting points
    best_w = w0.copy()
    best_val = neg_sharpe(w0)

    starts = [w0]
    # Also try starting from inverse-vol
    iv = inverse_volatility(R)
    starts.append(iv)
    # Try starting from concentrated in highest-return asset
    top_k = np.argsort(mu)[-5:]
    w_top = np.zeros(N)
    w_top[top_k] = 1.0 / len(top_k)
    starts.append(w_top)

    for w_init in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(neg_sharpe, w_init, method='SLSQP',
                           bounds=bounds, constraints=constraints,
                           options={'maxiter': 2000, 'ftol': 1e-12})
        if res.success and res.fun < best_val:
            best_val = res.fun
            best_w = res.x.copy()

    w = np.maximum(best_w, 0)
    return w / w.sum()


def hierarchical_risk_parity(R: np.ndarray) -> np.ndarray:
    """
    Hierarchical Risk Parity (HRP).
    López de Prado (2016).

    1. Compute correlation distance matrix.
    2. Single-linkage clustering.
    3. Quasi-diagonalise covariance.
    4. Recursive bisection allocation.
    """
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform

    T, N = R.shape
    cov = np.cov(R, rowvar=False)

    # Correlation matrix
    std = np.sqrt(np.diag(cov))
    std[std < 1e-12] = 1e-12
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1, 1)

    # Distance matrix
    dist = np.sqrt(0.5 * (1 - corr))
    np.fill_diagonal(dist, 0)

    # Hierarchical clustering
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method='single')
    sort_ix = leaves_list(link).astype(int)

    # Quasi-diagonalised covariance
    cov_sorted = cov[np.ix_(sort_ix, sort_ix)]

    # Recursive bisection
    def _get_cluster_var(cov_sub):
        # Inverse-variance weights within cluster
        ivp = 1.0 / np.diag(cov_sub)
        ivp /= ivp.sum()
        return ivp @ cov_sub @ ivp

    def _recursive_bisect(cov_sub, items):
        w = np.zeros(len(items))
        if len(items) == 1:
            w[0] = 1.0
            return w

        mid = len(items) // 2
        left = list(range(mid))
        right = list(range(mid, len(items)))

        cov_left = cov_sub[np.ix_(left, left)]
        cov_right = cov_sub[np.ix_(right, right)]

        var_left = _get_cluster_var(cov_left) if len(left) > 0 else 1.0
        var_right = _get_cluster_var(cov_right) if len(right) > 0 else 1.0

        alpha = 1.0 - var_left / (var_left + var_right)

        w_left = _recursive_bisect(cov_left, left)
        w_right = _recursive_bisect(cov_right, right)

        w[left] = alpha * w_left
        w[right] = (1 - alpha) * w_right
        return w

    w_sorted = _recursive_bisect(cov_sorted, list(range(N)))

    # Map back to original order
    w = np.zeros(N)
    for i, si in enumerate(sort_ix):
        w[si] = w_sorted[i]

    w = np.maximum(w, 0)
    return w / w.sum()


def inverse_volatility(R: np.ndarray) -> np.ndarray:
    """
    Inverse volatility portfolio: w_i ∝ 1/σ_i.
    Uses only N variances, no covariances.
    """
    vols = R.std(axis=0)
    vols[vols < 1e-12] = 1e-12
    w = 1.0 / vols
    return w / w.sum()


# ═══════════════════════════════════════════════════════════════════════
# FAST EXACT SOLVERS (added for tractable bootstrap)
# Long-only min-variance and max-Sharpe are solved exactly via NNLS:
#   min_{y>=0} y'Σy - 2 b'y   (b = 1 for MinVar, b = μ for MaxSharpe)
#   = min_{y>=0} ||L'y - L^{-1} b||²  with Σ = LL'
# and w = y / sum(y). KKT conditions coincide with the constrained
# problems (see verification in README_RUN.md).
# ═══════════════════════════════════════════════════════════════════════
from scipy.optimize import nnls as _nnls
from scipy.linalg import cholesky as _chol, solve_triangular as _solve_tri


def _nnls_portfolio(cov, b):
    N = cov.shape[0]
    cov = cov + 1e-12 * np.trace(cov) / N * np.eye(N)
    L = _chol(cov, lower=True)
    rhs = _solve_tri(L, b, lower=True)
    y, _ = _nnls(L.T, rhs, maxiter=50 * N)
    if y.sum() <= 0:
        return np.ones(N) / N
    return y / y.sum()


def minimum_variance(R: np.ndarray) -> np.ndarray:
    """Long-only minimum variance (sample covariance), exact via NNLS."""
    cov = np.cov(R, rowvar=False)
    return _nnls_portfolio(cov, np.ones(R.shape[1]))


def lw_minimum_variance(R: np.ndarray) -> np.ndarray:
    """Long-only minimum variance (Ledoit-Wolf covariance), exact via NNLS."""
    cov = LedoitWolf().fit(R).covariance_
    return _nnls_portfolio(cov, np.ones(R.shape[1]))


def max_sharpe(R: np.ndarray) -> np.ndarray:
    """Long-only tangency portfolio (sample mean/cov), exact via NNLS.
    Falls back to min-variance when all sample means are non-positive."""
    mu = R.mean(axis=0)
    if mu.max() <= 0:
        return minimum_variance(R)
    cov = np.cov(R, rowvar=False)
    return _nnls_portfolio(cov, mu)


def equal_risk_contribution(R: np.ndarray) -> np.ndarray:
    """ERC via the convex formulation of Spinu (2013):
    min_y 0.5 y'Σy - (1/N) Σ log y_i,  w = y / sum(y)."""
    N = R.shape[1]
    cov = np.cov(R, rowvar=False)
    scale = np.mean(np.diag(cov))
    C = cov / scale
    b = np.ones(N) / N
    y = 1.0 / np.sqrt(np.diag(C)); y = y / np.sqrt(y @ C @ y)
    # Newton iterations with backtracking (strictly convex, fast)
    for _ in range(100):
        Cy = C @ y
        g = Cy - b / y
        if np.max(np.abs(g * y)) < 1e-10:
            break
        H = C + np.diag(b / y**2)
        step = np.linalg.solve(H, g)
        t = 1.0
        while np.any(y - t * step <= 0):
            t *= 0.5
        f0 = 0.5 * y @ Cy - b @ np.log(y)
        while True:
            yn = y - t * step
            if 0.5 * yn @ C @ yn - b @ np.log(yn) <= f0 - 1e-4 * t * (g @ step) or t < 1e-10:
                break
            t *= 0.5
        y = yn
    return y / y.sum()


# ═══════════════════════════════════════════════════════════════════════
# REGISTRY
# ═══════════════════════════════════════════════════════════════════════

OPTIMISER_FUNCS = {
    "MinVar":    minimum_variance,
    "MaxSharpe": max_sharpe,
    "HRP":       hierarchical_risk_parity,
    "InvVol":    inverse_volatility,
    "LW_MinVar": lw_minimum_variance,
}

BENCHMARK_FUNCS = {
    "EW":  equal_weight,
    "ERC": equal_risk_contribution,
}
