"""Ledoit-Wolf bootstrap Sharpe test, joint average-gap test, BPS Spearman row."""
import numpy as np
import pandas as pd

from generate_tables import table11_bps
from metrics import (average_sharpe_diff_test, circular_block_indices,
                     ledoit_wolf_bootstrap_sharpe_test)


def _pair(T=240, mu_a=0.01, mu_b=0.01, seed=0):
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.04, T)
    a = mu_a + common + rng.normal(0, 0.02, T)
    b = mu_b + common + rng.normal(0, 0.02, T)
    return pd.Series(a), pd.Series(b)


def test_circular_blocks_are_contiguous_modulo_T():
    idx = circular_block_indices(10, 3, 4, np.random.default_rng(0))
    assert idx.shape == (4, 9)
    blocks = idx.reshape(4, 3, 3)
    assert np.all((blocks[:, :, 1:] - blocks[:, :, :-1]) % 10 == 1)


def test_bootstrap_test_symmetric_and_reproducible():
    a, b = _pair(mu_a=0.02)
    p_ab = ledoit_wolf_bootstrap_sharpe_test(a, b, M=499)
    assert p_ab == ledoit_wolf_bootstrap_sharpe_test(b, a, M=499)
    assert p_ab == ledoit_wolf_bootstrap_sharpe_test(a, b, M=499)
    assert 0 < p_ab <= 1


def test_bootstrap_test_detects_large_gap():
    a, b = _pair(mu_a=0.03, mu_b=-0.01)
    assert ledoit_wolf_bootstrap_sharpe_test(a, b, M=499) < 0.01


def test_bootstrap_test_size_under_null():
    """Equal Sharpe ratios: the 5% test should reject in roughly 5% of samples."""
    rejections = [ledoit_wolf_bootstrap_sharpe_test(*_pair(seed=s), M=199) < 0.05 for s in range(60)]
    assert np.mean(rejections) <= 0.15


def test_average_gap_identical_and_large():
    a, b = _pair(mu_a=0.03, mu_b=-0.01)
    A = pd.DataFrame({"p1": a, "p2": a * 1.1})
    same = average_sharpe_diff_test(A, A, M=199)
    assert same["Diff"] == 0 and same["p-value"] == 1 and same["CI Low"] == same["CI High"] == 0
    B = pd.DataFrame({"p1": b, "p2": b * 1.1})
    out = average_sharpe_diff_test(A, B, M=199)
    assert out["Diff"] > 0 and out["p-value"] < 0.01 and out["CI Low"] > 0
    assert np.isclose(out["Diff"], out["Mean SR A"] - out["Mean SR B"])
    assert out == average_sharpe_diff_test(A, B, M=199)


def test_table11_adds_spearman():
    s = pd.DataFrame({"delta_gate_r": [0.1, 0.2, 0.3, 0.9], "alpha_bps": [1, 2, 3, 100]})
    out = table11_bps({"series": s, "summary": pd.Series({"corr_delta_alpha": 0.5})})
    assert out["spearman_delta_alpha"] == 1.0 and out["corr_delta_alpha"] == 0.5
