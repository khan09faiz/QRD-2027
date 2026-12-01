"""Unit tests for metrics.py (synthetic data, no network)."""
import numpy as np
import pandas as pd
import pytest

from metrics import certainty_equivalent


def test_certainty_equivalent_zero_vol():
    """With zero volatility, CER equals the annualised return exactly."""
    r = pd.Series([0.01] * 24)   # constant monthly return -> zero vol
    mu = (1.01 ** 12) - 1
    assert certainty_equivalent(r, gamma=5.0) == pytest.approx(mu, rel=1e-9)


def test_certainty_equivalent_matches_formula():
    """CER = mu - 0.5*gamma*sigma^2 on annualised return/vol, for an arbitrary series."""
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.01, 0.03, 60))
    from metrics import annualised_return, annualised_vol
    mu, sigma2 = annualised_return(r), annualised_vol(r) ** 2
    for gamma in (2.0, 5.0, 10.0):
        assert certainty_equivalent(r, gamma=gamma) == pytest.approx(mu - 0.5 * gamma * sigma2)


def test_certainty_equivalent_decreases_with_gamma():
    """Higher risk aversion penalises the same risky series more."""
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.01, 0.05, 60))
    cer_low = certainty_equivalent(r, gamma=2.0)
    cer_high = certainty_equivalent(r, gamma=10.0)
    assert cer_high < cer_low
