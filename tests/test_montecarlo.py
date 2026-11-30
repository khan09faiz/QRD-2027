"""Monte Carlo design checks (synthetic calibration, no network)."""
import numpy as np
import pytest

import montecarlo as mc


def _calib(n=12, seed=0):
    rng = np.random.default_rng(seed)
    return {"beta": rng.uniform(0.6, 1.4, n), "sig_eps": rng.uniform(0.01, 0.02, n),
            "mu_f": 3e-4, "sig_f": 0.01}


def test_s2_holds_total_variance_fixed():
    c = _calib()
    base = np.diag(mc.true_cov(c["beta"], c["sig_eps"], c["sig_f"]))
    for level in (0.0, 0.5, 1.0):
        b, se, s = mc.state_params("S2", level, c["beta"], c["sig_eps"], c["sig_f"])
        assert np.allclose(np.diag(mc.true_cov(b, se, c["sig_f"], s)), base)
    b_lo = mc.state_params("S2", 0.0, c["beta"], c["sig_eps"], c["sig_f"])[0]
    b_hi = mc.state_params("S2", 1.0, c["beta"], c["sig_eps"], c["sig_f"])[0]
    assert b_hi.std() > b_lo.std()                      # dispersion actually moves


def test_s3_scales_covariance():
    c = _calib()
    b, se, s = mc.state_params("S3", 1.0, c["beta"], c["sig_eps"], c["sig_f"])
    assert np.allclose(mc.true_cov(b, se, c["sig_f"], s),
                       s ** 2 * mc.true_cov(c["beta"], c["sig_eps"], c["sig_f"]))


def test_sine_levels_discrete_and_bounded():
    lv = mc.sine_levels(200, 9)
    assert lv.min() == 0.0 and lv.max() == 1.0 and len(np.unique(lv)) == 9


def test_truth_matches_gmv_theory():
    """For sample GMV under normality, E[ŵ] = w* and V = σ²_GMV (N−1)/(T−N−1)."""
    c, T = _calib(n=10), 120
    params = (c["beta"], c["sig_eps"], 1.0)
    tr = mc.truth(np.random.default_rng(1), params, c["mu_f"], c["sig_f"], T, reps=4000)
    sigma = tr["sigma"]
    w_star = np.linalg.solve(sigma, np.ones(10)); w_star /= w_star.sum()
    var_gmv = w_star @ sigma @ w_star
    assert tr["V"] == pytest.approx(var_gmv * 9 / (T - 11), rel=0.08)
    d_star = w_star - 0.1
    assert tr["S"] == pytest.approx(d_star @ sigma @ d_star, rel=0.05, abs=0.05 * tr["V"])


def test_small_run_obeys_propositions():
    settings = dict(T=120, n_grid=[10], scenarios=["S1", "S3"], paths=1, months=60, states=5,
                    truth_reps=600, boot_b=30, seed=3)
    df = mc.run(_calib(n=10), settings, n_jobs=1)
    assert len(df) == 2 * 60
    for r in mc.RULES:
        assert df[f"delta_{r}"].dropna().between(0, 1).all()
    # Gate-P exists only once H past values are available (paper §5.2)
    assert df.loc[df.month < mc.cfg.LOOKBACK_H, "delta_Gate-P"].isna().all()
    assert df.loc[df.month >= mc.cfg.LOOKBACK_H, "delta_Gate-P"].notna().all()
    s1 = df[df.scenario == "S1"]
    # Proposition 1: E[D²] = S + V (true metric)
    assert s1.D2_true.mean() == pytest.approx(s1.S.iloc[0] + s1.V.iloc[0], rel=0.25)
    # Proposition 2: the oracle beats both standalone strategies
    assert s1.loss_Oracle.mean() < min(s1.loss_Aggressive.mean(), s1.loss_Robust.mean())
    # S3: the oracle δ* does not depend on the volatility scale
    s3 = df[df.scenario == "S3"]
    assert s3.delta_Oracle.std() < 0.1
    tables = mc.table_a(df), mc.table_b(df), mc.table_c(df)
    assert all(len(t) for t in tables)
