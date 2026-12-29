import numpy as np
import pandas as pd
import pytest

from ldvol import dynamics as dyn


def frame(paths, px, minutes=5):
    out = []
    for i, (v, p) in enumerate(zip(paths, px)):
        idx = pd.date_range(f"2025-04-0{i + 1} 09:35", periods=len(v), freq=f"{minutes}min")
        out.append(pd.DataFrame({"mfiv": np.exp(v), "ES": np.exp(p), "session": f"S{i}"}, index=idx))
    return pd.concat(out)


def test_increments_do_not_cross_sessions():
    df = frame([np.zeros(10), np.ones(10) * 5], [np.zeros(10)] * 2)
    inc = dyn.increments(df, 5, ["S0", "S1"])
    assert len(inc) == 18
    assert inc["dv"].abs().max() < 1e-12


def test_random_walk_looks_mean_reverting_but_is_not_rejected():
    rng = np.random.default_rng(1)
    paths = [np.cumsum(rng.standard_normal(80)) for _ in range(8)]
    out = dyn.mean_reversion_test(paths, 5, 400, 4, rng)
    assert out["b_hat"] < 1  # the OLS bias this test exists for
    assert out["null_mean"] < 0.97
    assert out["p_unit_root"] > 0.05


def test_strong_mean_reversion_is_detected():
    rng = np.random.default_rng(2)
    paths = []
    for _ in range(8):
        x = np.zeros(80)
        for t in range(1, 80):
            x[t] = 0.6 * x[t - 1] + rng.standard_normal()
        paths.append(x)
    out = dyn.mean_reversion_test(paths, 5, 400, 1, rng, grid=np.linspace(0.4, 1.0, 13))
    assert out["p_unit_root"] < 0.01
    assert out["b_lo"] <= 0.6 <= out["b_hi"] + 0.05


def test_leverage_recovers_beta():
    rng = np.random.default_rng(3)
    r = [rng.normal(0, 0.002, 80) for _ in range(6)]
    df = frame([np.cumsum(-4 * x + rng.normal(0, 0.002, 80)) for x in r], [np.cumsum(x) for x in r])
    inc = dyn.increments(df, 5, [f"S{i}" for i in range(6)])
    out = dyn.leverage(inc, 3, 200, rng)
    assert out["beta"] == pytest.approx(-4, abs=0.2)
    assert out["ci_lo"] < -4 < out["ci_hi"] or abs(out["beta"] + 4) < 0.1


def test_hac_equals_white_at_zero_lags():
    rng = np.random.default_rng(4)
    X = np.column_stack([np.ones(50), rng.standard_normal(50)])
    y = X @ [1, 2] + rng.standard_normal(50)
    b, se, _ = dyn.ols_hac(y, X, np.zeros(50), 0)
    e = y - X @ b
    bread = np.linalg.inv(X.T @ X)
    np.testing.assert_allclose(se, np.sqrt(np.diag(bread @ (X.T * e**2) @ X @ bread)))
