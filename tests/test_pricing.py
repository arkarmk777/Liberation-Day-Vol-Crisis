import numpy as np
import pytest

from ldvol import black, sabr, smile


def test_iv_round_trip():
    K = np.arange(4600.0, 6601.0, 50.0)
    for sigma in (0.08, 0.25, 0.9):
        for T in (0.01, 0.04, 0.11):
            call = K > 5400
            p = black.price(5400.0, K, T, sigma, call)
            iv = black.implied_vol(p, 5400.0, K, T, call)
            seen = p > 1e-6
            assert seen.sum() >= 3
            np.testing.assert_allclose(iv[seen], sigma, atol=1e-6)


def test_iv_outside_bounds_is_nan():
    assert np.isnan(black.implied_vol(-1.0, 100.0, 90.0, 0.1, False))
    assert np.isnan(black.implied_vol(12.0, 100.0, 110.0, 0.1, True, hi=0.5))
    assert np.isnan(black.implied_vol(np.nan, 100.0, 110.0, 0.1, True))


def test_vega_matches_finite_difference():
    h = 1e-5
    fd = (black.price(100, 105, 0.2, 0.3 + h, True) - black.price(100, 105, 0.2, 0.3 - h, True)) / (2 * h)
    assert black.vega(100, 105, 0.2, 0.3) == pytest.approx(fd, rel=1e-6)


def test_parity_recovers_forward_and_discount(strikes):
    F, D, T = np.array([5400.3, 4899.1]), 0.995, 0.1
    call = D * black.price(F[:, None], strikes, T, 0.3, True)
    put = D * black.price(F[:, None], strikes, T, 0.3, False)
    f, d = smile.parity_regression(call, put, np.full_like(call, 2.0), strikes, 250)
    np.testing.assert_allclose(f, F, atol=1e-6)
    np.testing.assert_allclose(d, D, atol=1e-9)
    f2, disp = smile.parity_forward(call, put, np.ones_like(call, bool), strikes, np.full(2, D), 100)
    np.testing.assert_allclose(f2, F, atol=1e-6)
    assert disp.max() < 1e-6


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_sabr_recovery(strikes, beta):
    F, T = 5400.0, 14 / 365
    true = (0.25 * F ** (1 - beta), -0.6, 3.0)
    iv = sabr.hagan_iv(F, strikes, T, true[0], beta, true[1], true[2])
    fit = sabr.calibrate(F, strikes, T, iv, np.full(strikes.size, 1e-3), beta)
    np.testing.assert_allclose(fit, true, rtol=1e-3)


def test_sabr_atm_limit_is_continuous():
    a = sabr.hagan_iv(5400.0, [5400.0, 5400.0001], 0.05, 0.25, 1.0, -0.6, 3.0)
    assert abs(a[0] - a[1]) < 1e-6


def test_hagan_agrees_with_monte_carlo_when_vol_of_vol_is_small():
    K = np.array([4900.0, 5400.0, 5800.0])
    mc = sabr.mc_iv(5400.0, K, 0.05, 0.3, -0.5, 1.0, n_paths=100_000)
    np.testing.assert_allclose(mc, sabr.hagan_iv(5400.0, K, 0.05, 0.3, 1.0, -0.5, 1.0), atol=2e-3)
