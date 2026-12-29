import numpy as np
import pytest
from scipy.stats import lognorm

from ldvol import black, density, volindex


def flat_rnd(F=5400.0, T=0.04, sigma=0.25):
    # b = 0 makes SVI flat, i.e. a lognormal law
    return density.RND(F, T, np.array([sigma**2 * T, 0.0, 0.0, 0.0, 0.1]))


def test_lognormal_density_and_cdf():
    r = flat_rnd()
    K = np.linspace(3500, 8000, 9001)
    sd = 0.25 * np.sqrt(0.04)
    law = lognorm(s=sd, scale=5400 * np.exp(-sd**2 / 2))
    np.testing.assert_allclose(r.pdf(K), law.pdf(K), atol=1e-12)
    np.testing.assert_allclose(r.cdf(K), law.cdf(K), atol=1e-10)
    assert np.trapezoid(r.pdf(K), K) == pytest.approx(1, abs=1e-6)
    assert np.trapezoid(K * r.pdf(K), K) == pytest.approx(5400, abs=1e-2)


def test_mean_identity_survives_truncation():
    F, T, sigma = 4850.0, 0.1, 0.45  # heavy left truncation
    r = flat_rnd(F, T, sigma)
    out = density.mean_identity(r, 4600, 6600, float(black.price(F, 4600, T, sigma, False)),
                                float(black.price(F, 6600, T, sigma, True)))
    assert out["mass_below"] > 0.3
    assert out["mass_total"] == pytest.approx(1, abs=1e-6)
    assert out["mean"] == pytest.approx(F, abs=1e-2)


def test_smiled_density_matches_finite_differences():
    r = density.RND(5400.0, 0.04, np.array([0.0002, 0.03, -0.5, 0.01, 0.05]))
    K, h = np.linspace(4800, 5900, 23), 0.5
    put = [black.price(r.F, K + d, r.T, r.iv(K + d), False) for d in (-h, 0, h)]
    np.testing.assert_allclose(r.pdf(K), (put[0] - 2 * put[1] + put[2]) / h**2, atol=1e-7)
    np.testing.assert_allclose(r.cdf(K), (put[2] - put[0]) / (2 * h), atol=1e-6)


def test_svi_recovers_smile_and_is_arbitrage_free(strikes):
    F, T = 5400.0, 0.04
    true = density.RND(F, T, np.array([0.0002, 0.03, -0.5, 0.01, 0.05]))
    k = np.log(strikes / F)
    iv = true.iv(strikes)
    p = density.fit_svi(k, T, iv, np.full(k.size, 1e-3), (-0.6, 0.35), 200)
    np.testing.assert_allclose(density.RND(F, T, p).iv(strikes), iv, atol=2e-4)
    assert density.svi_g(np.linspace(-0.6, 0.35, 200), p).min() > -1e-3


def test_quantile_outside_grid_is_nan():
    r = flat_rnd(4850.0, 0.1, 0.45)
    assert np.isnan(r.quantile(0.05, 4600, 6600))
    assert r.cdf(r.quantile(0.5, 4600, 6600)) == pytest.approx(0.5, abs=1e-5)


def test_digital_and_butterflies(strikes):
    put = black.price(5400.0, strikes, 0.04, 0.25, False)
    assert density.digital_put(strikes, put, 5300.0) == pytest.approx(float(flat_rnd().cdf(5300.0)), abs=1e-3)
    assert density.butterfly_violations(strikes, put, put) == (0.0, 0.0)
    bumped = put.copy()
    bumped[10] += 5
    assert density.butterfly_violations(strikes, bumped, bumped)[1] > 0


def test_vol_index_replicates_flat_vol(strikes):
    F, T, sigma = np.array([5610.0]), np.array([0.04]), 0.20
    otm = black.price(F[:, None], strikes, T[:, None], sigma, strikes > F[0])
    j = np.flatnonzero(strikes <= F[0])[-1]
    otm[0, j] = (black.price(F, strikes[j], T, sigma, True) + black.price(F, strikes[j], T, sigma, False))[0] / 2
    assert np.sqrt(volindex.grid_variance(otm, strikes, F, T))[0] == pytest.approx(sigma, abs=5e-4)


def test_truncation_is_repaired_by_tails_and_bounded_below(strikes):
    F, T, sigma = 4850.0, 0.1, 0.45
    otm = black.price(F, strikes, T, sigma, strikes > F)[None, :]
    put = black.price(F, strikes, T, sigma, False)[None, :]
    call = black.price(F, strikes, T, sigma, True)[None, :]
    raw = volindex.grid_variance(otm, strikes, np.array([F]), np.array([T]))[0]
    exact = volindex.tail_variance(lambda K: np.full(np.shape(K), sigma), F, T, 4600, 6600)
    power = volindex.power_tail_variance(put, call, strikes, np.array([T]))[0]
    floor = volindex.tail_lower_bound(put, strikes, np.array([T]))[0]
    assert np.sqrt(raw) < 0.40  # badly biased
    assert 0 < floor < exact and floor < power
    assert np.sqrt(raw + exact) == pytest.approx(sigma, abs=3e-3)
    # a power law is fatter than a lognormal, so here it overshoots by about 2 vol points
    assert np.sqrt(raw + power) == pytest.approx(sigma, abs=0.025)


def test_power_tail_is_exact_for_power_law_prices(strikes):
    put = 30 * (strikes / 4600)[None, :] ** 9
    call = 2 * (strikes / 6600)[None, :] ** -20
    got = volindex.power_tail_variance(put, call, strikes, np.array([0.1]))[0]
    assert got == pytest.approx(2 / 0.1 * (30 / 4600 / 8 + 2 / 6600 / 21), rel=1e-10)


def test_grid_density_on_lognormal(strikes):
    F, T, sigma = 5000.0, 0.1, 0.40
    put = black.price(F, strikes, T, sigma, False)
    d = density.fit_density(strikes, put, np.full(strikes.size, 0.1), 4600, 6600)
    law = flat_rnd(F, T, sigma)
    assert d.inside_spread >= 0.95
    assert (d.mass >= 0).all()
    assert d.below + d.mass.sum() + d.above == pytest.approx(1, abs=1e-4)
    assert d.below == pytest.approx(float(law.cdf(4600)), abs=0.01)
    np.testing.assert_allclose(d.cdf(strikes[4:-4]), law.cdf(strikes[4:-4]), atol=0.01)
    assert d.mean(float(black.price(F, 6600, T, sigma, True))) == pytest.approx(F, abs=1.0)


def test_two_missing_quotes_stop_the_strip(strikes):
    F, T = np.array([5600.0]), np.array([0.04])
    otm = black.price(5600.0, strikes, 0.04, 0.4, strikes > 5600)[None, :]
    full = volindex.grid_variance(otm, strikes, F, T)[0]
    cut = otm.copy()
    cut[0, 20:22] = np.nan
    also = cut.copy()
    also[0, :20] = np.nan
    assert volindex.grid_variance(cut, strikes, F, T)[0] < full
    assert volindex.grid_variance(cut, strikes, F, T)[0] == volindex.grid_variance(also, strikes, F, T)[0]
