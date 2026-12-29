"""SABR: Hagan et al. (2002) expansion, spread-weighted calibration, and a check of the expansion.

With beta = 1, terminal log-price is Gaussian conditional on the volatility path,
so an exact-in-spot Monte Carlo is cheap.  ``mc_iv`` uses it to measure how far the
Hagan formula is from the model it approximates at the calibrated parameters.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from . import black


def hagan_iv(F: float, K, T: float, alpha: float, beta: float, rho: float, nu: float) -> np.ndarray:
    """Hagan lognormal implied volatility."""
    K = np.asarray(K, float)
    logfk, b1 = np.log(F / K), 1 - beta
    fk = (F * K) ** (b1 / 2)
    z = nu / alpha * fk * logfk
    root = np.sqrt(1 - 2 * rho * z + z * z)
    small = np.abs(z) < 1e-6
    x = np.log((root + z - rho) / (1 - rho))
    ratio = np.where(small, 1 - rho * z / 2, z / np.where(small, 1.0, x))
    denom = fk * (1 + (b1 * logfk) ** 2 / 24 + (b1 * logfk) ** 4 / 1920)
    corr = (b1 * alpha / fk) ** 2 / 24 + rho * beta * nu * alpha / (4 * fk) + (2 - 3 * rho**2) * nu**2 / 24
    return alpha / denom * ratio * (1 + corr * T)


def calibrate(
    F: float, K: np.ndarray, T: float, iv: np.ndarray, scale: np.ndarray, beta: float,
    start: tuple[float, float, float] | None = None,
) -> tuple[float, float, float]:
    """Fit (alpha, rho, nu) minimising ((model - iv) / scale)^2, beta fixed.

    alpha is optimised in units of ATM vol, rho through tanh and nu through log.
    """
    atm = float(np.interp(F, K, iv))
    unit = F ** (1 - beta)

    def unpack(p: np.ndarray) -> tuple[float, float, float]:
        return float(np.exp(p[0]) * unit), float(np.tanh(p[1])), float(np.exp(p[2]))

    def resid(p: np.ndarray) -> np.ndarray:
        a, r, n = unpack(p)
        return (hagan_iv(F, K, T, a, beta, r, n) - iv) / scale

    if start is None:
        start = (atm * unit, -0.5, 0.8 / np.sqrt(T))
    p0 = np.array([np.log(start[0] / unit), np.arctanh(np.clip(start[1], -0.98, 0.98)), np.log(start[2])])
    lo, hi = np.array([-5.0, -3.8, -4.0]), np.array([2.0, 3.8, 4.0])
    fit = least_squares(resid, np.clip(p0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=(0.1, 0.3, 0.3))
    return unpack(fit.x)


def mc_iv(
    F: float, K, T: float, alpha: float, rho: float, nu: float,
    n_paths: int = 100_000, n_steps: int = 100, seed: int = 0,
) -> np.ndarray:
    """Implied vols of the beta = 1 SABR model itself, by conditional Monte Carlo."""
    rng = np.random.default_rng(seed)
    dt, half = T / n_steps, n_paths // 2
    logs = np.zeros(2 * half)
    var = np.zeros(2 * half)
    for _ in range(n_steps):
        g = rng.standard_normal(half)
        nxt = logs + nu * np.sqrt(dt) * np.concatenate([g, -g]) - nu**2 * dt / 2
        var += (np.exp(2 * logs) + np.exp(2 * nxt)) / 2 * dt  # trapezoid
        logs = nxt
    # int sigma dW = (sigma_T - sigma_0) / nu because d sigma = nu sigma dW
    stoch = alpha * (np.exp(logs) - 1) / nu
    var *= alpha**2
    Fc = F * np.exp(rho * stoch - rho**2 * var / 2)
    Fc *= F / Fc.mean()  # the conditional forward has mean F; remove sampling error
    sd = np.sqrt((1 - rho**2) * var / T)
    out = []
    for strike in np.atleast_1d(np.asarray(K, float)):
        call = strike > F
        p = black.price(Fc, strike, T, sd, call).mean()
        out.append(float(black.implied_vol(p, F, strike, T, call)))
    return np.array(out)


def hagan_density(F: float, K: np.ndarray, T: float, alpha: float, beta: float, rho: float, nu: float,
                  h: float = 1.0) -> np.ndarray:
    """Risk-neutral density implied by the Hagan smile; can be negative."""
    c = [black.price(F, K + d, T, hagan_iv(F, K + d, T, alpha, beta, rho, nu), True) for d in (-h, 0.0, h)]
    return (c[0] - 2 * c[1] + c[2]) / h**2
