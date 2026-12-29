"""Vectorised, forward-based Black-76 pricing and implied volatility (undiscounted)."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT2PI = np.sqrt(2 * np.pi)


def price(F, K, T, sigma, is_call) -> np.ndarray:
    """Undiscounted Black-76 option value."""
    F, K, T, sigma, is_call = np.broadcast_arrays(F, K, T, sigma, is_call)
    sd = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = np.log(F / K) / sd + sd / 2
    sign = np.where(is_call, 1.0, -1.0)
    return sign * (F * ndtr(sign * d1) - K * ndtr(sign * (d1 - sd)))


def vega(F, K, T, sigma) -> np.ndarray:
    """Undiscounted dPrice/dSigma."""
    sd = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = np.log(F / K) / sd + sd / 2
    return F * np.sqrt(T) * np.exp(-d1 * d1 / 2) / _SQRT2PI


def implied_vol(
    undiscounted, F, K, T, is_call, lo: float = 1e-3, hi: float = 5.0, max_iter: int = 60
) -> np.ndarray:
    """Newton iterations safeguarded by a bisection bracket; NaN outside no-arbitrage bounds."""
    p, F, K, T, is_call = np.broadcast_arrays(undiscounted, F, K, T, is_call)
    shape = p.shape
    p, F, K, T = (np.asarray(a, float).ravel() for a in (p, F, K, T))
    is_call = np.asarray(is_call).ravel()
    out = np.full(p.size, np.nan)
    with np.errstate(invalid="ignore"):
        good = np.isfinite(p) & np.isfinite(F) & (T > 0)
        good &= p > price(F, K, T, lo, is_call) + 1e-12
        good &= p < price(F, K, T, hi, is_call)
    idx = np.flatnonzero(good)
    p, F, K, T, is_call = p[idx], F[idx], K[idx], T[idx], is_call[idx]
    a, b = np.full(idx.size, lo), np.full(idx.size, hi)
    # start at the vega maximum, from which Newton is monotone
    s = np.clip(np.sqrt(2 * np.abs(np.log(F / K)) / T), 0.05, 3.0)
    for _ in range(max_iter):
        diff = price(F, K, T, s, is_call) - p
        a, b = np.where(diff < 0, s, a), np.where(diff > 0, s, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            new = s - diff / vega(F, K, T, s)
        new = np.where((new > a) & (new < b), new, (a + b) / 2)
        done = np.max(np.abs(new - s), initial=0.0) < 1e-10
        s = new
        if done:
            break
    out[idx] = s
    return out.reshape(shape)
