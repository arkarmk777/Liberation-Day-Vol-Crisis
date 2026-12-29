"""Model-free implied variance (VIX formula) at the option expiry's own maturity."""

from __future__ import annotations

import numpy as np

from . import black
from .smile import contiguous


def _strike_widths(K: np.ndarray) -> np.ndarray:
    return np.gradient(K)  # central inside, one-sided at the ends, as in the VIX rules


def grid_variance(otm: np.ndarray, K: np.ndarray, F: np.ndarray, T: np.ndarray) -> np.ndarray:
    """VIX-style annualised variance from listed strikes only.

    ``otm`` holds undiscounted OTM mids (rows = time).  Strikes beyond the first
    two consecutive missing quotes on either side are ignored, as in the VIX rules.
    """
    otm = np.atleast_2d(otm)
    F, T = np.atleast_1d(F), np.atleast_1d(T)
    k0 = np.sum(K[None, :] <= F[:, None], axis=1) - 1
    use = contiguous(np.isfinite(otm), k0)
    contrib = np.where(use, otm, 0.0) * (_strike_widths(K) / K**2)[None, :]
    return (2 * contrib.sum(1) - (F / K[k0] - 1) ** 2) / T


def _log_nodes(a: float, b: float, n: int = 400) -> np.ndarray:
    return np.exp(np.linspace(np.log(a), np.log(b), n))


def tail_variance(iv_fn, F: float, T: float, K_lo: float, K_hi: float, span: float = 12.0) -> float:
    """Annualised variance from strikes outside [K_lo, K_hi] priced with ``iv_fn``."""
    atm = float(iv_fn(np.array([F]))[0])
    reach = np.exp(span * max(atm, 0.1) * np.sqrt(T))
    total = 0.0
    for a, b, is_call in ((min(F / reach, K_lo * 0.5), K_lo, False), (K_hi, max(F * reach, K_hi * 1.5), True)):
        K = _log_nodes(a, b)
        total += np.trapezoid(black.price(F, K, T, iv_fn(K), is_call) / K**2, K)
    return 2 * total / T


def power_tail_variance(put: np.ndarray, call: np.ndarray, K: np.ndarray, T: np.ndarray, n: int = 7) -> np.ndarray:
    """Annualised tail variance from a power-law continuation of OTM prices.

    Below the grid P(K) = P0 (K/K0)^b, with level and slope from a robust log-log fit to
    the ``n`` lowest listed puts; above it C(K) = C0 (K/K0)^-c likewise.  Prices
    stay convex and join the listed quotes smoothly (holding the boundary *IV*
    flat instead puts an arbitrageable kink at the last strike when the smile
    is sloped).  Integrals of P/K^2 and C/K^2 are then closed form.
    """
    out = np.zeros(len(T))
    for prices, strikes, sign in ((put[:, :n], K[:n], 1.0), (call[:, -n:][:, ::-1], K[-n:][::-1], -1.0)):
        ok = np.isfinite(prices).all(1) & (prices > 0).all(1)
        x = np.log(strikes / strikes[0])
        y = np.log(np.where(ok[:, None], prices, 1.0))
        # Theil-Sen: one or two bad quotes at the edge must not set the whole tail
        lo, hi = np.triu_indices(n, 1)
        slope = np.median((y[:, hi] - y[:, lo]) / (x[hi] - x[lo]), axis=1)
        level = np.exp(np.median(y - slope[:, None] * x, axis=1))
        power = np.maximum(sign * slope, 1.05)  # b > 1 keeps puts convex
        out += np.where(ok, level / strikes[0] / (power - sign), 0.0)
    return 2 * out / T


def tail_lower_bound(put: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Model-free floor for the missing left tail.

    Put prices are convex in strike, so below the grid they lie on or above the
    line through the two lowest listed strikes (until that line reaches zero).
    """
    slope = (put[:, 1] - put[:, 0]) / (K[1] - K[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.where(slope > 0, K[0] - put[:, 0] / slope, K[0])
        root = np.clip(root, 1.0, K[0])
        # integral of slope (K - root) / K^2 from root to K[0]
        val = slope * (np.log(K[0] / root) + root / K[0] - 1)
    return 2 * np.maximum(val, 0.0) / T
