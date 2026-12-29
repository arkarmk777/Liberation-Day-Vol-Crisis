"""Breeden-Litzenberger densities.

``fit_density`` is the main estimator: the density itself is the unknown, it is
constrained to be non-negative, and prices are its second integral.  ``fit_svi``
is a parametric cross-check and a second model for the unlisted tails.

Densities are only *reported* between the first and last listed strikes.  Mass
beyond them is reported as a number, never drawn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import ndtr


def svi_w(k, p) -> np.ndarray:
    """Raw SVI total variance; p = (a, b, rho, m, s)."""
    a, b, rho, m, s = p
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s))


def svi_g(k, p) -> np.ndarray:
    """Durrleman's function; the density is non-negative iff g >= 0."""
    _, b, rho, m, s = p
    r = np.sqrt((k - m) ** 2 + s * s)
    w, w1, w2 = svi_w(k, p), b * (rho + (k - m) / r), b * s * s / r**3
    return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2


def fit_svi(
    k: np.ndarray, T: float, iv: np.ndarray, scale: np.ndarray, k_range: tuple[float, float],
    penalty: float, start: np.ndarray | None = None,
) -> np.ndarray:
    """Spread-weighted SVI with penalties for g < 0, w <= 0 and Lee's wing bound."""
    grid = np.linspace(*k_range, 120)
    w_atm = float(np.interp(0.0, k, iv)) ** 2 * T
    c = np.sqrt(w_atm)  # scale k by the ATM standard deviation

    def unpack(q: np.ndarray) -> np.ndarray:
        s = c * np.exp(q[4])
        b, rho = c * np.exp(q[1]), np.tanh(q[2])
        # q[0] sets the minimum of w, so w > 0 for every parameter value
        return np.array([w_atm * np.exp(q[0]) - b * s * np.sqrt(1 - rho**2), b, rho, c * q[3], s])

    def resid(q: np.ndarray) -> np.ndarray:
        p = unpack(q)
        fit = (np.sqrt(svi_w(k, p) / T) - iv) / scale
        arb = penalty * np.minimum(svi_g(grid, p) - 1e-3, 0.0)
        lee = penalty * max(p[1] * (1 + abs(p[2])) - 2.0, 0.0)
        return np.concatenate([fit, arb, [lee]])

    starts = [np.array([-0.3, np.log(0.6), -0.4, 0.1, 0.0]), np.array([-1.0, np.log(0.5), -0.8, 0.5, 0.5])]
    if start is not None:
        starts.insert(0, start)
    lo = np.array([-6, -5, -4, -5, -4.0])
    hi = np.array([2, 3, 4, 5, 3.0])
    best = min((least_squares(resid, np.clip(q, lo, hi), bounds=(lo, hi), max_nfev=200) for q in starts),
               key=lambda r: r.cost)
    return unpack(best.x)


@dataclass(frozen=True)
class RND:
    """Risk-neutral law of the settlement value implied by one SVI slice."""

    F: float
    T: float
    params: np.ndarray

    def iv(self, K) -> np.ndarray:
        return np.sqrt(svi_w(np.log(np.asarray(K, float) / self.F), self.params) / self.T)

    def pdf(self, K) -> np.ndarray:
        K = np.asarray(K, float)
        k = np.log(K / self.F)
        w = svi_w(k, self.params)
        d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
        return svi_g(k, self.params) * np.exp(-d2 * d2 / 2) / (K * np.sqrt(2 * np.pi * w))

    def cdf(self, K) -> np.ndarray:
        """P(S < K) = dPut/dK, including the smile-slope term."""
        _, b, rho, m, s = self.params
        k = np.log(np.asarray(K, float) / self.F)
        w = svi_w(k, self.params)
        w1 = b * (rho + (k - m) / np.sqrt((k - m) ** 2 + s * s))
        d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
        return ndtr(-d2) + np.exp(-d2 * d2 / 2) / np.sqrt(2 * np.pi) * w1 / (2 * np.sqrt(w))

    def quantile(self, q: float, K_lo: float, K_hi: float) -> float:
        """Quantile, NaN when it falls outside the listed strikes."""
        K = np.linspace(K_lo, K_hi, 4001)
        c = self.cdf(K)
        return float(np.interp(q, c, K)) if c[0] <= q <= c[-1] else np.nan


def mean_identity(rnd: RND, K_lo: float, K_hi: float, put_lo: float, call_hi: float, n: int = 4001) -> dict[str, float]:
    """Rebuild E[S] without any density outside the grid.

    E[S; S<K_lo] = K_lo P(S<K_lo) - Put(K_lo), and symmetrically above, so the
    two boundary option prices replace the unobserved tails.  The result must equal F.
    """
    K = np.linspace(K_lo, K_hi, n)
    pdf = rnd.pdf(K)
    inside = np.trapezoid(pdf, K)
    below, above = float(rnd.cdf(K_lo)), 1 - float(rnd.cdf(K_hi))
    mean = np.trapezoid(K * pdf, K) + K_lo * below - put_lo + K_hi * above + call_hi
    return {"mass_inside": float(inside), "mass_below": below, "mass_above": above,
            "mass_total": float(inside + below + above), "mean": float(mean),
            "min_pdf": float(pdf.min())}


@dataclass(frozen=True)
class GridDensity:
    """Non-negative masses on a strike grid plus the (unresolved) mass on either side."""

    x: np.ndarray
    mass: np.ndarray
    below: float
    above: float
    put_lo: float
    smoothing: float
    inside_spread: float  # share of quotes repriced within bid-ask

    @property
    def pdf(self) -> np.ndarray:
        dx = self.x[1] - self.x[0]
        return self.mass / dx

    def cdf(self, K) -> np.ndarray:
        # mass j is spread uniformly over the cell centred on x_j
        dx = self.x[1] - self.x[0]
        edges = np.append(self.x - dx / 2, self.x[-1] + dx / 2)
        return np.interp(K, edges, self.below + np.append(0.0, np.cumsum(self.mass)))

    def quantile(self, q: float) -> float:
        if not self.below <= q <= 1 - self.above:
            return np.nan
        grid = np.linspace(self.x[0], self.x[-1], 8001)
        return float(np.interp(q, self.cdf(grid), grid))

    def put(self, K) -> np.ndarray:
        K = np.atleast_1d(np.asarray(K, float))
        lo = self.x[0]
        return self.put_lo + self.below * (K - lo) + np.maximum(K[:, None] - self.x[None, :], 0) @ self.mass

    def mean(self, call_hi: float) -> float:
        """E[S] with the two boundary option values standing in for the tails."""
        lo, hi = self.x[0], self.x[-1]
        return float(self.x @ self.mass + lo * self.below - self.put_lo + hi * self.above + call_hi)


def fit_density(
    K: np.ndarray, put_equiv: np.ndarray, half_spread: np.ndarray, K_lo: float, K_hi: float,
    dx: float = 12.5, target: float = 0.95, tightness: float = 0.5,
) -> GridDensity:
    """Smoothest non-negative density that stays close to the quotes.

    "Close" means that a share ``target`` of quotes is repriced to within
    ``tightness`` half-spreads of mid.  Asking only for prices inside the full
    spread over-smooths when spreads are wide and biases P(S<K_lo).

    ``put_equiv`` are undiscounted put values (calls converted by parity).  The
    unknowns are Put(K_lo), P(S<K_lo), the masses on the grid and P(S>K_hi), so no
    shape is assumed outside the listed strikes.  The roughness weight is the
    largest on a log grid that meets the target; the grid stops at 30 so that quote
    noise in a disorderly cross-section is not fitted as ripples in the density.
    """
    x = np.arange(K_lo, K_hi + dx / 2, dx)
    m = x.size
    scale = 100.0  # puts and probabilities have very different sizes
    A = np.column_stack([np.ones(K.size), (K - K_lo) / scale, np.maximum(K[:, None] - x[None, :], 0) / scale,
                         np.zeros(K.size)]) / half_spread[:, None]
    b = put_equiv / half_spread
    total = np.concatenate([[0.0], np.ones(m + 2)]) * 1e3
    rough = np.zeros((m - 2, m + 3))
    rows = np.arange(m - 2)
    rough[rows, rows + 2], rough[rows, rows + 3], rough[rows, rows + 4] = 1.0, -2.0, 1.0
    best = None
    for lam in np.logspace(4, 1.5, 11):
        sol, _ = nnls(np.vstack([A, total, lam * rough]),
                      np.concatenate([b, [1e3 * scale], np.zeros(m - 2)]), maxiter=50 * m)
        resid = np.abs(A @ sol - b)
        close = float((resid <= tightness).mean())
        if best is None or close > best[1]:
            best = (sol, close, lam, float((resid <= 1.0 + 1e-9).mean()))
        if close >= target:
            break
    sol, _, lam, inside = best
    p = sol[1:] / scale
    return GridDensity(x, p[1:-1], float(p[0]), float(p[-1]), float(sol[0]), float(lam), inside)


def digital_put(K: np.ndarray, put: np.ndarray, strike: float, step: int = 1) -> np.ndarray:
    """Model-free P(S < strike) from the undiscounted put mids ``step`` strikes either side."""
    j = int(np.flatnonzero(K == strike)[0])
    return (put[..., j + step] - put[..., j - step]) / (K[j + step] - K[j - step])


def butterfly_violations(K: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> tuple[float, float]:
    """Share of adjacent butterflies negative at mid, and negative even crossing the spread."""
    mid = (bid + ask) / 2
    at_mid = mid[..., :-2] - 2 * mid[..., 1:-1] + mid[..., 2:]
    tradable = ask[..., :-2] - 2 * bid[..., 1:-1] + ask[..., 2:]
    return float((at_mid < -1e-9).mean()), float((tradable < -1e-9).mean())
