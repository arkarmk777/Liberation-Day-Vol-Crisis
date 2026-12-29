"""Forwards from put-call parity, and OTM implied-volatility panels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import black
from .config import Config
from .data import Session


def parity_regression(
    C: np.ndarray, P: np.ndarray, spread: np.ndarray, K: np.ndarray, window: float
) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise weighted regression C - P = D (F - K); returns (F, D)."""
    y = C - P
    k0 = K[np.nanargmin(np.abs(y), axis=1)][:, None]
    w = np.where((np.abs(K - k0) <= window) & (spread > 0) & np.isfinite(y), 1 / spread**2, 0.0)
    y = np.where(w > 0, y, 0.0)
    x = K - k0  # centred for conditioning
    sw = w.sum(1)
    mx, my = (w * x).sum(1) / sw, (w * y).sum(1) / sw
    slope = (w * (x - mx[:, None]) * (y - my[:, None])).sum(1) / (w * (x - mx[:, None]) ** 2).sum(1)
    D = -slope
    return k0[:, 0] + mx + my / D, D


def parity_forward(
    C: np.ndarray, P: np.ndarray, valid: np.ndarray, K: np.ndarray, D: np.ndarray, window: float
) -> tuple[np.ndarray, np.ndarray]:
    """Median of K + (C-P)/D near the money; also the cross-strike standard deviation."""
    y = np.where(valid, C - P, np.nan)
    k0 = K[np.nanargmin(np.abs(y), axis=1)][:, None]
    f = np.where(np.abs(K - k0) <= window, K + y / D[:, None], np.nan)
    return np.nanmedian(f, axis=1), np.nanstd(f, axis=1)


def contiguous(valid: np.ndarray, k0: np.ndarray) -> np.ndarray:
    """Drop strikes beyond the first two consecutive missing quotes on either side of k0 (VIX rule)."""
    use = valid.copy()
    for i, j in enumerate(k0):
        pair = ~valid[i, :-1] & ~valid[i, 1:]
        right, left = np.flatnonzero(pair[j:]), np.flatnonzero(pair[:j])
        if right.size:
            use[i, j + right[0]:] = False
        if left.size:
            use[i, : left[-1] + 2] = False
    return use


@dataclass
class Panel:
    """OTM implied vols on a (time, strike) grid for one session."""

    name: str
    kind: str
    expiry: str
    index: pd.DatetimeIndex
    K: np.ndarray
    T: np.ndarray
    D: np.ndarray
    F: np.ndarray
    F_disp: np.ndarray
    ES: np.ndarray
    SPX: np.ndarray
    VIX: np.ndarray
    iv: np.ndarray  # mid IV of the OTM option, NaN if filtered
    half: np.ndarray  # half bid-ask spread in IV units
    otm: np.ndarray  # undiscounted OTM mid; parity-average at K0; NaN if no bid
    call: np.ndarray  # undiscounted mids, unfiltered
    put: np.ndarray
    otm_mid: np.ndarray  # undiscounted OTM mid and half-spread, zero bids kept
    otm_half: np.ndarray

    @property
    def k(self) -> np.ndarray:
        return np.log(self.K[None, :] / self.F[:, None])

    def frame(self) -> pd.DataFrame:
        cols = {"ES": self.ES, "SPX": self.SPX, "VIX": self.VIX, "F": self.F, "T": self.T,
                "F_disp": self.F_disp}
        return pd.DataFrame(cols, index=self.index).assign(session=self.name, kind=self.kind,
                                                            expiry=self.expiry)


def _mids(s: Session) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cb, ca, pb, pa = (s.quotes[k] for k in ("call_bid", "call_ask", "put_bid", "put_ask"))
    two_sided = (cb > 0) & (pb > 0) & (ca > cb) & (pa > pb)
    return (cb + ca) / 2, (pb + pa) / 2, (ca - cb + pa - pb) / 2, two_sided


def year_fraction(index: pd.DatetimeIndex, cfg: Config, expiry: str) -> np.ndarray:
    return (cfg.settlement_time(expiry) - index).total_seconds().to_numpy() / cfg.year_seconds


def implied_rates(snaps: list[Session], cfg: Config) -> pd.DataFrame:
    """Snapshot-level regressed discount factors as rates -ln(D)/T."""
    rows = []
    for s in snaps:
        C, P, spread, ok = _mids(s)
        _, D = parity_regression(C, P, np.where(ok, spread, np.nan), s.strikes, cfg.parity_reg_window)
        T = year_fraction(s.index, cfg, s.expiry)
        rows.append(pd.DataFrame({"session": s.name, "expiry": s.expiry, "D": D, "T": T,
                                  "rate": -np.log(D) / T}, index=s.index))
    return pd.concat(rows)


def pooled_rates(rates: pd.DataFrame) -> dict[str, float]:
    """One rate per expiry: the median of session medians, so long sessions do not dominate."""
    med = rates.groupby(["expiry", "session"])["rate"].median()
    return med.groupby("expiry").median().to_dict()


def build_panel(s: Session, rate: float, cfg: Config) -> Panel:
    """Forward, discounting, quote filters and Black-76 IVs for one session."""
    K, quotes = s.strikes, s.quotes
    T = year_fraction(s.index, cfg, s.expiry)
    D = np.exp(-rate * T)
    C, P, _, two_sided = _mids(s)
    F, disp = parity_forward(C, P, two_sided, K, D, cfg.parity_window)
    is_call = K[None, :] > F[:, None]
    bid = np.where(is_call, quotes["call_bid"], quotes["put_bid"])
    ask = np.where(is_call, quotes["call_ask"], quotes["put_ask"])
    mid = (bid + ask) / 2
    ok = (bid >= cfg.min_bid) & (ask > bid) & (ask - bid <= cfg.max_rel_spread * mid)

    k0 = np.sum(K[None, :] <= F[:, None], axis=1) - 1
    ok = contiguous(ok, k0)

    Fc, Tc, Dc = F[:, None], T[:, None], D[:, None]
    iv = black.implied_vol(np.where(ok, mid, np.nan) / Dc, Fc, K, Tc, is_call)
    # spread in vol units from vega: cheap, and accurate for the spreads that survive
    half = (ask - bid) / 2 / Dc / black.vega(Fc, K, Tc, iv)

    otm = np.where((bid > 0) & (ask > bid), mid, np.nan)
    r = np.arange(len(F))
    otm[r, k0] = (C[r, k0] + P[r, k0]) / 2
    return Panel(s.name, s.kind, s.expiry, s.index, K, T, D, F, disp, s.assets["ES"].to_numpy(),
                 s.assets["SPX"].to_numpy(), s.assets["VIX"].to_numpy(), iv,
                 np.where(np.isfinite(iv), half, np.nan), otm / Dc, C / Dc, P / Dc,
                 np.where(ask > bid, mid, np.nan) / Dc, (ask - bid) / 2 / Dc)


def put_equivalents(panel: Panel, i: int, min_half: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(strikes, put values, half-spreads) from OTM quotes, calls converted by parity.

    A zero-bid quote still bounds the price between 0 and the ask, so it is kept.
    """
    m = np.isfinite(panel.otm_mid[i])
    K = panel.K[m]
    val = panel.otm_mid[i][m] + np.where(K > panel.F[i], K - panel.F[i], 0.0)
    return K, val, np.maximum(panel.otm_half[i][m], min_half)


def iv_at(k_row: np.ndarray, iv_row: np.ndarray, target: float) -> float:
    """Linear-in-variance interpolation; NaN if the target is off the valid grid."""
    m = np.isfinite(iv_row)
    if m.sum() < 2 or target < k_row[m][0] or target > k_row[m][-1]:
        return np.nan
    return float(np.sqrt(np.interp(target, k_row[m], iv_row[m] ** 2)))


def track(panel: Panel, log_moneyness: float) -> np.ndarray:
    k = panel.k
    return np.array([iv_at(k[i], panel.iv[i], log_moneyness) for i in range(len(panel.F))])


def track_strike(panel: Panel, strike: float) -> np.ndarray:
    return panel.iv[:, int(np.flatnonzero(panel.K == strike)[0])]


def atm_slope(panel: Panel, atm: np.ndarray, width: float = 0.75) -> np.ndarray:
    """ATM skew d(sigma)/dk by a local quadratic, |k| <= width * atm * sqrt(T)."""
    out = np.full(len(atm), np.nan)
    for i, k in enumerate(panel.k):
        m = np.isfinite(panel.iv[i]) & (np.abs(k) <= width * atm[i] * np.sqrt(panel.T[i]))
        if m.sum() >= 6 and k[m][0] < 0 < k[m][-1]:
            out[i] = np.polyfit(k[m], panel.iv[i][m], 2, w=1 / np.maximum(panel.half[i][m], 1e-3))[1]
    return out
