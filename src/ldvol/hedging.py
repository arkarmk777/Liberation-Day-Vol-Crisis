"""How far a Black-76 delta misses, and how much of the miss the smile predicts.

An out-of-the-money option is held over one interval and hedged with the ES
future.  With delta_BS, the error left is roughly vega times the change in the
option's own fixed-strike vol.  If ATM vol moves by R * skew * return (R is the
skew stickiness ratio), fixed-strike vol moves by about (R - 1) * skew * return,
so the error should line up with ``x = vega * skew * return``.  One coefficient
c = R - 1 is estimated on other sessions and scored on the session held out.

This measures hedging error at mid prices.  It is not a trading strategy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import black
from .smile import Panel


def hedge_errors(p: Panel, atm: np.ndarray, skew: np.ndarray, minutes: int, width: float = 1.0) -> pd.DataFrame:
    """One row per (time, strike): the Black-76 hedging error ``e`` and its predictor ``x``.

    Everything except the outcome is known at the start of the interval.  The
    contract is the side that is out of the money at the start, followed at mid.
    """
    clock = p.index.hour * 60 + p.index.minute
    rows = np.flatnonzero(clock % minutes == 0)
    step = pd.Timedelta(minutes=minutes)
    parts = []
    for i, j in zip(rows[:-1], rows[1:]):
        if p.index[j] - p.index[i] != step or not np.isfinite(atm[i] * skew[i]):
            continue
        F, T, iv = p.F[i], p.T[i], p.iv[i]
        ok = np.isfinite(iv) & (np.abs(np.log(p.K / F)) <= width * atm[i] * np.sqrt(T))
        K, s = p.K[ok], iv[ok]
        is_call = K > F
        now = np.where(is_call, p.call[i][ok], p.put[i][ok])
        later = np.where(is_call, p.call[j][ok], p.put[j][ok])
        sd = s * np.sqrt(T)
        delta = norm.cdf(np.log(F / K) / sd + sd / 2) - np.where(is_call, 0.0, 1.0)
        d_es = p.ES[j] - p.ES[i]
        parts.append(pd.DataFrame({
            "time": p.index[i], "session": p.name, "expiry": p.expiry, "K": K, "e": later - now - delta * d_es,
            "x": black.vega(F, K, T, s) * skew[i] * d_es / F, "half": p.otm_half[i][ok]}))
    return pd.concat(parts, ignore_index=True).dropna()


def _fit(d: pd.DataFrame) -> float:
    return float((d["e"] * d["x"]).sum() / (d["x"] ** 2).sum())


def compare(errors: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, float]]:
    """Per-session mean squared error under four hedges, and pooled reductions.

    Strikes at one instant share the same shock, so errors are first averaged
    across strikes; confidence intervals resample whole sessions.
    ``past`` fits only on earlier sessions and is undefined for the first one.
    """
    rows = {}
    names = list(dict.fromkeys(errors["session"]))
    for k, n in enumerate(names):
        test, train = errors[errors["session"] == n], errors[errors["session"] != n]
        past = errors[errors["session"].isin(names[:k])]
        c, cp = _fit(train), _fit(past) if k else np.nan

        def mse(coef: float) -> float:
            return float(((test["e"] - coef * test["x"]) ** 2).groupby(test["time"]).mean().mean())

        rows[n] = {"n_times": test["time"].nunique(), "c_other": c, "c_past": cp, "c_own": _fit(test),
                   "mse_bs": mse(0.0), "mse_ssr2": mse(1.0), "mse_other": mse(c), "mse_past": mse(cp) if k else np.nan,
                   "half_spread": float(test["half"].median())}
    t = pd.DataFrame(rows).T
    for m in ("ssr2", "other", "past"):
        t[f"cut_{m}"] = 1 - t[f"mse_{m}"] / t["mse_bs"]

    def pooled(d: pd.DataFrame, m: str) -> float:
        return 1 - float((d["n_times"] * d[f"mse_{m}"]).sum() / (d["n_times"] * d["mse_bs"]).sum())

    out = {"n_times": int(t["n_times"].sum()), "rmse_bs": float(np.sqrt((t["n_times"] * t["mse_bs"]).sum() / t["n_times"].sum())),
           "half_spread": float(errors["half"].median())}
    for m in ("ssr2", "other", "past"):
        scored = t.dropna(subset=[f"mse_{m}"])
        out[f"cut_{m}"] = pooled(scored, m)
        sims = [pooled(scored.iloc[rng.integers(0, len(scored), len(scored))], m) for _ in range(n_boot)]
        out[f"cut_{m}_lo"], out[f"cut_{m}_hi"] = np.percentile(sims, [2.5, 97.5])
        out[f"better_{m}"] = int((t[f"cut_{m}"] > 0).sum())
        out[f"sessions_{m}"] = int(t[f"cut_{m}"].notna().sum())
    return t, out
