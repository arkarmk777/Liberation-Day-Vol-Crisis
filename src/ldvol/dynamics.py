"""Time-series analysis of the volatility index.

Everything is computed within sessions.  Overnight gaps, missing sessions and
the 4->7 April change of expiry are never treated as ordinary increments.  The
effective sample is a handful of sessions, so uncertainty is reported by session
resampling as well as by HAC errors, and mean reversion is tested against a
simulated random walk because OLS invents mean reversion in short samples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

Paths = list[np.ndarray]


def session_levels(df: pd.DataFrame, col: str, minutes: int, sessions: list[str]) -> dict[str, pd.Series]:
    """Every ``minutes``-th snapshot per session; missing snapshots stay missing."""
    out = {}
    for name in sessions:
        s = df.loc[df["session"] == name, col]
        out[name] = s[(s.index.hour * 60 + s.index.minute) % minutes == 0].asfreq(f"{minutes}min")
    return out


def increments(df: pd.DataFrame, minutes: int, sessions: list[str], vol: str = "mfiv", px: str = "ES") -> pd.DataFrame:
    """Paired within-session log changes of the volatility series and of the underlying."""
    v, p = session_levels(df, vol, minutes, sessions), session_levels(df, px, minutes, sessions)
    parts = [pd.DataFrame({"dv": np.log(v[n]).diff(), "r": np.log(p[n]).diff(), "session": n}) for n in sessions]
    return pd.concat(parts).dropna()


# ---------------------------------------------------------------- mean reversion
def ar1_pooled(paths: Paths) -> float:
    """Slope of x_t on x_{t-1} with a separate mean for each session."""
    num = den = 0.0
    for x in paths:
        a, b = x[:-1], x[1:]
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
        num, den = num + a @ b, den + a @ a
    return num / den


def half_life(b: float, minutes: float) -> float:
    """Minutes to halve a deviation; infinite for b >= 1."""
    return float(-np.log(2) / np.log(b) * minutes) if 0 < b < 1 else float("inf")


def simulate_ar1(paths: Paths, b: float, n_sim: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Distribution of the pooled estimate when the true slope is ``b``.

    Innovations are block-resampled from each session's own demeaned changes, so
    volatility differences, fat tails and short-run dependence are kept.
    """
    out_num, out_den = np.zeros(n_sim), np.zeros(n_sim)
    for x in paths:
        d = np.diff(x)
        d = d[np.isfinite(d)]
        d = d - d.mean()
        n = len(d)
        starts = rng.integers(0, n - block + 1, size=(n_sim, int(np.ceil(n / block))))
        eps = d[(starts[..., None] + np.arange(block)).reshape(n_sim, -1)[:, :n]]
        y = np.zeros((n_sim, n + 1))
        for t in range(n):
            y[:, t + 1] = b * y[:, t] + eps[:, t]
        lag, cur = y[:, :-1], y[:, 1:]
        lag, cur = lag - lag.mean(1, keepdims=True), cur - cur.mean(1, keepdims=True)
        out_num += (lag * cur).sum(1)
        out_den += (lag * lag).sum(1)
    return out_num / out_den


def mean_reversion_test(paths: Paths, minutes: float, n_sim: int, block: int, rng: np.random.Generator,
                        grid: np.ndarray | None = None) -> dict[str, float]:
    """Pooled AR(1), Monte Carlo unit-root p-value, and a 90% test-inversion interval for b."""
    b_hat = ar1_pooled(paths)
    null = simulate_ar1(paths, 1.0, n_sim, block, rng)
    grid = np.linspace(0.90, 1.0, 41) if grid is None else grid
    kept = []
    for b in grid:
        sims = simulate_ar1(paths, b, max(n_sim // 4, 200), block, rng)
        if 0.05 <= (sims <= b_hat).mean() <= 0.95:
            kept.append(b)
    crit = np.quantile(null, 0.05)
    power = {f"power_{h}min": float((simulate_ar1(paths, 0.5 ** (minutes / h), n_sim, block, rng) <= crit).mean())
             for h in (30, 60, 120)}
    lo, hi = (min(kept), max(kept)) if kept else (np.nan, np.nan)
    return {"b_hat": b_hat, "half_life_ols": half_life(b_hat, minutes),
            "null_mean": float(null.mean()), "null_half_life": half_life(float(null.mean()), minutes),
            "null": null, "p_unit_root": float((null <= b_hat).mean()), "b_lo": lo, "b_hi": hi,
            "half_life_lo": half_life(lo, minutes), "half_life_hi": half_life(hi, minutes), **power}


# ---------------------------------------------------------------- vol-spot relation
def ols_hac(y: np.ndarray, X: np.ndarray, groups: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray, float]:
    """OLS with Newey-West errors whose lagged products never cross a group boundary."""
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    e = y - X @ beta
    u = X * e[:, None]
    meat = np.zeros((X.shape[1],) * 2)
    for g in pd.unique(groups):
        ug = u[groups == g]
        meat += ug.T @ ug
        for lag in range(1, min(lags, len(ug) - 1) + 1):
            c = ug[lag:].T @ ug[:-lag]
            meat += (1 - lag / (lags + 1)) * (c + c.T)
    r2 = 1 - e @ e / ((y - y.mean()) @ (y - y.mean()))
    return beta, np.sqrt(np.diag(bread @ meat @ bread)), float(r2)


def leverage(inc: pd.DataFrame, lags: int, n_boot: int, rng: np.random.Generator) -> dict[str, float]:
    """d ln(vol) = a + beta * return, symmetric and split by the sign of the return."""
    y, r, g = inc["dv"].to_numpy(), inc["r"].to_numpy(), inc["session"].to_numpy()
    one = np.ones_like(r)
    b, se, r2 = ols_hac(y, np.column_stack([one, r]), g, lags)
    split = np.column_stack([one, np.minimum(r, 0), np.maximum(r, 0)])
    bs, _, _ = ols_hac(y, split, g, lags)
    names = pd.unique(g)
    members = {n: np.flatnonzero(g == n) for n in names}
    sims, gap = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([members[n] for n in rng.choice(names, len(names))])
        sims[i] = np.polyfit(r[idx], y[idx], 1)[0]
        c = np.linalg.lstsq(split[idx], y[idx], rcond=None)[0]
        gap[i] = c[1] - c[2]
    lo, hi = np.percentile(sims, [2.5, 97.5])
    glo, ghi = np.percentile(gap, [2.5, 97.5])
    return {"beta": b[1], "se_hac": se[1], "ci_lo": lo, "ci_hi": hi, "r2": r2, "corr": float(np.corrcoef(y, r)[0, 1]),
            "beta_down": bs[1], "beta_up": bs[2], "gap": bs[1] - bs[2], "gap_lo": glo, "gap_hi": ghi, "n": len(y),
            "n_sessions": len(names)}


def annual_vol(x: pd.Series, minutes: int, session_minutes: float = 390.0) -> float:
    """Root mean square change, scaled to 252 days of RTH length."""
    return float(np.sqrt((x**2).mean() * session_minutes / minutes * 252))


def jump_share(x: pd.Series) -> float:
    """1 - bipower / realised variance (floored at zero)."""
    a = np.abs(x.to_numpy())
    return max(0.0, 1 - np.pi / 2 * (a[1:] * a[:-1]).mean() / (a**2).mean())


# ---------------------------------------------------------------- model comparison
MODELS = {
    "Random walk, Gaussian": (False, False, False),
    "Random walk, Student-t": (False, False, True),
    "Mean-reverting (OU), Gaussian": (True, False, False),
    "Mean-reverting (OU), Student-t": (True, False, True),
    "Random walk + return, Gaussian": (False, True, False),
    "Random walk + return, Student-t": (False, True, True),
    "OU + return, Student-t": (True, True, True),
}


def _design(inc: pd.DataFrame, levels: dict[str, pd.Series], ou: bool, lev: bool) -> np.ndarray:
    cols = [np.ones(len(inc))]
    if ou:  # deviation from the running session mean, known at t-1
        dev = pd.concat([(np.log(s) - np.log(s).expanding().mean()).shift(1) for s in levels.values()])
        key = pd.concat([pd.Series(n, index=s.index) for n, s in levels.items()])
        table = pd.Series(dev.to_numpy(), index=pd.MultiIndex.from_arrays([key, dev.index]))
        cols.append(table.reindex(pd.MultiIndex.from_arrays([inc["session"], inc.index])).fillna(0).to_numpy())
    if lev:
        cols.append(inc["r"].to_numpy())
    return np.column_stack(cols)


def _fit_loglik(y: np.ndarray, X: np.ndarray, student: bool):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    s = (y - X @ beta).std()
    if not student:
        return lambda yy, XX: stats.norm.logpdf(yy, XX @ beta, s)
    size = X.std(0) + (X.std(0) == 0)  # scale parameters to comparable magnitudes

    def nll(p: np.ndarray) -> float:
        return -stats.t.logpdf(y, 2.05 + np.exp(p[-1]), X @ (p[:-2] * s / size), np.exp(p[-2]) * s).sum()

    p = minimize(nll, np.r_[beta * size / s, -0.4, 0.5], method="Nelder-Mead",
                 options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-4}).x
    return lambda yy, XX: stats.t.logpdf(yy, 2.05 + np.exp(p[-1]), XX @ (p[:-2] * s / size), np.exp(p[-2]) * s)


def compare_models(inc: pd.DataFrame, levels: dict[str, pd.Series]) -> pd.DataFrame:
    """Leave-one-session-out log score per observation, relative to the Gaussian random walk."""
    g, y = inc["session"].to_numpy(), inc["dv"].to_numpy()
    scores = {}
    for name, (ou, lev, student) in MODELS.items():
        X = _design(inc, levels, ou, lev)
        per = {}
        for s in pd.unique(g):
            test = g == s
            per[s] = _fit_loglik(y[~test], X[~test], student)(y[test], X[test]).mean()
        scores[name] = per
    per_session = pd.DataFrame(scores).T
    gain = per_session - per_session.iloc[0]
    return pd.DataFrame({"mean_gain": gain.mean(axis=1), "worst_session": gain.min(axis=1),
                         "sessions_better": (gain > 0).sum(axis=1), "sessions": gain.shape[1]})
