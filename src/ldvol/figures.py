"""Report figures.  Each function takes tables and returns a matplotlib figure."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import sabr  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f3f3f3"
SEQ = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#9cc6f3", "#257de0", "#0d3a70"])
WIDTH = 6.5
EXPIRY_NAME = {"20250416": "April expiry", "20250515": "May expiry"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",  # ships with matplotlib, so figures look the same everywhere
    "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "lines.linewidth": 1.1, "figure.constrained_layout.use": True, "pdf.fonttype": 42,
})


def _legend(ax, **kw) -> None:
    for handle in ax.legend(**kw).get_lines():
        handle.set_linewidth(2.0)


class SessionAxis:
    """Minutes of available data laid end to end, so closed hours take no width."""

    def __init__(self, st: pd.DataFrame, gap: int = 25):
        self.start, self.span, pos = {}, {}, 0
        for name, d in st.groupby("session", sort=False):
            length = int((d.index[-1] - d.index[0]).total_seconds() // 60)
            self.start[name] = (pos, d.index[0])
            self.span[name] = (pos, pos + length)
            pos += length + gap
            if name == "RTH 2025-04-09":  # the missing overnight session is shown as a hole
                pos += 200
        self.end = max(b for _, b in self.span.values())
        names = list(self.span)
        self.roll = (self.span["RTH 2025-04-04"][1] + self.span["ETH 2025-04-06"][0]) / 2 if "ETH 2025-04-06" in names else None

    def x(self, name: str, times: pd.DatetimeIndex) -> np.ndarray:
        pos, t0 = self.start[name]
        return pos + np.asarray((times - t0).total_seconds()) / 60

    def x_of(self, t: pd.Timestamp, st: pd.DataFrame) -> float | None:
        for name, d in st.groupby("session", sort=False):
            if d.index[0] - pd.Timedelta("2min") <= t <= d.index[-1]:
                return float(self.x(name, pd.DatetimeIndex([t]))[0])
        return None

    def lines(self, ax, st: pd.DataFrame, col: str, scale: float = 1.0, **kw) -> None:
        label = kw.pop("label", None)
        for name, d in st.groupby("session", sort=False):
            ax.plot(self.x(name, d.index), scale * d[col], label=label, **kw)
            label = None

    def decorate(self, ax, labels: bool = True) -> None:
        ax.set_xlim(-10, self.end + 10)
        for name, (a, b) in self.span.items():
            if name.startswith("ETH"):
                ax.axvspan(a, b, color=BAND, lw=0, zorder=0)
        if self.roll:
            ax.axvline(self.roll, color=INK, lw=0.9)
        ticks = [((a + b) / 2, n) for n, (a, b) in self.span.items() if n.startswith("RTH")]
        ax.set_xticks([t for t, _ in ticks], [f"{int(n[-2:])} Apr" for _, n in ticks] if labels else [])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)


KEY_EVENTS = [("2025-04-02 16:07", "A"), ("2025-04-04 07:21", "B"), ("2025-04-07 10:10", "C"),
              ("2025-04-09 07:00", "D"), ("2025-04-09 13:18", "E")]


def overview(st: pd.DataFrame) -> plt.Figure:
    ax_map = SessionAxis(st)
    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH, 3.5), sharex=True, height_ratios=[1, 1])
    ax_map.lines(a, st, "ES", color=BLUE)
    a.set_title("E-mini S&P 500 future (index points)")
    ax_map.lines(b, st.assign(m=100 * st["mfiv"]), "m", color=BLUE, label="Own index, option expiry's maturity")
    ax_map.lines(b, st, "VIX", color=ORANGE, label="VIX, 30 days")
    b.set_title("Volatility indices (annualised, %)")
    _legend(b, loc="upper left", ncols=1)
    for ax in (a, b):
        ax_map.decorate(ax)
    top = a.get_ylim()[1]
    for t, tag in KEY_EVENTS:
        x = ax_map.x_of(pd.Timestamp(t), st)
        for ax in (a, b):
            ax.axvline(x, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        left = tag != "C"  # C sits next to the roll label
        a.text(x - 12 if left else x + 12, top, tag, ha="right" if left else "left", va="top", fontsize=8, fontweight="bold")
    a.text(ax_map.roll + 15, top, "expiry roll", fontsize=7.5, color=INK, va="top")
    return fig


def surface(panels: list, st: pd.DataFrame) -> plt.Figure:
    ax_map = SessionAxis(st)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.75))
    vmax = 0.70
    for p in panels:
        x = ax_map.x(p.name, p.index)
        step = max(1, len(x) // 200)
        mesh = ax.pcolormesh(x[::step], p.K, np.ma.masked_invalid(p.iv[::step].T), cmap=SEQ, vmin=0.10, vmax=vmax,
                             shading="nearest", rasterized=True)
        ax.plot(x, p.F, color=ORANGE, lw=1.3, label="Forward" if p is panels[0] else None)
    ax_map.decorate(ax)
    ax.grid(False)
    ax.set_ylim(4600, 6600)
    ax.set_ylabel("Strike")
    _legend(ax, loc="upper right", labelcolor=INK)
    fig.colorbar(mesh, ax=ax, pad=0.01, label="Implied vol", format=lambda v, _: f"{100 * v:.0f}%", extend="max")
    for name, xx in (("16 April expiry", ax_map.roll - 40), ("15 May expiry", ax_map.roll + 40)):
        ax.text(xx, 6540, name, ha="right" if "April" in name else "left", va="top", fontsize=8, fontweight="bold")
    return fig


def smiles(slices: list, cfg) -> plt.Figure:
    pick = {"20250416": ["2 Apr 16:00", "3 Apr 16:00", "4 Apr 16:00"],
            "20250515": ["7 Apr 03:05", "9 Apr 13:17", "9 Apr 16:00"]}
    by = {s.label: s for s in slices}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    for ax, (exp, labels) in zip(axes, pick.items()):
        for lab, c in zip(labels, (BLUE, ORANGE, AQUA)):
            s = by[lab]
            p, i, r = s.panel, s.i, s.sabr
            m = np.isfinite(p.iv[i])
            ax.plot(p.K[m], 100 * p.iv[i][m], "o", ms=1.9, color=c, alpha=0.75, mew=0)
            z = np.log(p.K / p.F[i]) / (r["atm"] * np.sqrt(p.T[i]))
            K = p.K[m & (np.abs(z) <= cfg.sabr_max_std)]
            ax.plot(K, 100 * sabr.hagan_iv(p.F[i], K, p.T[i], r["alpha"], cfg.sabr_beta, r["rho"], r["nu"]), color=c, label=lab)
            ax.plot(p.F[i], 100 * r["atm"], marker="D", ms=4.5, color=c, mec="white", mew=0.8)
        ax.set_title(EXPIRY_NAME[exp])
        ax.set_xlabel("Strike")
        _legend(ax, loc="upper right")
    axes[0].set_ylabel("Implied vol (%)")
    return fig


def tracked(st: pd.DataFrame) -> plt.Figure:
    ax_map = SessionAxis(st)
    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH, 3.2), sharex=True, height_ratios=[1.6, 1])
    for col, c, lab in (("put95", ORANGE, "Put, K = 95% of forward"), ("atm", BLUE, "At the money"),
                        ("call105", AQUA, "Call, K = 105% of forward")):
        ax_map.lines(a, st, col, 100, color=c, label=lab, lw=1.0)
    a.set_title("Implied vol at fixed moneyness (%)")
    _legend(a, loc="upper left")
    ax_map.lines(b, st, "skew_norm", color=BLUE, lw=0.9)
    b.set_title("Normalised at-the-money skew, slope × √T (not comparable across the black line)")
    b.set_ylim(-0.42, -0.12)
    for ax in (a, b):
        ax_map.decorate(ax)
    return fig


def sabr_parameters(st: pd.DataFrame) -> plt.Figure:
    ax_map = SessionAxis(st)
    d = st.assign(nt=st["nu"] * np.sqrt(st["T"]))
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 3.5), sharex=True)
    for ax, col, title, k, lim in ((axes[0], "alpha", "α, level (%)", 100, None), (axes[1], "rho", "ρ, asymmetry", 1, (-0.97, -0.63)),
                                   (axes[2], "nt", "ν√T, convexity over the option's life", 1, (0.4, 1.0))):
        ax_map.lines(ax, d, col, k, color=BLUE, lw=0.9)
        ax.set_title(title)
        if lim:
            ax.set_ylim(*lim)
        ax_map.decorate(ax)
    return fig


def densities(slices: list, st: pd.DataFrame) -> plt.Figure:
    pick = {"20250416": ["2 Apr 16:00", "3 Apr 16:00", "4 Apr 16:00"],
            "20250515": ["7 Apr 03:05", "9 Apr 13:17", "9 Apr 16:00"]}
    by = {s.label: s for s in slices}
    fig = plt.figure(figsize=(WIDTH, 4.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1])
    first = None
    for j, (exp, labels) in enumerate(pick.items()):
        ax = fig.add_subplot(gs[0, j], sharey=first)
        first = first or ax
        for lab, c in zip(labels, (BLUE, ORANGE, AQUA)):
            d = by[lab].rnd
            ax.plot(d.x, 1e3 * d.pdf, color=c, label=f"{lab}  ({100 * d.below:.0f}% below 4600)" if d.below > 0.005
                    else f"{lab}  (<1% below 4600)")
        ax.set_title(f"{EXPIRY_NAME[exp]}: density per 1,000 points")
        ax.set_xlim(4600, 6600)
        ax.set_ylim(0, 3.6)
        ax.set_xlabel("SPX at settlement")
        _legend(ax, loc="upper right")
    ax = fig.add_subplot(gs[1, :])
    ax_map = SessionAxis(st)
    ax_map.lines(ax, st, "p5000", 100, color=BLUE, lw=0.9)
    ax.set_title("Risk-neutral probability that SPX settles below 5000 (%)")
    ax.set_ylim(0, 58)
    ax_map.decorate(ax)
    return fig


def event_windows(windows: dict[str, tuple[pd.DataFrame, str]]) -> plt.Figure:
    """``windows``: title -> (fine data, time stamp in the event file)."""
    fig, axes = plt.subplots(2, len(windows), figsize=(WIDTH, 3.1), sharex="col")
    for j, (title, (d, stamp)) in enumerate(windows.items()):
        t = d.index
        axes[0, j].plot(t, d["ES"], color=BLUE, lw=0.9)
        axes[1, j].plot(t, 100 * d["atm"], color=BLUE, lw=0.9)
        axes[0, j].set_title(title)
        for ax in axes[:, j]:
            if stamp:
                ax.axvline(pd.Timestamp(stamp), color=ORANGE, lw=1.6)
            loc = matplotlib.dates.AutoDateLocator(minticks=3, maxticks=4)
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
            ax.margins(x=0.02)
    axes[0, 0].set_ylabel("ES")
    axes[1, 0].set_ylabel("ATM vol (%)")
    return fig


def dynamics(inc: pd.DataFrame, null: pd.DataFrame, mr: pd.DataFrame, lev: pd.DataFrame) -> plt.Figure:
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.45), width_ratios=[1.25, 1])
    may = inc["session"] > "RTH 2025-04-04"
    for mask, c, lab, key in ((~may, BLUE, "April expiry", "Own index, RTH, April expiry"),
                              (may, ORANGE, "May expiry", "Own index, RTH, May expiry")):
        d = inc[mask]
        a.plot(100 * d["r"], 100 * d["dv"], "o", ms=2.4, color=c, alpha=0.55, mew=0)
        x = np.array([d["r"].min(), d["r"].max()])
        a.plot(100 * x, 100 * (lev.loc[key, "beta"] * x), color=c, lw=1.4, label=f"{lab}, slope {lev.loc[key, 'beta']:.1f}".replace("-", "−"))
    a.set_xlabel("5-minute ES return (%)")
    a.set_ylabel("Change in log index (%)")
    a.set_title("Index against futures return, RTH")
    _legend(a, loc="upper right")
    key = "Own index, RTH"
    b.hist(null[key], bins=45, color="#c9c9c9", edgecolor="white", lw=0.3)
    b.axvline(mr.loc[key, "b_hat"], color=BLUE, lw=1.6)
    top = b.get_ylim()[1]
    b.set_ylim(0, 1.25 * top)
    b.text(mr.loc[key, "b_hat"] - 0.0015, 1.2 * top, "estimate from\nthe data", ha="right", va="top", fontsize=7.5)
    b.set_yticks([])
    b.set_xlabel("Estimated AR(1) coefficient, 5 minutes")
    b.set_title("Estimates from simulated random walks")
    b.grid(False)
    return fig
