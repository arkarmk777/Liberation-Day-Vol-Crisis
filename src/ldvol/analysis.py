"""The study itself: turns raw sessions into the tables behind the report."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import density, dynamics, events, hedging, sabr, smile, volindex
from .config import Config
from .data import Session, ladder_breaks, snapshot, snapshot_rows
from .smile import Panel

# Instants shown in the report.  (label, timestamp, role)
INSTANTS: list[tuple[str, str]] = [
    ("2 Apr 16:00", "2025-04-02 16:00"),
    ("3 Apr 09:35", "2025-04-03 09:35"),
    ("3 Apr 16:00", "2025-04-03 16:00"),
    ("4 Apr 16:00", "2025-04-04 16:00"),
    ("7 Apr 03:05", "2025-04-07 03:05"),
    ("7 Apr 10:09", "2025-04-07 10:09"),
    ("7 Apr 10:18", "2025-04-07 10:18"),
    ("7 Apr 16:00", "2025-04-07 16:00"),
    ("8 Apr 16:00", "2025-04-08 16:00"),
    ("9 Apr 01:39", "2025-04-09 01:39"),
    ("9 Apr 13:17", "2025-04-09 13:17"),
    ("9 Apr 13:35", "2025-04-09 13:35"),
    ("9 Apr 16:00", "2025-04-09 16:00"),
    ("10 Apr 12:30", "2025-04-10 12:30"),
    ("10 Apr 16:00", "2025-04-10 16:00"),
]
ANNUAL_RTH_DAYS = 252


def fit_sabr_row(p: Panel, i: int, atm: float, beta: float, cfg: Config,
                 start: tuple[float, float, float] | None = None) -> dict[str, float]:
    """Calibrate one snapshot and record how the fit compares with the bid-ask spread."""
    z = np.log(p.K / p.F[i]) / (atm * np.sqrt(p.T[i]))
    m = np.isfinite(p.iv[i]) & (np.abs(z) <= cfg.sabr_max_std)
    K, iv, half = p.K[m], p.iv[i][m], p.half[i][m]
    if m.sum() < 8:
        return {}
    a, rho, nu = sabr.calibrate(p.F[i], K, p.T[i], iv, np.maximum(half, cfg.iv_halfspread_floor), beta, start)
    err = sabr.hagan_iv(p.F[i], K, p.T[i], a, beta, rho, nu) - iv
    return {"alpha": a, "rho": rho, "nu": nu, "rmse_vp": 100 * np.sqrt((err**2).mean()),
            "inside": (np.abs(err) <= half).mean(), "err_hs": np.sqrt(((err / half) ** 2).mean()),
            "n_strikes": int(m.sum()), "z_lo": float(z[m].min()), "z_hi": float(z[m].max())}


def panel_states(p: Panel, cfg: Config) -> pd.DataFrame:
    """Minute-by-minute state of the smile for one session."""
    df = p.frame()
    df["logES"] = np.log(p.ES)
    atm = df["atm"] = smile.track(p, 0.0)
    df["atm_spread_vp"] = 200 * np.array([  # full bid-ask width of ATM vol, vol points
        np.interp(0.0, k[ok], h[ok]) if (ok := np.isfinite(h)).sum() > 1 else np.nan for k, h in zip(p.k, p.half)])
    df["put95"], df["call105"] = smile.track(p, np.log(0.95)), smile.track(p, np.log(1.05))
    for strike in (4800, 5000, 5200, 5500, 5800):
        df[f"k{strike}"] = smile.track_strike(p, strike)
    df["skew"] = smile.atm_slope(p, atm)
    df["skew_norm"] = df["skew"] * np.sqrt(p.T)  # d sigma / d(standardised moneyness) / atm

    grid = volindex.grid_variance(p.otm, p.K, p.F, p.T)
    tail = volindex.power_tail_variance(p.put, p.call, p.K, p.T)
    floor = volindex.tail_lower_bound(p.put, p.K, p.T)
    df["mfiv_grid"], df["mfiv"] = np.sqrt(grid), np.sqrt(grid + tail)
    df["mfiv_floor"], df["tail_share"] = np.sqrt(grid + floor), tail / (grid + tail)
    # central differences; the wider step at 5000 halves quote noise
    df["p5000"] = density.digital_put(p.K, p.put, 5000.0, step=2)
    df["p4625"] = density.digital_put(p.K, p.put, 4625.0)

    rows, start = [], None
    for i in range(len(p.F)):
        fit = fit_sabr_row(p, i, atm[i], cfg.sabr_beta, cfg, start) if np.isfinite(atm[i]) else {}
        # a warm start pinned near |rho| = 1 can trap the optimiser
        start = (fit["alpha"], fit["rho"], fit["nu"]) if fit and abs(fit["rho"]) < 0.97 else None
        rows.append(fit)
    return df.join(pd.DataFrame(rows, index=df.index))


def realised_vol(session: Session, minutes: int = 5) -> float:
    """Annualised RTH volatility of ES from ``minutes`` returns (no overnight variance)."""
    r = np.log(session.assets["ES"].resample(f"{minutes}min").last()).diff().dropna()
    return float(np.sqrt((r**2).mean() * 390 / minutes * ANNUAL_RTH_DAYS))


def session_table(sessions: list[Session], st: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in sessions:
        d, es = st[st["session"] == s.name], s.assets["ES"]
        rows.append({"session": s.name, "expiry": s.expiry, "es_open": es.iloc[0], "es_close": es.iloc[-1],
                     "es_low": es.min(), "es_high": es.max(), "es_ret_pct": 100 * (es.iloc[-1] / es.iloc[0] - 1),
                     "atm_open": d["atm"].iloc[0], "atm_close": d["atm"].iloc[-1], "atm_max": d["atm"].max(),
                     "mfiv_open": d["mfiv"].iloc[0], "mfiv_close": d["mfiv"].iloc[-1], "mfiv_max": d["mfiv"].max(),
                     "vix_open": d["VIX"].dropna().iloc[0], "vix_close": d["VIX"].iloc[-1], "vix_max": d["VIX"].max(),
                     "index_minus_vix": (100 * d["mfiv"] - d["VIX"]).median(),
                     "tail_share": d["tail_share"].median(), "grid_only_close": d["mfiv_grid"].iloc[-1],
                     "realised": realised_vol(s) if s.kind == "RTH" else np.nan,
                     "days_to_settle": d["T"].mean() * 365, "f_disp": d["F_disp"].median(),
                     "es_minus_f_sd": (d["ES"] - d["F"]).std(),
                     "spread_vp": d["atm_spread_vp"].median(), "n_minutes": len(d)})
    return pd.DataFrame(rows).set_index("session")


def cash_closes(st: pd.DataFrame) -> pd.DataFrame:
    """SPX, ES, VIX and ATM vol at each 16:00."""
    return st[(st["kind"] == "RTH") & (st.index.strftime("%H:%M") == "16:00")][
        ["SPX", "ES", "F", "VIX", "atm", "mfiv", "put95", "call105", "skew_norm", "p5000", "p4625"]]


def locate(panels: list[Panel], when: pd.Timestamp) -> tuple[Panel, int]:
    for p in panels:
        hit = np.flatnonzero(p.index == when)
        if hit.size:
            return p, int(hit[0])
    raise KeyError(f"no snapshot at {when}")


@dataclass
class Slice:
    label: str
    panel: Panel
    i: int
    rnd: density.GridDensity
    svi: density.RND
    sabr: dict[str, float]


def fit_slice(label: str, when: str, panels: list[Panel], st: pd.DataFrame, cfg: Config) -> Slice:
    p, i = locate(panels, pd.Timestamp(when))
    K, val, half = smile.put_equivalents(p, i)
    rnd = density.fit_density(K, val, half, p.K[0], p.K[-1])
    m = np.isfinite(p.iv[i])
    par = density.fit_svi(p.k[i][m], p.T[i], p.iv[i][m], np.maximum(p.half[i][m], cfg.iv_halfspread_floor),
                          cfg.svi_k_range, cfg.svi_penalty)
    row = st.loc[(st.index == pd.Timestamp(when)) & (st["session"] == p.name)].iloc[0]
    return Slice(label, p, i, rnd, density.RND(p.F[i], p.T[i], par), row.to_dict())


def slice_table(slices: list[Slice], cfg: Config, other_settlement: Config) -> pd.DataFrame:
    """Densities, truncation, SABR diagnostics and settlement sensitivity at the chosen instants."""
    rows = []
    for s in slices:
        p, i, r, d = s.panel, s.i, s.sabr, s.rnd
        F, T, K = p.F[i], p.T[i], p.K
        T2 = float(smile.year_fraction(p.index[[i]], other_settlement, p.expiry)[0])
        grid = r["mfiv_grid"] ** 2
        svi_tail = volindex.tail_variance(s.svi.iv, F, T, K[0], K[-1])
        z = np.log(K / F) / (r["atm"] * np.sqrt(T))
        core = K[np.isfinite(p.iv[i]) & (np.abs(z) <= cfg.sabr_max_std)]
        hagan = sabr.hagan_iv(F, core, T, r["alpha"], cfg.sabr_beta, r["rho"], r["nu"])
        mc = sabr.mc_iv(F, core, T, r["alpha"], r["rho"], r["nu"], seed=cfg.seed)
        fine = np.arange(K[0], K[-1] + 1, 5.0)
        hd = sabr.hagan_density(F, fine, T, r["alpha"], cfg.sabr_beta, r["rho"], r["nu"])
        med = d.quantile(0.5)
        q25, q75, q05, q95 = (d.quantile(q) for q in (0.25, 0.75, 0.05, 0.95))
        bid = p.otm_mid[i] - p.otm_half[i]
        same_side = K <= F
        vio = density.butterfly_violations(K[same_side], bid[same_side], (p.otm_mid[i] + p.otm_half[i])[same_side])
        rows.append({
            "label": s.label, "time": p.index[i], "expiry": p.expiry, "days": T * 365, "F": F, "ES": r["ES"],
            "VIX": r["VIX"], "atm": r["atm"], "mfiv": r["mfiv"], "mfiv_grid": r["mfiv_grid"],
            "mfiv_floor": r["mfiv_floor"], "mfiv_svi": np.sqrt(grid + svi_tail), "tail_share": r["tail_share"],
            "put95": r["put95"], "call105": r["call105"], "skew_norm": r["skew_norm"],
            "alpha": r["alpha"], "rho": r["rho"], "nu": r["nu"], "nu_sqrt_T": r["nu"] * np.sqrt(T),
            "sabr_rmse_vp": r["rmse_vp"], "sabr_inside": r["inside"], "sabr_z_lo": r["z_lo"],
            "hagan_minus_mc_max_vp": 100 * np.max(np.abs(hagan - mc)), "hagan_minus_mc_atm_vp": 100 * float(
                np.interp(F, core, hagan - mc)),
            "hagan_min_density": hd.min() * 1e4, "hagan_negative_below": fine[hd < 0].max() if (hd < 0).any() else np.nan,
            "mass_below": d.below, "mass_inside": d.mass.sum(), "mass_above": d.above,
            "mean_minus_F": d.mean(p.call[i, -1]) - F, "min_pdf": d.pdf.min(), "smoothing": d.smoothing,
            "inside_spread": d.inside_spread, "p_below_4625": float(d.cdf(4625.0)),
            "digital_4625": density.digital_put(K, p.put[i], 4625.0), "svi_below_4600": float(s.svi.cdf(4600.0)),
            "max_cdf_gap_svi": float(np.max(np.abs(d.cdf(K) - s.svi.cdf(K)))),
            "p_below_5000": float(d.cdf(5000.0)), "p_below_5200": float(d.cdf(5200.0)),
            "p_above_5500": 1 - float(d.cdf(5500.0)), "p_drop10": float(d.cdf(0.9 * F)) if 0.9 * F > K[0] else np.nan,
            "p_drop5": float(d.cdf(0.95 * F)) if 0.95 * F > K[0] else np.nan, "p_up5": 1 - float(d.cdf(1.05 * F)),
            "q05": q05, "q25": q25, "median": med, "q75": q75, "q95": q95, "iqr": q75 - q25,
            "bowley": (q75 + q25 - 2 * med) / (q75 - q25),
            "butterfly_neg_mid": vio[0], "butterfly_neg_tradable": vio[1],
            "other_settlement_ratio": np.sqrt(T / T2)})
    return pd.DataFrame(rows).set_index("label")


def beta_table(panels: list[Panel], st: pd.DataFrame, cfg: Config, every: int = 30) -> pd.DataFrame:
    """Does the fixed beta matter?  Refit every ``every`` minutes under the alternatives."""
    rows = []
    for p in panels:
        atm = st.loc[st["session"] == p.name, "atm"].to_numpy()
        for i in range(0, len(p.F), every):
            for beta in cfg.sabr_beta_alternatives:
                fit = fit_sabr_row(p, i, atm[i], beta, cfg)
                if fit:
                    rows.append({"expiry": p.expiry, "beta": beta, **{k: fit[k] for k in ("rho", "nu", "rmse_vp", "inside")}})
    return pd.DataFrame(rows).groupby(["expiry", "beta"]).median()


def sabr_table(st: pd.DataFrame) -> pd.DataFrame:
    d = st.assign(nu_sqrt_T=st["nu"] * np.sqrt(st["T"]))
    g = d.groupby("session", sort=False)
    out = g[["alpha", "rho", "nu", "nu_sqrt_T", "rmse_vp", "inside", "err_hs", "skew_norm"]].median()
    for c in ("alpha", "rho", "nu"):
        out[f"{c}_lo"], out[f"{c}_hi"] = g[c].quantile(0.05), g[c].quantile(0.95)
    out.insert(0, "expiry", g["expiry"].first())
    return out


def roll_table(st: pd.DataFrame) -> pd.DataFrame:
    """Last snapshot of 4 April against the first with a VIX print after the weekend."""
    before = st[st["session"] == "RTH 2025-04-04"].iloc[-1]
    after = st[(st["session"] == "ETH 2025-04-06") & st["VIX"].notna()].iloc[0]
    first = st[st["session"] == "ETH 2025-04-06"].iloc[0]
    cols = ["ES", "VIX", "atm", "mfiv", "mfiv_grid", "skew", "skew_norm", "rho", "nu", "T"]
    out = pd.DataFrame({"before": before[cols], "first": first[cols], "after": after[cols]}).astype(float)
    out.loc["nu_sqrt_T"] = out.loc["nu"] * np.sqrt(out.loc["T"])
    out.loc["atm_total_sd"] = out.loc["atm"] * np.sqrt(out.loc["T"])
    return out


# ------------------------------------------------------------------ dynamics
def dynamics_tables(st: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    names = list(dict.fromkeys(st["session"]))
    rth = [n for n in names if n.startswith("RTH")]
    eth = [n for n in names if n.startswith("ETH")]
    m, lags = cfg.dyn_minutes, cfg.block_len
    st = st.assign(vix=st["VIX"])

    mr, lev = {}, {}
    for label, col, group in (("Own index, RTH", "mfiv", rth), ("Own index, overnight", "mfiv", eth),
                              ("ATM vol, RTH", "atm", rth), ("VIX, RTH", "vix", rth)):
        paths = [np.log(s.to_numpy()) for s in dynamics.session_levels(st, col, m, group).values()]
        mr[label] = dynamics.mean_reversion_test(paths, m, cfg.n_boot, cfg.block_len, rng)
        lev[label] = dynamics.leverage(dynamics.increments(st, m, group, col), lags, cfg.n_boot, rng)

    # One level shift inside a session pushes AR(1) towards a unit root, so repeat without it.
    cut = pd.Timestamp(cfg.level_shift)
    shifted = f"RTH {cut:%Y-%m-%d}"
    for label, col in (("Own index", "mfiv"), ("VIX", "vix")):
        lv = dynamics.session_levels(st, col, m, rth)
        without = [np.log(s.to_numpy()) for n, s in lv.items() if n != shifted]
        split = [np.log(x.to_numpy()) for x in (lv[shifted][lv[shifted].index < cut], lv[shifted][lv[shifted].index >= cut])]
        mr[f"{label}, without 9 April"] = dynamics.mean_reversion_test(without, m, cfg.n_boot, cfg.block_len, rng)
        mr[f"{label}, 9 April split"] = dynamics.mean_reversion_test(without + split, m, cfg.n_boot, cfg.block_len, rng)

    null = pd.DataFrame({k: v.pop("null") for k, v in mr.items()})
    pre, crash = [n for n in rth if n <= "RTH 2025-04-04"], [n for n in rth if n > "RTH 2025-04-04"]
    for label, group in (("Own index, RTH, April expiry", pre), ("Own index, RTH, May expiry", crash)):
        lev[label] = dynamics.leverage(dynamics.increments(st, m, group), lags, cfg.n_boot, rng)
    for label, col, group in (("VIX, RTH, April expiry", "vix", pre), ("VIX, RTH, May expiry", "vix", crash),
                              ("Listed strikes only, RTH", "mfiv_grid", rth)):
        lev[label] = dynamics.leverage(dynamics.increments(st, m, group, col), lags, cfg.n_boot, rng)

    clock = {}  # realised vol of ATM vol on a full trading day, to match the life of the option
    for expiry, d in st.groupby("expiry"):
        here = list(dict.fromkeys(d["session"]))
        day = sum(np.mean([(dynamics.increments(st, m, [n], "atm")["dv"] ** 2).sum() for n in here if n.startswith(k)])
                  for k in ("RTH", "ETH"))
        clock[expiry] = {"volvol_day": np.sqrt(ANNUAL_RTH_DAYS * day), "nu": d["nu"].median()}

    per = {}
    for n in names:
        inc = dynamics.increments(st, m, [n])
        X = np.column_stack([np.ones(len(inc)), inc["r"]])
        b, se, r2 = dynamics.ols_hac(inc["dv"].to_numpy(), X, inc["session"].to_numpy(), lags)
        path = [np.log(dynamics.session_levels(st, "mfiv", m, [n])[n].to_numpy())]
        # SSR: move of ATM vol per unit of skew-times-return; 1 = sticky strike
        d = st[st["session"] == n]
        lv = dynamics.session_levels(st, "atm", m, [n])[n]
        sk = dynamics.session_levels(st, "skew", m, [n])[n].shift(1)
        r = np.log(dynamics.session_levels(st, "F", m, [n])[n]).diff()
        ok = pd.DataFrame({"y": lv.diff(), "x": sk * r}).dropna()
        per[n] = {"beta": b[1], "se_hac": se[1], "r2": r2, "ar1": dynamics.ar1_pooled(path),
                  "ssr": float((ok["x"] * ok["y"]).sum() / (ok["x"] ** 2).sum()),
                  "corr_atm": float(np.corrcoef(*dynamics.increments(st, m, [n], "atm")[["dv", "r"]].T.to_numpy())[0, 1]),
                  "volvol_atm": dynamics.annual_vol(dynamics.increments(st, m, [n], "atm")["dv"], m),
                  "volvol": dynamics.annual_vol(inc["dv"], m), "jump_share": dynamics.jump_share(inc["dv"]),
                  "kurtosis": float(inc["dv"].kurt()), "sabr_rho": d["rho"].median(), "sabr_nu": d["nu"].median()}

    sig = {}
    for k in cfg.signature_minutes:
        for col in ("mfiv", "atm"):
            inc = dynamics.increments(st, k, rth, col)
            sig[(col, k)] = {"volvol": dynamics.annual_vol(inc["dv"], k), "corr": inc["dv"].corr(inc["r"]),
                             "autocorr": float(np.mean([g.autocorr(1) for _, g in inc.groupby("session")["dv"]])),
                             "beta": float(np.polyfit(inc["r"], inc["dv"], 1)[0]), "n": len(inc)}
    models = dynamics.compare_models(dynamics.increments(st, m, rth), dynamics.session_levels(st, "mfiv", m, rth))
    sig_df = pd.DataFrame(sig).T
    sig_df.index.names = ["series", "minutes"]
    return {"mean_reversion": pd.DataFrame(mr).T, "leverage": pd.DataFrame(lev).T,
            "dynamics_by_session": pd.DataFrame(per).T, "vol_of_vol_clock": pd.DataFrame(clock).T, "sampling_frequency": sig_df, "model_comparison": models,
            "unit_root_null": null}


def hedging_tables(panels: list[Panel], st: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    errors = []
    for p in panels:
        if p.kind == "RTH":
            d = st[st["session"] == p.name]
            errors.append(hedging.hedge_errors(p, d["atm"].to_numpy(), d["skew"].to_numpy(), cfg.dyn_minutes))
    by_session, pooled = hedging.compare(pd.concat(errors), cfg.n_boot, np.random.default_rng(cfg.seed))
    return {"hedging_by_session": by_session, "hedging_pooled": pd.DataFrame({"value": pooled})}


# ------------------------------------------------------------------ events
def event_tables(sessions: list[Session], st: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    ev = events.load_events(cfg.events_path)
    spans = pd.DataFrame([{"session": s.name, "start": s.index[0], "end": s.index[-1]} for s in sessions])
    es = {s.name: s.assets["ES"] for s in sessions}
    h_long = max(cfg.event_horizons_min)
    cols = ["logES", "atm", "mfiv", "skew", "VIX", "p5000"]
    rows = []
    for _, e in ev.iterrows():
        t = e["time"]
        cover = events.classify(t, spans, h_long)
        row = {"time": t, "actor": e["actor"], "type": e["type"], "coverage": cover}
        hit = spans[(spans["start"] <= t) & (t <= spans["end"])]
        if not hit.empty:
            name = hit["session"].iloc[0]
            row["session"] = name
            for h in cfg.event_horizons_min:
                if t + pd.Timedelta(minutes=h) > hit["end"].iloc[0] + pd.Timedelta("1min"):
                    continue
                ch = events.around(st, t, name, cfg.event_pre_min, h, cols)
                row |= {f"es_bp_{h}": 1e4 * ch["logES"], f"atm_vp_{h}": 100 * ch["atm"],
                        f"mfiv_vp_{h}": 100 * ch["mfiv"], f"vix_{h}": ch["VIX"], f"p5000_pp_{h}": 100 * ch["p5000"]}
                row[f"rank_{h}"] = events.placebo_rank(st, name, h + cfg.event_pre_min, ch["logES"],
                                                       t - pd.Timedelta(minutes=cfg.event_pre_min))
            audit = events.audit_stamp(es, ev["time"], t, cfg.event_search_min, cfg.event_move_min)
            row |= audit
            row["stamp_flag"] = bool(abs(audit["lag_min"]) >= cfg.timestamp_flag_min
                                     and abs(audit["near_bp"]) >= cfg.timestamp_flag_ratio * abs(audit["stamp_bp"])
                                     and audit["near_rank"] >= cfg.timestamp_flag_rank
                                     and not audit["stamp_rank"] >= cfg.timestamp_ok_rank
                                     and not audit["near_other_event"])
        else:
            prev, nxt = spans[spans["end"] < t], spans[spans["start"] > t]
            if len(prev) and len(nxt):
                a, b = prev.iloc[-1], nxt.iloc[0]
                row |= {"gap_from": a["end"], "gap_to": b["start"],
                        "gap_es_bp": 1e4 * np.log(es[b["session"]].iloc[0] / es[a["session"]].iloc[-1])}
        rows.append(row)
    table = pd.DataFrame(rows)

    gaps = []
    for a, b in zip(sessions[:-1], sessions[1:]):
        da, db = st[st["session"] == a.name].iloc[-1], st[st["session"] == b.name].iloc[0]
        inside = ev[(ev["time"] > a.index[-1]) & (ev["time"] < b.index[0])]
        gaps.append({"from": a.index[-1], "to": b.index[0], "hours": (b.index[0] - a.index[-1]).total_seconds() / 3600,
                     "es_bp": 1e4 * np.log(b.assets["ES"].iloc[0] / a.assets["ES"].iloc[-1]),
                     "atm_vp": 100 * (db["atm"] - da["atm"]) if a.expiry == b.expiry else np.nan,
                     "same_expiry": a.expiry == b.expiry, "events_inside": len(inside)})
    top = events.largest_moves(es, ev, 10)
    return {"event_reactions": table, "session_gaps": pd.DataFrame(gaps), "largest_moves": top}


def fine_window(s: Session, start: str, end: str, rate: float, cfg: Config) -> pd.DataFrame:
    """Three-second ES, forward and ATM vol in one event window, torn cross-sections dropped."""
    rows = np.flatnonzero((s.index >= start) & (s.index <= end) & (ladder_breaks(s) == 0))
    p = smile.build_panel(s.take(rows), rate, cfg)
    df = p.frame()[["ES", "F", "VIX"]]
    df["atm"] = smile.track(p, 0.0)
    df["spread_vp"] = [200 * np.interp(0, k[np.isfinite(h)], h[np.isfinite(h)]) for k, h in zip(p.k, p.half)]
    df["p5000"] = density.digital_put(p.K, p.put, 5000.0, step=2)
    return df


def extremes(sessions: list[Session]) -> pd.DataFrame:
    """Three-second ES extremes that date the crash low, the retest and the rebound."""
    by = {s.name: s.assets["ES"] for s in sessions}
    full = pd.concat([v.rename("ES") for v in by.values()])

    def low(x: pd.Series) -> dict[str, object]:
        return {"time": x.idxmin(), "ES": x.min()}

    def high(x: pd.Series) -> dict[str, object]:
        return {"time": x.idxmax(), "ES": x.max()}

    rows = {
        "pre_announcement": {"time": full[: pd.Timestamp("2025-04-02 16:00")].index[-1], "ES": full[: pd.Timestamp("2025-04-02 16:00")].iloc[-1]},
        "announcement_spike": high(by["RTH 2025-04-02"]),
        "first_overnight": {"time": by["ETH 2025-04-02"].index[0], "ES": by["ETH 2025-04-02"].iloc[0]},
        "crash_low": low(full), "rth_low": low(by["RTH 2025-04-07"]),
        "rumour_peak": high(by["RTH 2025-04-07"]),
        "low_8apr": low(by["RTH 2025-04-08"]), "retest_low": low(by["ETH 2025-04-08"]),
        "pre_pause": {"time": full[: pd.Timestamp("2025-04-09 13:17")].index[-1], "ES": full[: pd.Timestamp("2025-04-09 13:17")].iloc[-1]},
        "pause_high": high(by["RTH 2025-04-09"]), "low_10apr": low(by["RTH 2025-04-10"]),
    }
    return pd.DataFrame(rows).T


def rate_sensitivity(snaps: list[Session], rates: dict[str, float], cfg: Config, alt: float = 0.043) -> pd.DataFrame:
    """Median effect on ATM vol and forward of replacing the pooled parity rate by ``alt``."""
    rows = []
    for s in snaps:
        few = s.take(np.arange(0, len(s.index), 30))
        a, b = smile.build_panel(few, rates[s.expiry], cfg), smile.build_panel(few, alt, cfg)
        rows.append({"session": s.name, "d_atm_vp": 100 * np.nanmedian(np.abs(smile.track(b, 0) - smile.track(a, 0))),
                     "d_F": np.median(np.abs(b.F - a.F))})
    return pd.DataFrame(rows).set_index("session")


def make_snapshots(sessions: list[Session], cfg: Config) -> list[Session]:
    return [snapshot(s, cfg.snapshot, cfg.max_staleness_s, cfg.snapshot_lookback_s, min_strikes=5) for s in sessions]


def torn_share(sessions: list[Session], cfg: Config) -> pd.DataFrame:
    """How often the raw end-of-minute cross-section is torn, and how often no clean one is near."""
    rows = []
    for s, snap in zip(sessions, make_snapshots(sessions, cfg)):
        raw, _ = snapshot_rows(s.index, cfg.snapshot, cfg.max_staleness_s)
        rows.append({"session": s.name, "torn_raw": (ladder_breaks(s)[raw] > 0).mean(),
                     "torn_after": (ladder_breaks(snap) > 0).mean()})
    return pd.DataFrame(rows).set_index("session")


def swap_settlement(cfg: Config) -> Config:
    return replace(cfg, settlement="pm" if cfg.settlement == "am" else "am")
