"""Numbers for the report: every figure quoted in the text comes from here or from a results table."""

from __future__ import annotations

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .config import REPO_ROOT, Config


def _at(window: pd.DataFrame, t: str) -> pd.Series:
    """Last row at or before ``t``."""
    return window[: pd.Timestamp(t)].iloc[-1]


def _abs_skew(inst: pd.DataFrame, label: str) -> float:
    """ATM slope in vol points per one-standard-deviation move in the strike."""
    return float(100 * inst.loc[label, "skew_norm"] * inst.loc[label, "atm"])


def _between(s: pd.Series, a: str, b: str) -> pd.Series:
    """Exact bounds: a bare string would take in the whole final minute."""
    return s[pd.Timestamp(a): pd.Timestamp(b)]


def summarise(tb: dict[str, pd.DataFrame], st: pd.DataFrame, pooled: dict[str, float], cfg: Config) -> dict[str, object]:
    """Derived quantities that are not a single cell of a results table."""
    gaps = tb["session_gaps"]
    ex, inst, sess, close = tb["extremes"], tb["instants"], tb["sessions"], tb["cash_closes"]
    es = ex["ES"].astype(float)
    pre, low = es["pre_announcement"], es["crash_low"]
    es_9 = float(close.loc["2025-04-09 16:00", "ES"])
    apr, may = st[st["expiry"] == "20250416"], st[st["expiry"] == "20250515"]
    vix = st["VIX"].dropna()
    spx = close["SPX"]
    ann, rum, pause = tb["window_announcement"], tb["window_false_report"], tb["window_pause"]
    basis = tb["data_audit"].dropna(subset=["basis_median"])
    eth = basis[basis.index.str.startswith("ETH")]
    sab = tb["sabr_by_session"]
    dyn = tb["dynamics_by_session"]
    rth_dyn = dyn[dyn.index.str.startswith("RTH")]
    ev = tb["event_reactions"]
    night = st[st["session"] == "ETH 2025-04-03"]
    nu_t = st["nu"] * np.sqrt(st["T"])
    out: dict[str, object] = {
        "n_sessions": len(sess), "n_minutes": len(st), "rate_apr": pooled["20250416"], "rate_may": pooled["20250515"],
        "session_rate_min": tb["implied_rates"]["rate"].min(), "session_rate_max": tb["implied_rates"]["rate"].max(),
        "D_min": tb["implied_rates"]["D"].min(), "D_max": tb["implied_rates"]["D"].max(),
        "rate_effect_vp": tb["rate_sensitivity"]["d_atm_vp"].max(), "rate_effect_F": tb["rate_sensitivity"]["d_F"].max(),
        "eth_basis_sd_max": eth["basis_std"].max(), "eth_basis_sunday": eth.loc["ETH 2025-04-06", "basis_median"],
        "eth_basis_lo": eth["basis_median"].drop("ETH 2025-04-06").min(), "eth_basis_hi": eth["basis_median"].max(),
        "sunday_spx_error": sess.loc["ETH 2025-04-06", "es_open"] - eth.loc["ETH 2025-04-06", "basis_median"]
        - float(st[st["session"] == "ETH 2025-04-06"]["F"].iloc[0]),
        "rth_basis_max": basis["basis_max"].max(), "basis_max_9apr": basis.loc["RTH 2025-04-09", "basis_max"], "f_disp_max": sess["f_disp"].max(),
        "max_gap_min": tb["data_audit"]["max_gap_s"].max() / 60,
        "torn_raw": tb["torn_quotes"]["torn_raw"].mean(), "torn_after": tb["torn_quotes"]["torn_after"].mean(),
        # path of the market
        "fall_pct": 100 * (low / pre - 1), "rebound_pct": 100 * (es_9 / low - 1), "es_9apr": es_9,
        "recovered": (es_9 - low) / (pre - low), "gap_bp": 1e4 * np.log(es["first_overnight"] / float(ann["ES"].iloc[-1])),
        "gap_pct": 100 * (es["first_overnight"] / float(ann["ES"].iloc[-1]) - 1),
        "spike_pct": 100 * (es["announcement_spike"] / _at(ann, "2025-04-02 16:12:30")["ES"] - 1),
        "rumour_pct": 100 * (es["rumour_peak"] / _at(rum, "2025-04-07 10:09")["ES"] - 1),
        "rumour_giveback": (es["rumour_peak"] - rum["ES"][pd.Timestamp("2025-04-07 10:18"):].min()) / (es["rumour_peak"] - _at(rum, "2025-04-07 10:09")["ES"]),
        "rumour_lag": float(ev.loc[ev["type"] == "False pause report", "lag_min"].iloc[0]),
        "denial_lag": float(ev.loc[ev["type"] == "Denial", "lag_min"].iloc[0]),
        "retest_vs_low": es["retest_low"] - low,
        "pause_10min_pct": 100 * (_at(pause, "2025-04-09 13:28")["ES"] / _at(pause, "2025-04-09 13:18")["ES"] - 1),
        "pause_5min_pct": 100 * (_at(pause, "2025-04-09 13:23")["ES"] / _at(pause, "2025-04-09 13:18")["ES"] - 1),
        "pause_11min_pct": 100 * (_at(pause, "2025-04-09 13:29")["ES"] / _at(pause, "2025-04-09 13:18")["ES"] - 1),
        "pause_atm_11": _at(pause, "2025-04-09 13:29")["atm"],
        "fall_share_gap": float(np.log(es["first_overnight"] / float(ann["ES"].iloc[-1])) / np.log(low / pre)),
        "fall_share_weekend": float(gaps.loc[gaps["from"].dt.strftime("%m-%d") == "04-04"].query("hours > 24")["es_bp"].iloc[0] / 1e4 / np.log(low / pre)),
        "gap_after_9apr": float(gaps.loc[gaps["from"].dt.strftime("%m-%d") == "04-09", "hours"].iloc[-1]),
        "pause_to_close_pct": 100 * (es_9 / es["pre_pause"] - 1),
        "spx_ret": {t.strftime("%d").lstrip("0"): 100 * v for t, v in spx.pct_change().dropna().items()},
        "low_10apr_vs_high_pct": 100 * (es["low_10apr"] / es["pause_high"] - 1),
        # volatility extremes
        "vix_max": vix.max(), "vix_max_time": vix.idxmax(), "own_max": st["mfiv"].max(), "own_max_time": st["mfiv"].idxmax(),
        "atm_max": st["atm"].max(), "atm_max_time": st["atm"].idxmax(),
        "vix_pre_max": float(vix[:"2025-04-02 16:15"].max()),
        "own_minus_vix_apr": sess[sess["expiry"] == "20250416"]["index_minus_vix"].median(),
        "own_minus_vix_may": sess[sess["expiry"] == "20250515"]["index_minus_vix"].median(),
        "vix_reversed": float((inst.loc["9 Apr 13:17", "VIX"] - close["VIX"].iloc[-2]) / (close["VIX"].iloc[-3] - close["VIX"].iloc[1])),
        "vix_end": float(vix.iloc[-1]), "es_end": float(st["ES"].iloc[-1]),
        "abs_skew_before": _abs_skew(inst, "9 Apr 13:17"), "abs_skew_after": _abs_skew(inst, "9 Apr 16:00"),
        "corr_own_vix_levels": may[["mfiv", "VIX"]].corr().iloc[0, 1],
        "atm_gap_2apr": 100 * (sess.loc["ETH 2025-04-02", "atm_open"] - sess.loc["RTH 2025-04-02", "atm_close"]),
        "china_before_bp": 1e4 * np.log(_at(night, "2025-04-04 07:20")["ES"] / _at(night, "2025-04-04 06:00")["ES"]),
        "china_after_bp": 1e4 * np.log(_at(night, "2025-04-04 07:51")["ES"] / _at(night, "2025-04-04 07:20")["ES"]),
        "china_atm_0600": _at(night, "2025-04-04 06:00")["atm"], "china_atm_0720": _at(night, "2025-04-04 07:20")["atm"],
        "china_skew_0600": _at(night, "2025-04-04 06:00")["skew_norm"], "china_skew_0720": _at(night, "2025-04-04 07:20")["skew_norm"],
        # event windows, ATM vol in points
        "ann_atm_before": _at(ann, "2025-04-02 16:06:59")["atm"], "ann_atm_end": ann["atm"].iloc[-1],
        "rum_atm_before": _at(rum, "2025-04-07 10:09")["atm"], "rum_atm_low": _between(rum["atm"], "2025-04-07 10:09", "2025-04-07 10:25").min(),
        "pause_atm_before": _at(pause, "2025-04-09 13:18")["atm"], "pause_atm_10": _at(pause, "2025-04-09 13:28")["atm"],
        "pause_spread_before": _between(pause["spread_vp"], "2025-04-09 13:05", "2025-04-09 13:17").median(),
        "pause_spread_peak": _between(pause["spread_vp"], "2025-04-09 13:18", "2025-04-09 13:24").median(),
        "pause_p5000_before": _at(pause, "2025-04-09 13:18")["p5000"],
        # truncation
        "tail_share_pre": float(apr.loc[:"2025-04-02 16:15", "tail_share"].median()),
        "tail_share_max": sess["tail_share"].max(), "put95_offgrid_may": float(may["put95"].isna().mean()),
        "z_lo_crash": inst.loc["7 Apr 03:05", "sabr_z_lo"], "mass_below_max": inst["mass_below"].max(),
        "mean_err_max": inst["mean_minus_F"].abs().max(), "below_vs_svi_max": (inst["mass_below"] - inst["svi_below_4600"]).abs().max(),
        "below_vs_digital_max": (inst["p_below_4625"] - inst["digital_4625"]).abs().max(),
        "cdf_gap_max": inst["max_cdf_gap_svi"].max(), "butterfly_mid_max": inst["butterfly_neg_mid"].max(),
        "butterfly_tradable_max": inst["butterfly_neg_tradable"].max(),
        # SABR
        "sabr_rmse_apr": apr["rmse_vp"].median(), "sabr_rmse_may": may["rmse_vp"].median(),
        "sabr_inside_pre": sab.loc["RTH 2025-04-02", "inside"], "sabr_inside_may": may["inside"].median(),
        "sabr_inside_calm_lo": sab["inside"].iloc[:6].min(), "sabr_inside_calm_hi": sab["inside"].iloc[:6].max(),
        "hagan_err_lo": inst["hagan_minus_mc_max_vp"].min(), "hagan_err_hi": inst["hagan_minus_mc_max_vp"].max(),
        "hagan_atm_err_hi": inst["hagan_minus_mc_atm_vp"].abs().max(), "nu2T_max": float((nu_t**2).max()),
        "nu_t_median": float(nu_t.median()), "hagan_min_density": inst["hagan_min_density"].min(),
        "settle_apr": 100 * (inst.loc["2 Apr 16:00", "other_settlement_ratio"] - 1),
        "settle_apr_end": 100 * (inst.loc["4 Apr 16:00", "other_settlement_ratio"] - 1),
        "settle_may": 100 * (inst.loc["9 Apr 16:00", "other_settlement_ratio"] - 1),
        # dynamics
        "ssr_min": rth_dyn["ssr"].min(), "ssr_max": rth_dyn["ssr"].max(), "ssr_median": rth_dyn["ssr"].median(),
        "corr_min": rth_dyn["corr_atm"].min(), "corr_max": rth_dyn["corr_atm"].max(), "corr_median": rth_dyn["corr_atm"].median(),
        "rho_median": rth_dyn["sabr_rho"].median(), "nu_median": rth_dyn["sabr_nu"].median(),
        "volvol_min": rth_dyn["volvol_atm"].min(), "volvol_max": rth_dyn["volvol_atm"].max(), "volvol_median": rth_dyn["volvol_atm"].median(),
        # events
        "n_events": len(ev), "n_gap": int((ev["coverage"] == "gap").sum()), "n_partial": int((ev["coverage"] == "partial").sum()),
        "n_full": int((ev["coverage"] == "full").sum()), "n_flag": int(ev["stamp_flag"].eq(True).sum()),
    }
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in out.items()}


# ------------------------------------------------------------------ rendering
def _num(x: float, d: int = 0, plus: bool = False) -> str:
    if x != x:
        return "--"
    s = f"{x:{'+' if plus else ''},.{d}f}"
    return "0" + s[2:] if s.startswith("-0") and float(s.replace(",", "")) == 0 else s


def environment(tex: bool) -> Environment:
    env = Environment(loader=FileSystemLoader(str(REPO_ROOT / "report")), undefined=StrictUndefined,
                      variable_start_string="<<", variable_end_string=">>", block_start_string="<%",
                      block_end_string="%>", comment_start_string="<#", comment_end_string="#>", keep_trailing_newline=True)

    def minus(s: str) -> str:
        return "\\ensuremath{-}" + s[1:] if tex and s.startswith("-") and s != "--" else s

    env.filters["n"] = lambda x, d=0: minus(_num(x, d))
    env.filters["s"] = lambda x, d=0: minus(_num(x, d, True))  # signed
    env.filters["p"] = lambda x, d=1: minus(_num(100 * x, d))  # fraction -> per cent, no sign
    env.filters["a"] = lambda x, d=1: _num(abs(x), d)
    env.filters["hm"] = lambda t: pd.Timestamp(t).strftime("%H:%M")
    env.filters["hms"] = lambda t: pd.Timestamp(t).strftime("%H:%M:%S")
    env.filters["day"] = lambda t: f"{pd.Timestamp(t).day} April"
    return env


def check_claims(tb: dict[str, pd.DataFrame], x: dict[str, object]) -> None:
    """Statements the templates make in words; if new data break one, stop instead of printing it."""
    lev, mr, mod = tb["leverage"], tb["mean_reversion"], tb["model_comparison"]
    claims = {
        "asymmetry interval of the own index includes zero": lev.loc["Own index, RTH", "gap_lo"] < 0 < lev.loc["Own index, RTH", "gap_hi"],
        "asymmetry intervals of ATM vol and VIX exclude zero": lev.loc[["ATM vol, RTH", "VIX, RTH"], "gap_hi"].max() < 0,
        "no unit root is rejected": mr["p_unit_root"].min() > 0.05,
        "the ES return helps in every session": mod.loc["Random walk + return, Gaussian", "sessions_better"]
        == mod.loc["Random walk + return, Gaussian", "sessions"],
        "skew per standard deviation fell after the pause": abs(x["abs_skew_after"]) < abs(x["abs_skew_before"]),
    }
    broken = [k for k, ok in claims.items() if not ok]
    if broken:
        raise ValueError("report text no longer matches the results: " + "; ".join(broken))


def render(tb: dict[str, pd.DataFrame], summary: dict[str, object], cfg: Config) -> None:
    """Fill the LaTeX and README templates; an unknown name is an error, not a blank."""
    check_claims(tb, summary)
    ctx = {name: df for name, df in tb.items()}
    ctx |= {"x": summary, "cfg": cfg, "inst": tb["instants"].to_dict("index"), "sess": tb["sessions"].to_dict("index"),
            "ex": tb["extremes"].to_dict("index"), "mr": tb["mean_reversion"].to_dict("index"),
            "lev": tb["leverage"].to_dict("index"), "mod": tb["model_comparison"].to_dict("index"),
            "dyn": tb["dynamics_by_session"].to_dict("index"), "sab": tb["sabr_by_session"].to_dict("index"),
            "beta": {f"{e}_{b}": r for (e, b), r in tb["sabr_beta_choice"].to_dict("index").items()},
            "roll": tb["expiry_roll"].to_dict("index"), "ev": {f"{r['time']:%d %H:%M}": r for r in tb["event_reactions"].to_dict("records")},
            "hedge": tb["hedging_pooled"]["value"].to_dict(), "clock": tb["vol_of_vol_clock"].to_dict("index"),
            "close": {f"{t.day}": r for t, r in tb["cash_closes"].to_dict("index").items()},
            "sig": {f"{a}_{int(b)}": r for (a, b), r in tb["sampling_frequency"].to_dict("index").items()}}
    (cfg.report_dir / "report.tex").write_text(environment(True).get_template("report.tex.j2").render(ctx))
    (REPO_ROOT / "README.md").write_text(environment(False).get_template("README.md.j2").render(ctx))
