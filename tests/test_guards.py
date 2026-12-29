"""Bugs that an earlier version of this test suite would have let through."""

import numpy as np
import pandas as pd
import pytest

from ldvol import black, data, dynamics, events, hedging, sabr, smile
from ldvol.config import Config
from ldvol.report import check_claims

K = np.arange(4600.0, 6601.0, 25.0)


def test_hagan_matches_sabr_simulation():
    """Independent of the formula: exact-in-spot Monte Carlo at a small nu^2 T."""
    k = np.array([4800.0, 5000.0, 5200.0])
    mc = sabr.mc_iv(5000.0, k, 0.1, 0.25, -0.6, 1.0, seed=3)
    np.testing.assert_allclose(sabr.hagan_iv(5000.0, k, 0.1, 0.25, 1.0, -0.6, 1.0), mc, atol=0.0015)


def test_calibration_ignores_a_quote_with_a_huge_spread():
    iv = sabr.hagan_iv(5200.0, K, 0.1, 0.3, 1.0, -0.6, 1.5)
    scale = np.full(len(K), 0.001)
    iv[15], scale[15] = iv[15] + 0.10, 10.0
    np.testing.assert_allclose(sabr.calibrate(5200.0, K, 0.1, iv, scale, 1.0), (0.3, -0.6, 1.5), rtol=0.01)


def test_overnight_vix_is_dropped_until_it_updates():
    idx = pd.to_datetime(["2025-04-01 20:16", "2025-04-02 03:14", "2025-04-02 03:15", "2025-04-02 09:00"])
    raw = pd.DataFrame({"SPX": 1.0, "ES_BID": 1.0, "ES_ASK": 1.0, "VIX": 20.0}, index=idx)
    assert data.clean_assets(raw, "ETH")["VIX"].isna().tolist() == [True, True, False, False]


def test_snapshots_without_two_sided_quotes_are_dropped():
    idx = pd.date_range("2025-04-02 09:59:58", periods=3, freq="60s")
    q = {s: np.full((3, 10), 5.0 + s.endswith("ask")) for s in data.SIDES}
    q["put_ask"][1] = np.nan
    s = data.Session("RTH", "2025-04-02", "20250416", pd.DataFrame({"ES": 1.0}, index=idx), np.arange(10.0), q)
    assert len(data.snapshot(s, "1min", 30, min_strikes=5).index) == 2


def test_hac_products_do_not_cross_sessions():
    rng = np.random.default_rng(0)
    X, y = np.ones((40, 1)), rng.standard_normal(40)
    g = np.repeat([0, 1], 20)
    swap = np.r_[np.arange(20, 40), np.arange(20)]  # the order of the sessions must not matter
    a, b = dynamics.ols_hac(y, X, g, 3)[1], dynamics.ols_hac(y[swap], X[swap], g[swap], 3)[1]
    np.testing.assert_allclose(a, b)
    assert not np.isclose(a[0], dynamics.ols_hac(y, X, np.zeros(40), 3)[1][0])


def test_event_change_sign_and_placebo_skips_own_window():
    idx = pd.date_range("2025-04-09 13:00", periods=121, freq="1min")
    t = pd.Timestamp("2025-04-09 13:30")
    df = pd.DataFrame({"logES": np.where(idx >= t, 1.0, 0.0), "session": "S"}, index=idx)
    ch = events.around(df, t, "S", 1, 5, ["logES"])
    assert ch["logES"] == 1.0
    assert events.placebo_rank(df, "S", 6, 0.5, t - pd.Timedelta("1min")) == 1.0  # other windows are all flat
    assert events.placebo_rank(df, "S", 6, 0.0, t - pd.Timedelta("1min")) == 0.0


def moving_smile(ratio: float, sessions: int = 3) -> tuple[pd.DataFrame, list[smile.Panel]]:
    """Linear smile whose ATM vol moves ``ratio`` * skew * return."""
    out, rng = [], np.random.default_rng(5)
    for s in range(sessions):
        idx = pd.date_range(f"2025-04-0{s + 1} 10:00", periods=60, freq="5min")
        F = 5400 * np.exp(np.cumsum(np.r_[0, rng.normal(0, 0.002, 59)]))
        slope, T = -1.0, np.full(60, 0.1)
        atm = 0.3 + ratio * slope * np.log(F / F[0])
        iv = atm[:, None] + slope * np.log(K / F[:, None])
        call, put = (black.price(F[:, None], K, T[:, None], iv, c) for c in (True, False))
        one = np.ones(60)
        out.append(smile.Panel(f"RTH {s}", "RTH", "x", idx, K, T, one, F, one, F, F, F, iv, iv * 0, put, call, put, put, iv * 0 + 0.5))
        out[-1].atm = atm
    return out


@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_hedging_recovers_the_stickiness_ratio(ratio):
    e = pd.concat([hedging.hedge_errors(p, p.atm, np.full(60, -1.0), 5) for p in moving_smile(ratio)])
    table, out = hedging.compare(e, 50, np.random.default_rng(0))
    assert table["c_other"].to_numpy() == pytest.approx(ratio - 1, abs=0.06)
    if ratio == 2.0:
        assert out["cut_past"] > 0.9
        assert np.isnan(table["cut_past"].iloc[0])  # the first session has no past


def test_report_stops_if_a_verbal_claim_fails():
    lev = pd.DataFrame({"gap_lo": -1.0, "gap_hi": [0.5, -0.1, 0.2]}, index=["Own index, RTH", "ATM vol, RTH", "VIX, RTH"])
    tb = {"leverage": lev, "mean_reversion": pd.DataFrame({"p_unit_root": [0.5]}),
          "model_comparison": pd.DataFrame({"sessions_better": 8, "sessions": 8}, index=["Random walk + return, Gaussian"])}
    with pytest.raises(ValueError, match="VIX exclude zero"):
        check_claims(tb, {"abs_skew_after": -8, "abs_skew_before": -11})


def test_incomplete_data_is_refused(tmp_path):
    from test_events_data import write_session

    from ldvol.pipeline import run

    write_session(tmp_path / "d", "RTH", "2025-04-03", "20250416", "2025-04-03 15:59:30")
    out = tmp_path / "o"
    cfg = Config(data_dir=tmp_path / "d", results_dir=out, figures_dir=out, report_figures=out)
    with pytest.raises(FileNotFoundError, match="ETH 2025-04-01"):
        run(cfg)


def test_past_only_fit_uses_nothing_from_the_session_it_scores_or_later():
    t = pd.Timestamp("2025-04-01")
    e = pd.DataFrame({"session": np.repeat(["a", "b", "c"], 4), "time": t, "x": np.tile([1.0, 2, 3, 4], 3), "half": 1.0})
    e["e"] = e["x"] * np.repeat([1.0, 5.0, 9.0], 4)
    table, _ = hedging.compare(e, 10, np.random.default_rng(0))
    assert table.loc["b", "c_past"] == pytest.approx(1.0)
    assert table.loc["c", "c_past"] == pytest.approx(3.0)
    assert table.loc["a", "c_other"] == pytest.approx(7.0)
