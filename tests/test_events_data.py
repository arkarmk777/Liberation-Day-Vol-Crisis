import numpy as np
import pandas as pd
import pytest

from ldvol import data, events
from ldvol.config import Config


def write_session(root, kind, date, expiry, start, n=40, empty=False):
    folder = root / kind
    folder.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range(start, periods=0 if empty else n, freq="3s")
    spx = 5000 + np.arange(len(idx)) * 0.5
    assets = pd.DataFrame({"SPX": spx, "ES_BID": spx + 40, "ES_ASK": spx + 40.5, "VIX": "-"}, index=idx)
    assets.to_csv(folder / f"{date}_assets.csv")
    for side in data.SIDES:
        val = 10.0 if side.endswith("bid") else 11.0
        pd.DataFrame(val, index=idx, columns=[4600.0, 4625.0]).to_csv(folder / f"{date}_{side}_{expiry}.csv")


def test_load_orders_sessions_and_drops_empty(tmp_path):
    write_session(tmp_path, "RTH", "2025-04-03", "20250416", "2025-04-03 15:59:30")
    write_session(tmp_path, "ETH", "2025-04-02", "20250416", "2025-04-02 23:59:00")
    write_session(tmp_path, "ETH", "2025-04-09", "20250515", "2025-04-09 20:15", empty=True)
    s = data.load_all(tmp_path)
    assert [x.name for x in s] == ["ETH 2025-04-02", "RTH 2025-04-03"]
    assert s[0].assets["SPX"].isna().all()  # overnight SPX is synthetic
    assert s[0].index[-1].day == 3  # crosses midnight
    assert s[0].assets["VIX"].isna().all()  # '-' parsed as missing
    assert s[1].assets["ES"].iloc[0] == pytest.approx(5040.25)


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_all(tmp_path)


def test_cash_index_dropped_after_close():
    idx = pd.to_datetime(["2025-04-02 15:59:58", "2025-04-02 16:00:30", "2025-04-02 16:05:00"])
    raw = pd.DataFrame({"SPX": 1.0, "ES_BID": 1.0, "ES_ASK": 1.0, "VIX": 1.0}, index=idx)
    assert data.clean_assets(raw, "RTH")["SPX"].isna().tolist() == [False, False, True]


def test_snapshots_never_look_ahead_and_drop_stale():
    idx = pd.to_datetime(["2025-04-02 10:00:50", "2025-04-02 10:01:02", "2025-04-02 10:05:01"])
    rows, grid = data.snapshot_rows(idx, "1min", 30)
    assert (idx[rows] <= grid).all()
    assert grid[0] == pd.Timestamp("2025-04-02 10:01")
    assert rows[0] == 0
    assert pd.Timestamp("2025-04-02 10:04") not in grid


def test_settlement_conventions():
    am, pm = Config(settlement="am"), Config(settlement="pm")
    assert am.settlement_time("20250416") == pd.Timestamp("2025-04-17 09:30")
    assert pm.settlement_time("20250416") == pd.Timestamp("2025-04-16 16:00")


def test_event_file_is_day_first(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text(
        "Date_ET,Time_ET,Country_or_Actor,Event_Type,Event_Description\n"
        "10/04/2025,06:44,Example,Update,Later\n"
        "02/04/2025,16:07,Example,Notice,Earlier\n",
        encoding="utf-8-sig",
    )
    ev = events.load_events(path)
    assert ev["time"].tolist() == [pd.Timestamp("2025-04-02 16:07"), pd.Timestamp("2025-04-10 06:44")]
    assert ev["description"].tolist() == ["Earlier", "Later"]


def test_event_coverage():
    spans = pd.DataFrame({"start": [pd.Timestamp("2025-04-02 09:31")], "end": [pd.Timestamp("2025-04-02 16:15")]})

    def at(t):
        return events.classify(pd.Timestamp(f"2025-04-02 {t}"), spans, 30)

    assert (at("12:00"), at("16:07"), at("18:00")) == ("full", "partial", "gap")


def test_stamp_audit_finds_a_misplaced_jump():
    idx = pd.date_range("2025-04-07 09:00", periods=2400, freq="3s")
    px = pd.Series(np.where(idx >= "2025-04-07 10:10", 5100.0, 5000.0), index=idx)
    stamps = pd.Series(pd.to_datetime(["2025-04-07 09:40", "2025-04-07 10:10"]))
    out = events.audit_stamp({"S": px}, stamps[:1], stamps[0], 60, 5)
    assert 24 <= out["lag_min"] <= 30
    assert out["near_bp"] == pytest.approx(1e4 * np.log(5100 / 5000))
    assert out["stamp_bp"] == 0
    assert not out["near_other_event"]


def test_placeholders_are_not_prices():
    x = np.array([[-1.0, 0.0, 2.5]])
    np.testing.assert_array_equal(data.clean_quotes(x, True), [[0.0, 0.0, 2.5]])
    np.testing.assert_array_equal(data.clean_quotes(x, False), [[np.nan, 0.0, 2.5]])


def test_torn_cross_section_is_replaced_by_the_latest_clean_one():
    idx = pd.date_range("2025-04-09 15:59:51", periods=4, freq="3s")
    breaks = np.array([0, 0, 3, 2])
    rows = np.array([3])
    assert data.cleanest_rows(idx, rows, breaks, 15)[0] == 1
    assert data.cleanest_rows(idx, rows, breaks, 3)[0] == 3  # nothing clean that recently


def test_ladder_breaks_need_both_sides_out_of_order():
    K = np.arange(4900.0, 5101.0, 25.0)
    put, call = 20 + (K - 4900) / 5, 60 - (K - 4900) / 5
    q = {"call_bid": call - 1, "call_ask": call + 1, "put_bid": put - 1, "put_ask": put + 1}
    q = {k: np.vstack([v, v, v]) for k, v in q.items()}
    q["put_bid"][1, 1] -= 10  # one side only: a wide quote, not a torn one
    q["put_bid"][2, 1] -= 10
    q["put_ask"][2, 1] -= 10
    idx = pd.date_range("2025-04-09 10:00", periods=3, freq="3s")
    s = data.Session("RTH", "2025-04-09", "20250515", pd.DataFrame(index=idx), K, q)
    assert data.ladder_breaks(s).tolist() == [0, 0, 1]
