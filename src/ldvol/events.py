"""Event file parsing, coverage classification and reactions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_events(path: Path) -> pd.DataFrame:
    """Dates are DD/MM/YYYY and times are US Eastern."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df["time"] = pd.to_datetime(df["Date_ET"] + " " + df["Time_ET"], format="%d/%m/%Y %H:%M")
    df = df.rename(columns={"Country_or_Actor": "actor", "Event_Type": "type", "Event_Description": "description"})
    return df[["time", "actor", "type", "description"]].sort_values("time", kind="stable").reset_index(drop=True)


def classify(time: pd.Timestamp, spans: pd.DataFrame, horizon_min: int) -> str:
    """'full', 'partial' (data end inside the horizon) or 'gap'; spans has start and end columns."""
    hit = spans[(spans["start"] <= time) & (time <= spans["end"])]
    if hit.empty:
        return "gap"
    return "full" if time + pd.Timedelta(minutes=horizon_min) <= hit["end"].iloc[0] else "partial"


def around(df: pd.DataFrame, time: pd.Timestamp, session: str, pre_min: int, horizon_min: int,
           cols: list[str], tolerance: str = "2min") -> pd.Series:
    """Change in ``cols`` from ``pre_min`` before to ``horizon_min`` after; NaN if either end is missing."""
    s = df.loc[df["session"] == session, cols]
    want = pd.DatetimeIndex([time - pd.Timedelta(minutes=pre_min), time + pd.Timedelta(minutes=horizon_min)])
    got = s.reindex(want, method="nearest", tolerance=pd.Timedelta(tolerance))
    return got.iloc[1] - got.iloc[0]


def placebo_rank(df: pd.DataFrame, session: str, window_min: int, move: float, start: pd.Timestamp,
                 col: str = "logES") -> float:
    """Share of same-length windows with a smaller absolute move, skipping those that overlap the event's own."""
    s = df.loc[df["session"] == session, col].asfreq("1min")
    moves = (s.shift(-window_min) - s).abs().dropna()
    moves = moves[np.abs(moves.index - start) >= pd.Timedelta(minutes=window_min)]
    return float((moves < abs(move)).mean()) if len(moves) and np.isfinite(move) else np.nan


def forward_moves(es: pd.Series, minutes: float) -> pd.Series:
    """Log move from each time stamp to the last price within the next ``minutes``."""
    x = np.log(es.to_numpy())
    ends = es.index.searchsorted(es.index + pd.Timedelta(minutes=minutes), side="right") - 1
    return pd.Series(x[ends] - x, index=es.index)


def audit_stamp(es_by_session: dict[str, pd.Series], all_events: pd.Series, time: pd.Timestamp,
                search_min: int, move_min: int) -> dict[str, object]:
    """Compare the move that starts at an event's stamp with the largest move nearby.

    The search may enter a neighbouring session but moves never span a data gap.
    ``near_rank`` is the share of same-length windows in that session that are smaller,
    ``near_other_event`` says whether another listed event sits within ``move_min`` of the move.
    """
    lo, hi = (time + pd.Timedelta(minutes=s * search_min) for s in (-1, 1))
    best = {"near_start": pd.NaT, "near_bp": 0.0, "stamp_bp": 0.0, "lag_min": np.nan, "near_rank": np.nan,
            "stamp_rank": np.nan, "near_other_event": False}
    for es in es_by_session.values():
        if es.index[-1] < lo or es.index[0] > hi:
            continue
        moves = 1e4 * forward_moves(es, move_min)
        near = moves[lo:hi]
        at = moves[time - pd.Timedelta("90s"): time + pd.Timedelta("90s")]
        if len(at):
            best["stamp_bp"] = float(at.loc[at.abs().idxmax()])
            best["stamp_rank"] = float((moves.abs() < at.abs().max()).mean())
        if len(near) and near.abs().max() > abs(best["near_bp"]):
            t = near.abs().idxmax()
            best |= {"near_start": t, "near_bp": float(near[t]), "lag_min": (t - time).total_seconds() / 60,
                     "near_rank": float((moves.abs() < abs(near[t])).mean())}
    if pd.notna(best["near_start"]):
        others = all_events[all_events != time]
        d = (others - best["near_start"]).abs().min()
        best["near_other_event"] = bool(d <= pd.Timedelta(minutes=move_min))
    return best


def largest_moves(es_by_session: dict[str, pd.Series], events: pd.DataFrame, n: int, spacing_min: int = 30) -> pd.DataFrame:
    """Largest one-minute ES moves, chosen without looking at the event list, then matched to it."""
    cand = []
    for name, es in es_by_session.items():
        r = np.log(es.resample("1min").last()).diff().dropna()
        cand.append(pd.DataFrame({"session": name, "move": r}))
    pool = pd.concat(cand).sort_values("move", key=np.abs, ascending=False)
    picked: list[pd.Timestamp] = []
    rows = []
    for t, row in pool.iterrows():
        if any(abs(t - p) < pd.Timedelta(minutes=spacing_min) for p in picked):
            continue
        picked.append(t)
        lag = (t - events["time"]).dt.total_seconds() / 60
        j = lag.abs().idxmin()
        rows.append({"time": t, "session": row["session"], "move_bp": 1e4 * row["move"],
                     "nearest_event": events.loc[j, "time"], "event_type": events.loc[j, "type"],
                     "lag_min": lag[j]})
        if len(rows) == n:
            break
    return pd.DataFrame(rows)
