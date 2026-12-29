"""Loading, session bookkeeping and snapshot sampling.

Expected layout: ``<data_dir>/{RTH,ETH}/<date>_assets.csv`` and
``<date>_{call,put}_{bid,ask}_<expiry>.csv``; ``-`` marks a missing value and a price of -1 means "no quote on this side".
An ETH file dated D starts at 20:15 on D and ends at 09:15 on the next day.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SIDES = ("call_bid", "call_ask", "put_bid", "put_ask")


@dataclass
class Session:
    """One contiguous trading session of synchronous asset and option quotes."""

    kind: str  # "RTH" or "ETH"
    date: str  # date in the file name
    expiry: str
    assets: pd.DataFrame  # index: ET timestamps; ES, SPX, VIX
    strikes: np.ndarray
    quotes: dict[str, np.ndarray]  # each (n_time, n_strike)

    @property
    def name(self) -> str:
        return f"{self.kind} {self.date}"

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.assets.index

    def take(self, rows: np.ndarray, index: pd.DatetimeIndex | None = None) -> "Session":
        assets = self.assets.iloc[rows]
        if index is not None:
            assets = assets.set_axis(index)
        quotes = {k: v[rows] for k, v in self.quotes.items()}
        return Session(self.kind, self.date, self.expiry, assets, self.strikes, quotes)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, na_values="-")
    df.index = pd.to_datetime(df.index)
    return df


def clean_assets(raw: pd.DataFrame, kind: str, cash_close: str = "16:00", vix_start: str = "03:15") -> pd.DataFrame:
    """ES mid, usable SPX and VIX.

    The overnight SPX column is a constant shift of ES, not an index, so it is
    dropped; in RTH the frozen prints after the cash close are dropped too.
    Overnight VIX values before ``vix_start`` only repeat the previous close.
    """
    out = pd.DataFrame(index=raw.index)
    out["ES"] = (raw["ES_BID"] + raw["ES_ASK"]) / 2
    out["SPX"] = raw["SPX"].astype(float)
    if kind == "ETH":
        out["SPX"] = np.nan
    else:
        after = raw.index > raw.index.normalize() + pd.Timedelta(f"{cash_close}:59")
        out.loc[after, "SPX"] = np.nan
    out["VIX"] = raw["VIX"].astype(float)
    if kind == "ETH":
        t = raw.index - raw.index.normalize()
        out.loc[(t < pd.Timedelta(f"{vix_start}:00")) | (t > pd.Timedelta("12:00:00")), "VIX"] = np.nan
    return out


def clean_quotes(x: np.ndarray, is_bid: bool) -> np.ndarray:
    """Negative placeholders: no bid is a zero bid, no ask is missing."""
    return np.where(x < 0, 0.0 if is_bid else np.nan, x)


def load_session(assets_path: Path, cash_close: str = "16:00") -> Session | None:
    """Load one session; returns None for a header-only file."""
    kind, date = assets_path.parent.name, assets_path.name[:10]
    raw = _read(assets_path)
    if raw.empty:
        return None
    quotes: dict[str, np.ndarray] = {}
    expiry, strikes = "", np.array([])
    for side in SIDES:
        matches = sorted(assets_path.parent.glob(f"{date}_{side}_*.csv"))
        if len(matches) != 1:
            raise ValueError(f"{kind} {date}: expected one {side} file, found {len(matches)}")
        df = _read(matches[0])
        if not df.index.equals(raw.index):
            raise ValueError(f"{matches[0].name}: timestamps differ from the assets file")
        expiry = matches[0].stem.split("_")[-1]
        strikes = df.columns.to_numpy(dtype=float)
        quotes[side] = clean_quotes(df.to_numpy(dtype=float), is_bid=side.endswith("bid"))
    return Session(kind, date, expiry, clean_assets(raw, kind, cash_close), strikes, quotes)


def load_all(data_dir: Path, cash_close: str = "16:00") -> list[Session]:
    paths = [p for k in ("RTH", "ETH") for p in (data_dir / k).glob("*_assets.csv")]
    if not paths:
        raise FileNotFoundError(f"no *_assets.csv under {data_dir}/RTH or {data_dir}/ETH")
    sessions = [s for p in paths if (s := load_session(p, cash_close)) is not None]
    return sorted(sessions, key=lambda s: s.index[0])


def snapshot_rows(
    index: pd.DatetimeIndex, freq: str, max_staleness_s: float
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Last observation at or before each grid time, dropping stale ones."""
    grid = pd.date_range(index[0].ceil(freq), index[-1].ceil(freq), freq=freq)
    rows = index.searchsorted(grid, side="right") - 1
    age = (grid - index[rows]).total_seconds().to_numpy()
    ok = (rows >= 0) & (age <= max_staleness_s)
    return rows[ok], grid[ok]


def ladder_breaks(session: Session) -> np.ndarray:
    """Per row, the number of adjacent OTM strikes whose bid and ask are both out of order.

    A torn read (strikes refreshed at different instants in a fast market) shows
    up this way.  Requiring both sides ignores harmless one-tick noise in the wings.
    """
    q = session.quotes
    with np.errstate(invalid="ignore"):
        parity = np.abs(np.nan_to_num(q["call_bid"] + q["call_ask"] - q["put_bid"] - q["put_ask"], nan=np.inf))
        left = np.arange(parity.shape[1] - 1)[None, :] < parity.argmin(1)[:, None]
        put = (np.diff(q["put_bid"], axis=1) < -1e-9) & (np.diff(q["put_ask"], axis=1) < -1e-9)
        call = (np.diff(q["call_bid"], axis=1) > 1e-9) & (np.diff(q["call_ask"], axis=1) > 1e-9)
    return (put & left).sum(1) + (call & ~left).sum(1)


def cleanest_rows(index: pd.DatetimeIndex, rows: np.ndarray, breaks: np.ndarray, lookback_s: float) -> np.ndarray:
    """For each chosen row, the least torn row of the preceding ``lookback_s`` seconds (latest wins ties)."""
    first = index.searchsorted(index[rows] - pd.Timedelta(seconds=lookback_s))
    out = rows.copy()
    for j, (a, b) in enumerate(zip(first, rows)):
        if breaks[b] > 0:
            window = breaks[a: b + 1]
            out[j] = b - int(np.argmin(window[::-1]))
    return out


def snapshot(session: Session, freq: str, max_staleness_s: float, lookback_s: float = 0.0,
             min_strikes: int = 0) -> Session:
    """Past-only snapshots on a regular grid."""
    rows, grid = snapshot_rows(session.index, freq, max_staleness_s)
    if lookback_s > 0:
        rows = cleanest_rows(session.index, rows, ladder_breaks(session), lookback_s)
    two_sided = np.all([session.quotes[k][rows] > 0 for k in SIDES], axis=0).sum(1)
    ok = two_sided >= min_strikes  # parity needs a few strikes quoted on all four sides
    return session.take(rows[ok], grid[ok])


def data_audit(data_dir: Path) -> pd.DataFrame:
    """Per-file facts used in the data section, including the synthetic overnight SPX."""
    out = []
    for path in sorted((p for k in ("RTH", "ETH") for p in (data_dir / k).glob("*_assets.csv")),
                       key=lambda p: (p.name, p.parent.name == "ETH")):
        raw = _read(path)
        row: dict[str, object] = {"session": f"{path.parent.name} {path.name[:10]}", "rows": len(raw)}
        if len(raw):
            basis = (raw["ES_BID"] + raw["ES_ASK"]) / 2 - raw["SPX"]
            gaps = raw.index.to_series().diff().dt.total_seconds()
            row |= {"start": raw.index[0], "end": raw.index[-1], "max_gap_s": gaps.max(),
                    "basis_min": basis.min(), "basis_median": basis.median(),
                    "basis_max": basis.max(), "basis_std": basis.std(),
                    "vix_missing": raw["VIX"].isna().mean()}
        out.append(row)
    return pd.DataFrame(out).set_index("session")
