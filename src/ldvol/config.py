"""Paths, conventions and the main tunable numbers. Purely numerical settings sit beside their function."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EVENTS_FILE = "2025_Liberation_Day_Tariff_Main_Events.csv"

# Final fixing time under each reading of the expiry label.  The files are named
# after the *last trading day*.  "am": AM-settled monthly, fixed at the next
# trading morning's open (18 Apr 2025 was Good Friday, so the April monthly
# stopped trading on Wed 16 Apr and fixed on Thu 17 Apr).  "pm": SPXW, 16:00.
# The study needs every one of these; a missing file would otherwise shift the results silently.
EXPECTED_SESSIONS: tuple[str, ...] = (
    *(f"RTH 2025-04-{d:02d}" for d in (1, 2, 3, 4, 7, 8, 9, 10)),
    *(f"ETH 2025-04-{d:02d}" for d in (1, 2, 3, 6, 7, 8, 10)),
)

SETTLEMENT_TIMES: dict[str, dict[str, str]] = {
    "am": {"20250416": "2025-04-17 09:30", "20250515": "2025-05-16 09:30"},
    "pm": {"20250416": "2025-04-16 16:00", "20250515": "2025-05-15 16:00"},
}


def _default_data_dir() -> Path:
    return Path(os.environ.get("LDVOL_DATA_DIR", REPO_ROOT / "data"))


@dataclass(frozen=True)
class Config:
    # --- paths
    data_dir: Path = field(default_factory=_default_data_dir)
    events_path: Path = REPO_ROOT / "data" / "events" / EVENTS_FILE
    results_dir: Path = REPO_ROOT / "results"
    figures_dir: Path = REPO_ROOT / "figures"
    report_dir: Path = REPO_ROOT / "report"
    report_figures: Path = REPO_ROOT / "report" / "figures"

    # --- time
    settlement: str = "am"
    year_seconds: float = 365.0 * 86400.0
    snapshot: str = "1min"
    max_staleness_s: float = 30.0  # a snapshot older than this is missing
    snapshot_lookback_s: float = 15.0  # prefer an untorn cross-section this recent
    cash_close: str = "16:00"  # SPX cash index stops updating

    # --- quote filters
    max_rel_spread: float = 0.75  # (ask-bid)/mid
    min_bid: float = 0.05
    parity_window: float = 100.0  # index points either side of the parity strike
    parity_reg_window: float = 250.0

    # --- SABR
    sabr_beta: float = 1.0
    sabr_beta_alternatives: tuple[float, ...] = (0.0, 0.5, 1.0)
    iv_halfspread_floor: float = 0.0010  # 0.1 vol point; caps the weight of tight quotes
    sabr_max_std: float = 2.5  # calibrate on |ln(K/F)| <= this * atm * sqrt(T)

    # --- SVI / density
    svi_k_range: tuple[float, float] = (-0.60, 0.35)  # butterfly condition enforced here
    svi_penalty: float = 200.0

    # --- dynamics
    dyn_minutes: int = 5
    level_shift: str = "2025-04-09 13:18"  # known only with hindsight; used in one sensitivity
    signature_minutes: tuple[int, ...] = (1, 5, 15, 30)
    n_boot: int = 2000
    block_len: int = 6  # observations; 30 minutes at 5-minute sampling
    seed: int = 20250402

    # --- event study
    event_pre_min: int = 1
    event_horizons_min: tuple[int, ...] = (5, 30)
    event_search_min: int = 75
    event_move_min: int = 5  # length of the move used to audit time stamps
    timestamp_flag_min: int = 15  # flag if the big move is at least this far from the stamp,
    timestamp_flag_ratio: float = 2.0  # this many times the move at the stamp,
    timestamp_flag_rank: float = 0.99  # and this extreme within its own session,
    timestamp_ok_rank: float = 0.95  # unless the move at the stamp is itself this extreme

    def settlement_time(self, expiry: str) -> pd.Timestamp:
        return pd.Timestamp(SETTLEMENT_TIMES[self.settlement][expiry])
