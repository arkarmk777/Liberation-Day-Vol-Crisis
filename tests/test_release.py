"""Cross-check report numbers using the public tables, without source quotes."""

import json
from pathlib import Path

import pandas as pd
import pytest

from ldvol.config import EXPECTED_SESSIONS
from ldvol import pipeline

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_session_counts_and_calendar():
    summary = json.loads((RESULTS / "summary.json").read_text())
    sessions = pd.read_csv(RESULTS / "sessions.csv", index_col=0)
    assert len(sessions) == summary["n_sessions"] == 15
    assert set(sessions.index) == set(EXPECTED_SESSIONS)
    assert sessions["n_minutes"].sum() == summary["n_minutes"] == 8607
    events = pd.read_csv(RESULTS / "event_reactions.csv", parse_dates=["time"])
    assert len(events) == 24 and events["time"].is_monotonic_increasing


def test_past_only_hedging_result():
    sessions = pd.read_csv(RESULTS / "hedging_by_session.csv", index_col=0)
    pooled = pd.read_csv(RESULTS / "hedging_pooled.csv", index_col=0)["value"]
    assert pd.isna(sessions.iloc[0]["mse_past"])
    scores = sessions.dropna(subset=["mse_past"])
    assert len(scores) == pooled["sessions_past"] == 7
    weights = scores["n_times"]
    reduction = 1 - weights.dot(scores["mse_past"]) / weights.dot(scores["mse_bs"])
    assert reduction == pytest.approx(pooled["cut_past"], abs=1e-5)
    assert round(100 * reduction) == 41
    assert pooled["cut_past_lo"] < reduction < pooled["cut_past_hi"]


def test_external_event_path(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(pipeline, "run", lambda cfg, compile_pdf: calls.append((cfg, compile_pdf)))
    path = tmp_path / "example.csv"
    pipeline.main(["--data-dir", str(tmp_path), "--events", str(path), "--no-pdf"])
    cfg, compile_pdf = calls[0]
    assert cfg.data_dir == tmp_path
    assert cfg.events_path == path
    assert not compile_pdf
