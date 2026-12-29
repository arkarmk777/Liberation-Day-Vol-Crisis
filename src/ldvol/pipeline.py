"""One command from raw files to report: ``python -m ldvol``."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

from . import analysis as an
from . import dynamics, figures, report, smile
from .config import EXPECTED_SESSIONS, Config
from .data import data_audit, load_all

# title -> (session, window start, window end, stamp in the event file)
EVENT_WINDOWS = {
    "2 Apr: tariffs announced": ("RTH 2025-04-02", "2025-04-02 15:58", "2025-04-02 16:15", "2025-04-02 16:07"),
    "7 Apr: false pause report": ("RTH 2025-04-07", "2025-04-07 09:32", "2025-04-07 10:45", "2025-04-07 09:35"),
    "9 Apr: 90-day pause": ("RTH 2025-04-09", "2025-04-09 13:05", "2025-04-09 13:45", "2025-04-09 13:18"),
}


def _write(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, float_format="%.6g", date_format="%Y-%m-%d %H:%M:%S")


def run(cfg: Config, compile_pdf: bool = True) -> dict[str, pd.DataFrame]:
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    if not (cfg.report_dir / "report.tex.j2").exists():
        raise FileNotFoundError("templates not found: run from a clone, installed with `pip install -e .`")
    for d in (cfg.results_dir, cfg.figures_dir, cfg.report_figures):
        d.mkdir(parents=True, exist_ok=True)

    sessions = load_all(cfg.data_dir, cfg.cash_close)
    missing = sorted(set(EXPECTED_SESSIONS) - {s.name for s in sessions})
    if missing:
        raise FileNotFoundError(f"missing or empty sessions under {cfg.data_dir}: {', '.join(missing)}")
    if not cfg.events_path.is_file():
        raise FileNotFoundError(f"Event calendar missing at {cfg.events_path}. Supply the local course CSV with --events.")
    log(f"loaded {len(sessions)} sessions")
    snaps = an.make_snapshots(sessions, cfg)
    rates = smile.implied_rates(snaps, cfg)
    pooled = smile.pooled_rates(rates)
    panels = [smile.build_panel(s, pooled[s.expiry], cfg) for s in snaps]
    st = pd.concat([an.panel_states(p, cfg) for p in panels])
    log(f"built {len(st)} one-minute smiles and SABR fits")

    slices = [an.fit_slice(label, when, panels, st, cfg) for label, when in an.INSTANTS]
    tables = {
        "data_audit": data_audit(cfg.data_dir),
        "torn_quotes": an.torn_share(sessions, cfg),
        "implied_rates": rates.groupby(["expiry", "session"])[["D", "rate"]].median(),
        "rate_sensitivity": an.rate_sensitivity(snaps, pooled, cfg),
        "sessions": an.session_table(sessions, st),
        "cash_closes": an.cash_closes(st),
        "extremes": an.extremes(sessions),
        "instants": an.slice_table(slices, cfg, an.swap_settlement(cfg)),
        "sabr_by_session": an.sabr_table(st),
        "sabr_beta_choice": an.beta_table(panels, st, cfg),
        "expiry_roll": an.roll_table(st),
    }
    log("densities, SABR diagnostics and sensitivities done")
    tables |= an.dynamics_tables(st, cfg)
    tables |= an.hedging_tables(panels, st, cfg)
    log("dynamics and hedging errors done")
    tables |= an.event_tables(sessions, st, cfg)

    by_name = {s.name: s for s in sessions}
    fine = {title: (an.fine_window(by_name[n], a, b, pooled[by_name[n].expiry], cfg), stamp)
            for title, (n, a, b, stamp) in EVENT_WINDOWS.items()}
    for (d, _), tag in zip(fine.values(), ("announcement", "false_report", "pause")):
        tables[f"window_{tag}"] = d
    for name, df in tables.items():
        _write(df, cfg.results_dir / f"{name}.csv")
    _write(st.drop(columns=["logES", "kind"]), cfg.results_dir / "minute_state.csv")
    summary = report.summarise(tables, st, pooled, cfg)
    (cfg.results_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    log("tables written")

    rth = [n for n in by_name if n.startswith("RTH")]
    figs = {
        "fig1_overview": figures.overview(st),
        "fig2_surface": figures.surface(panels, st),
        "fig3_smiles": figures.smiles(slices, cfg),
        "fig4_tracked": figures.tracked(st),
        "fig5_sabr": figures.sabr_parameters(st),
        "fig6_densities": figures.densities(slices, st),
        "fig7_events": figures.event_windows(fine),
        "fig8_dynamics": figures.dynamics(dynamics.increments(st, cfg.dyn_minutes, rth), tables["unit_root_null"],
                                          tables["mean_reversion"], tables["leverage"]),
    }
    for name, fig in figs.items():
        fig.savefig(cfg.report_figures / f"{name}.pdf", dpi=250, metadata={"CreationDate": None})
        fig.savefig(cfg.figures_dir / f"{name}.png", dpi=170)
    log("figures written")

    if cfg.settlement != "am":
        log(f"tables and figures are in {cfg.results_dir}; the report's text assumes AM settlement and was left alone")
        return tables
    report.render(tables, summary, cfg)
    if compile_pdf:
        engine = shutil.which("pdflatex")
        if engine is None:
            log("pdflatex not found: report.tex is new but report.pdf is now out of date")
        else:
            env = os.environ | {"SOURCE_DATE_EPOCH": "1744329600", "FORCE_SOURCE_DATE": "1"}  # same PDF every time
            for _ in range(2):
                out = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                                     cwd=cfg.report_dir, env=env, capture_output=True, text=True, check=False)
                if out.returncode:
                    raise RuntimeError(out.stdout[-2500:])
            log("report compiled")
    return tables


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ldvol", description=__doc__)
    ap.add_argument("--data-dir", type=Path, help="folder holding RTH/ and ETH/ (default: $LDVOL_DATA_DIR or ./data)")
    ap.add_argument("--events", type=Path, help="local event calendar CSV (default: data/events/ under the repository root)")
    ap.add_argument("--settlement", choices=("am", "pm"), default="am", help="reading of the expiry label")
    ap.add_argument("--no-pdf", action="store_true", help="skip LaTeX")
    args = ap.parse_args(argv)
    kw = {"settlement": args.settlement}
    if args.settlement != "am":  # a sensitivity run must not overwrite the main results
        out = Config().results_dir / args.settlement
        kw |= {"results_dir": out, "figures_dir": out / "figures", "report_figures": out / "figures"}
    kw |= ({"data_dir": args.data_dir} if args.data_dir else {})
    if args.events is not None:
        kw["events_path"] = args.events
    run(Config(**kw), compile_pdf=not args.no_pdf)


if __name__ == "__main__":
    main()
