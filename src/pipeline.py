"""
pipeline.py
-----------
Weekly pipeline:

  1. scrape Wikipedia polls (always fresh unless --offline) + archive
  2. Kalman/EM poll aggregator
  3. MRP baseline (poststratify the stored model; refit only with --refit-mrp)
  4. proportional-swing baseline
  5. Monte Carlo seat projections (both baselines)
  6. append this week to history/seat_history.json (tracked in git)
  7. write website artefacts, then validate them

Any failure raises and the process exits non-zero, so CI never publishes a
partial or stale bundle. (The previous version caught every exception,
logged a warning and published whatever was left.)

Run:  python -m src.pipeline [--offline] [--refit-mrp]
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
HISTORY_PATH = ROOT / "history" / "seat_history.json"


def iso_week(d: date) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def history_entry(proj: dict, state, as_of: date, backfilled: bool, model_version: str) -> dict:
    from src.aggregator import current_estimates
    nat = current_estimates(state)
    entry = {
        "week": iso_week(as_of),
        "as_of": as_of.isoformat(),
        "last_poll_date": state.last_poll_date,
        "n_polls": state.n_polls,
        "national": {p: v["mean"] for p, v in nat.items()},
        "backfilled": backfilled,
        "model_version": model_version,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    for model, sp in proj["seat_projections"].items():
        entry[model] = {p: v["mean"] for p, v in sp.items()}
        entry[f"{model}_ci"] = {p: [v["lo90"], v["hi90"]] for p, v in sp.items()}
    return entry


def load_history() -> list[dict]:
    if HISTORY_PATH.exists():
        return json.loads(HISTORY_PATH.read_text())
    return []


def save_history_entry(entry: dict) -> list[dict]:
    hist = {e["week"]: e for e in load_history()}
    hist[entry["week"]] = entry
    out = sorted(hist.values(), key=lambda e: e["week"])
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(out, indent=1))
    return out


def model_version() -> str:
    from src.mrp import load_model
    from src.swing_model import MODEL_VERSION as SWING_V
    return f"{load_model()['version']}+{SWING_V}"


def run(offline: bool = False, refit_mrp: bool = False, n_draws: int | None = None) -> dict:
    from src import mrp, swing_model
    from src.aggregator import aggregate
    from src.generate_outputs import generate, validate_outputs
    from src.scraper import scrape
    from src.seat_projector import N_DRAWS, project

    today = date.today()
    logger.info("Step 1: scrape polls")
    scrape(offline=offline)

    logger.info("Step 2: aggregate")
    state = aggregate(as_of=today)

    logger.info("Step 3: MRP baseline")
    if refit_mrp:
        mrp.fit()
    mrp_base = mrp.poststratify()

    logger.info("Step 4: swing baseline")
    swing_base = swing_model.baseline_shares()

    logger.info("Step 5: seat projections")
    proj = project({"mrp": mrp_base, "swing": swing_base}, state, n_draws=n_draws or N_DRAWS)

    logger.info("Step 6: history")
    history = save_history_entry(history_entry(proj, state, today, False, model_version()))

    logger.info("Step 7: outputs")
    payload = generate(state, proj, history, model_version())
    validate_outputs(payload, as_of=pd.Timestamp(today))
    logger.info("Pipeline complete: %d polls, last poll %s", state.n_polls, state.last_poll_date)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="UK polling model pipeline")
    ap.add_argument("--offline", action="store_true", help="use cached Wikipedia HTML")
    ap.add_argument("--refit-mrp", action="store_true", help="refit the MRP (~10 min)")
    ap.add_argument("--draws", type=int, default=None)
    a = ap.parse_args()
    run(offline=a.offline, refit_mrp=a.refit_mrp, n_draws=a.draws)
