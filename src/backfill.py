"""
backfill.py
-----------
Rebuild the weekly seat-projection history with the current model.

For each ISO week from --start to --end, as_of = that week's Sunday:
  * polls = only those public by as_of (archive first_seen where known,
    otherwise fieldwork_end <= as_of - 2 days)
  * aggregator fitted on those polls only, propagated to as_of
  * MRP and swing baselines calibrated to that week's national draws
  * entry written to history/seat_history.json with backfilled=true

Weeks with fewer than MIN_POLLS polls are skipped. Re-running overwrites
the same weeks (idempotent).

Run:  python -m src.backfill [--start 2024-W30] [--end 2026-W48] [--draws 2000]
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

import pandas as pd

from src import mrp, swing_model
from src.aggregator import aggregate
from src.pipeline import history_entry, iso_week, model_version, save_history_entry
from src.scraper import load as load_polls
from src.seat_projector import project

logger = logging.getLogger(__name__)

MIN_POLLS = 25


def week_sunday(week: str) -> date:
    y, w = week.split("-W")
    return date.fromisocalendar(int(y), int(w), 7)


def run(start: str, end: str, n_draws: int = 2000) -> None:
    mrp_base = mrp.poststratify(save=False)
    swing_base = swing_model.baseline_shares(save=False)
    version = model_version()
    d, last = week_sunday(start), week_sunday(end)
    done = 0
    while d <= last:
        polls = load_polls(as_of=pd.Timestamp(d))
        if len(polls) < MIN_POLLS:
            logger.info("%s: only %d polls — skipped", iso_week(d), len(polls))
            d += timedelta(days=7)
            continue
        state = aggregate(polls=polls, as_of=d, persist=False)
        proj = project({"mrp": mrp_base, "swing": swing_base}, state, n_draws=n_draws,
                       per_seat=False)
        save_history_entry(history_entry(proj, state, d, True, version))
        sp = proj["seat_projections"]
        logger.info("%s (%d polls): MRP Lab %.0f Con %.0f Ref %.0f LD %.0f | swing Lab %.0f Con %.0f Ref %.0f",
                    iso_week(d), len(polls), sp["mrp"]["lab"]["mean"], sp["mrp"]["con"]["mean"],
                    sp["mrp"]["reform"]["mean"], sp["mrp"]["ld"]["mean"], sp["swing"]["lab"]["mean"],
                    sp["swing"]["con"]["mean"], sp["swing"]["reform"]["mean"])
        done += 1
        d += timedelta(days=7)
    logger.info("Backfilled %d weeks", done)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-W30")
    ap.add_argument("--end", default=iso_week(date.today() - timedelta(days=7)))
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    run(a.start, a.end, a.draws)
