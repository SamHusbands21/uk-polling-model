"""
swing_model.py
--------------
Benchmark seat model: proportional swing from the 2024 result.

Each seat's baseline is its actual 2024 vote share. seat_projector.py then
applies the same multinomial logit shift it applies to the MRP, which for a
baseline of 2024 shares is a proportional (ratio) swing with renormalisation.
SNP only exists in Scottish seats and Plaid only in Welsh ones, because their
2024 shares are zero elsewhere.

This replaces ml_model.py, an "XGBoost" model that never trained: its
2017/2019 training columns were empty, so it had silently been running
uniform national swing all along.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.mrp import VOTE_PARTIES

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_PATH = DATA_DIR / "results_2024.csv"
SWING_SHARES_PATH = DATA_DIR / "processed" / "swing_shares.parquet"

MODEL_VERSION = "swing-v1"


def baseline_shares(save: bool = True) -> pd.DataFrame:
    r = pd.read_csv(RESULTS_PATH)
    r = r[(r["region_label"] != "northern_ireland") & ~r["speaker_seat"]]
    out = r[["constituency_code", "constituency_name", "region_label"]].copy()
    for p in VOTE_PARTIES:
        out[p] = r[f"{p}_2024"].to_numpy()
    out["exp_votes"] = r["valid_votes_2024"].to_numpy(float)
    out = out.reset_index(drop=True)
    if save:
        SWING_SHARES_PATH.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(SWING_SHARES_PATH, index=False)
    return out
