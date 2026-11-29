"""
generate_outputs.py
-------------------
Writes the website bundle to output/ and validates it:

  polling_predictions.json   national shares, seat projections, history,
                             house effects, pollster tiers, methodology block
  seat_probabilities.json    per-seat win probabilities (map)
  seat_shares.json           per-seat share means + 90% intervals (map)
  constituency_meta.json     2024 baseline per seat (map side panel)
  vote_share_trend.png, seat_distribution.png, model_comparison.png

Seat history comes from history/seat_history.json (tracked in git), so it
accumulates across CI runs. (Previously it was read back from the gitignored
output/ folder, so on CI it never held more than the current week.)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.aggregator import PARTIES, TUNING_NOTES, AggregatorState, current_estimates  # noqa: E402
from src.pollster_reputation import TIER_WEIGHTS, reputation_tier, reputation_weight  # noqa: E402
from src.scraper import load as load_polls  # noqa: E402

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / "output"
DATA_DIR = ROOT / "data"
JSON_OUT = OUTPUT_DIR / "polling_predictions.json"

PARTY_CONFIG: dict[str, dict] = {
    "lab":     {"label": "Labour",       "color": "#E4003B"},
    "con":     {"label": "Conservative", "color": "#0087DC"},
    "reform":  {"label": "Reform UK",    "color": "#12B6CF"},
    "ld":      {"label": "Lib Dems",     "color": "#FAA61A"},
    "green":   {"label": "Greens",       "color": "#02A95B"},
    "snp":     {"label": "SNP",          "color": "#FDF38E"},
    "pc":      {"label": "Plaid Cymru",  "color": "#3F8428"},
    "rb":      {"label": "Restore Britain", "color": "#1E3A8A"},
    "others":  {"label": "Others",       "color": "#9CA3AF"},
    "speaker": {"label": "Speaker",      "color": "#4B5563"},
    "ni":      {"label": "NI parties",   "color": "#6B7280"},
}
MODEL_LABELS = {"mrp": "MRP", "swing": "Proportional swing"}
TREND_PARTIES = ["lab", "con", "reform", "ld", "green", "snp"]

REGION_TO_COUNTRY = {"scotland": "Scotland", "wales": "Wales",
                     "northern_ireland": "Northern Ireland"}


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------

def _constituency_meta() -> dict[str, dict]:
    df = pd.read_csv(DATA_DIR / "results_2024.csv")
    parties = ["lab", "con", "ld", "reform", "green", "snp", "pc", "others"]
    meta = {}
    for _, row in df.iterrows():
        shares = {p: round(float(row[f"{p}_2024"]), 4) for p in parties if row[f"{p}_2024"] > 0.001}
        if row["region_label"] == "northern_ireland":
            inc = "ni"
        elif row["speaker_seat"]:
            inc = "speaker"
        else:
            inc = max(parties, key=lambda p: row[f"{p}_2024"])
        meta[row["constituency_code"]] = {
            "name": row["constituency_name"],
            "region": row["region_label"],
            "country": REGION_TO_COUNTRY.get(row["region_label"], "England"),
            "electorate_2024": int(row["electorate_2024"]),
            "incumbent_2024": inc,
            "shares_2024": shares,
        }
    return meta


def _methodology(model_version: str, n_draws: int) -> dict:
    from src.mrp import load_model
    from src.seat_projector import SIGMA_REGION, SIGMA_SEAT, SYS_ERR_PP
    m = load_model()
    return {
        "model_version": model_version,
        "type": "nowcast (if an election were held today)",
        "mrp": {
            "survey": f"British Election Study Internet Panel {m['bes_wave']}",
            "random_effects": ["region", "constituency"],
            "individual_predictors": ["age band", "sex", "degree", "ethnicity", "recalled 2024 vote"],
            "area_predictors": ["2024 vote shares", "party held seat in 2024", "Leave share 2016",
                                "graduate share"],
            "turnout_model": True,
            "poststratification": "Census 2021 (E&W) / 2022 (Scotland), raked to 2024 results",
            "random_effect_sd": {p: v["re_sd"] for p, v in m["models"].items()},
        },
        "swing": "proportional swing from each seat's 2024 result",
        "uncertainty": {
            "n_draws": n_draws,
            "systematic_poll_error_pp_at_25pct": SYS_ERR_PP,
            "region_sd_log_share": SIGMA_REGION,
            "seat_sd_log_share": SIGMA_SEAT,
            "intervals": "90% (5th-95th percentile)",
        },
        "fixed_seats": {"ni": 18, "speaker": 1},
        "new_parties": "Restore Britain is split out of Others using polls that list it and "
                       "given Reform UK's seat-level pattern (no survey data predates it).",
        "aggregator_tuning": TUNING_NOTES.strip(),
    }


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _style(ax, fig):
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    for s in ax.spines.values():
        s.set_color("#334155")
    ax.tick_params(colors="#94a3b8", labelsize=9)


def _plot_trend(history: list[dict], out: Path) -> None:
    df = pd.DataFrame(history)
    dates = pd.to_datetime(df["date"])
    fig, ax = plt.subplots(figsize=(12, 6))
    _style(ax, fig)
    handles = []
    for p in TREND_PARTIES:
        cfg = PARTY_CONFIG[p]
        ax.plot(dates, df[p] * 100, color=cfg["color"], lw=2)
        ax.fill_between(dates, df[f"{p}_lo90"] * 100, df[f"{p}_hi90"] * 100, color=cfg["color"], alpha=0.15)
        handles.append(mpatches.Patch(color=cfg["color"], label=cfg["label"]))
    ax.set_ylabel("Vote share (%)", color="#94a3b8")
    ax.set_title("GB voting intention — poll aggregate (90% intervals)", color="#e2e8f0",
                 fontsize=13, fontweight="bold")
    ax.grid(True, color="#334155", lw=0.5, ls="--", alpha=0.7)
    ax.set_ylim(0, None)
    ax.legend(handles=handles, loc="upper right", framealpha=0.3, facecolor="#1e293b",
              edgecolor="#334155", labelcolor="#e2e8f0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_seats(sp: dict, out: Path) -> None:
    parties = [p for p in ["lab", "con", "reform", "ld", "green", "snp", "pc", "rb", "others"] if p in sp["mrp"]]
    fig, ax = plt.subplots(figsize=(12, 5))
    _style(ax, fig)
    x = np.arange(len(parties))
    for off, (model, alpha) in zip([-0.2, 0.2], [("mrp", 0.9), ("swing", 0.45)]):
        means = [sp[model][p]["mean"] for p in parties]
        err = [[m - sp[model][p]["lo90"] for m, p in zip(means, parties)],
               [sp[model][p]["hi90"] - m for m, p in zip(means, parties)]]
        ax.bar(x + off, means, 0.38, yerr=err, capsize=3, alpha=alpha,
               color=[PARTY_CONFIG[p]["color"] for p in parties], label=MODEL_LABELS[model],
               error_kw={"ecolor": "#94a3b8", "elinewidth": 1})
    ax.axhline(326, color="#e2e8f0", ls="--", lw=1, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([PARTY_CONFIG[p]["label"] for p in parties], color="#e2e8f0")
    ax.set_ylabel("Seats", color="#94a3b8")
    ax.set_title("Seat projections — MRP vs proportional swing (90% intervals)", color="#e2e8f0",
                 fontweight="bold")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _plot_history(history: list[dict], out: Path) -> None:
    df = pd.DataFrame(history)
    weeks = [pd.Timestamp(d) for d in df["as_of"]]
    fig, ax = plt.subplots(figsize=(12, 5))
    _style(ax, fig)
    for p in ["lab", "con", "reform", "ld", "green", "snp"]:
        ax.plot(weeks, [e["mrp"][p] for e in history], color=PARTY_CONFIG[p]["color"], lw=2,
                label=PARTY_CONFIG[p]["label"])
    ax.axhline(326, color="#e2e8f0", ls="--", lw=1, alpha=0.5)
    ax.set_title("MRP seat projection by week", color="#e2e8f0", fontweight="bold")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _write(path: Path, obj, compact: bool = True) -> None:
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(obj, f, ensure_ascii=False, indent=2)


def generate(state: AggregatorState, proj: dict, history: list[dict], model_version: str) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    polls = load_polls()
    est = current_estimates(state)
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    national = {p: {"mean": e["mean"], "lo90": e["lo90"], "hi90": min(e["hi90"], 1.0),
                    **{k: PARTY_CONFIG[p][k] for k in ("label", "color")}}
                for p, e in est.items() if e["mean"] > 0.001}
    # Show parties split out of "others" separately (point estimate; their
    # interval is scaled from the others interval)
    for new_p, pp in state.others_split.items():
        if pp > 0.1 and "others" in national:
            o = national["others"]
            frac = min(pp / 100 / o["mean"], 0.95)
            national[new_p] = {"mean": round(o["mean"] * frac, 4), "lo90": round(o["lo90"] * frac, 4),
                               "hi90": round(o["hi90"] * frac, 4),
                               **{k: PARTY_CONFIG[new_p][k] for k in ("label", "color")}}
            for k in ("mean", "lo90", "hi90"):
                o[k] = round(o[k] * (1 - frac), 4)
    house = {f: {p: round(v, 2) for p, v in e.items() if abs(v) >= 0.5}
             for f, e in state.house_effects.items()}
    house = {f: e for f, e in house.items() if e}
    pollsters = sorted(polls["pollster"].unique())
    reputation = {p: {"tier": reputation_tier(p) or 0, "weight": round(reputation_weight(p), 2),
                      "n_polls": int((polls["pollster"] == p).sum())} for p in pollsters}
    vote_hist = [{k: v for k, v in row.items() if k == "date" or k in PARTIES} for row in state.history]

    payload = {
        "updated_at": updated,
        "polls_used": state.n_polls,
        "last_poll_date": state.last_poll_date,
        "as_of": state.last_date,
        "national_shares": national,
        "seat_projections": proj["seat_projections"],
        "model_labels": MODEL_LABELS,
        "party_config": PARTY_CONFIG,
        "house_effects": house,
        "pollster_reputation": reputation,
        "pollster_reputation_tiers": {str(t): w for t, w in TIER_WEIGHTS.items()},
        "marginals": proj["marginals"],
        "vote_share_history": vote_hist,
        "seat_history": history,
        "methodology": _methodology(model_version, proj["n_draws"]),
    }
    _write(JSON_OUT, payload, compact=False)
    _write(OUTPUT_DIR / "seat_probabilities.json",
           {"updated_at": updated, "n_draws": proj["n_draws"], "models": proj["seat_probabilities"]})
    _write(OUTPUT_DIR / "seat_shares.json", {"updated_at": updated, "models": proj["seat_shares"]})
    _write(OUTPUT_DIR / "constituency_meta.json",
           {"updated_at": updated, "constituencies": _constituency_meta()})

    _plot_trend(state.history, OUTPUT_DIR / "vote_share_trend.png")
    _plot_seats(proj["seat_projections"], OUTPUT_DIR / "seat_distribution.png")
    _plot_history(history, OUTPUT_DIR / "model_comparison.png")
    logger.info("Wrote website bundle to %s", OUTPUT_DIR)
    return payload


def validate_outputs(payload: dict, as_of: pd.Timestamp, max_poll_age_days: int = 14) -> None:
    """Raise if the bundle is not fit to publish."""
    problems = []
    for model, sp in payload["seat_projections"].items():
        total = sum(v["mean"] for v in sp.values())
        if abs(total - 650) > 0.5:
            problems.append(f"{model}: seat means sum to {total:.1f}, not 650")
        if sp["ni"]["mean"] != 18 or sp["speaker"]["mean"] != 1:
            problems.append(f"{model}: NI/Speaker seats not fixed")
        for p, v in sp.items():
            if not (v["lo90"] <= v["mean"] <= v["hi90"] + 1e-9):
                problems.append(f"{model}/{p}: mean outside interval")
    nat = sum(v["mean"] for v in payload["national_shares"].values())
    if abs(nat - 1) > 0.01:
        problems.append(f"national shares sum to {nat:.3f}")
    age = (as_of - pd.Timestamp(payload["last_poll_date"])).days
    if age > max_poll_age_days:
        problems.append(f"latest poll is {age} days old (> {max_poll_age_days})")
    probs = json.loads((OUTPUT_DIR / "seat_probabilities.json").read_text(encoding="utf-8"))
    for model, seats in probs["models"].items():
        if len(seats) != 631:
            problems.append(f"{model}: per-seat file has {len(seats)} seats, expected 631")
        bad = [c for c, s in seats.items() if abs(sum(s["probs"].values()) - 1) > 0.01]
        if bad:
            problems.append(f"{model}: win probabilities don't sum to 1 for {bad[:3]}")
    if problems:
        raise ValueError("Output validation failed:\n  " + "\n  ".join(problems))
    logger.info("Output validation passed")
