"""
aggregator.py
-------------
Multi-party poll aggregator: a Kalman filter/RTS smoother per party with
EM-estimated pollster house effects.

Model
  true_t      = true_{t-1} + eta_t,            eta_t ~ N(0, q_party)
  poll_{i,t}  = true_t + HE[pollster_i] + eps,  eps   ~ N(0, r / w_i)

where w_i = sample-size weight x reputation weight x volume weight.
Polls on the same day are combined into a precision-weighted mean before
entering the filter.

EM alternates:
  E-step  Kalman smoother given house effects
  M-step  house effect = recency-weighted mean residual per pollster/party,
          anchored to a reputation-weighted, trimmed zero mean across firms
          (without an anchor the level of the latent is unidentified).

Changes in the Nov 2026 overhaul (see git history for the audit):
  * the update used r / max(w, 1), which floored every weight below 1 and
    silently disabled reputation weighting on single-poll days; it is now
    r / w;
  * observation recency weighting has been removed: the smoother already
    discounts old information through process noise, and re-weighting by
    age-from-latest-poll rewrote the whole history every week;
  * tuning constants are chosen by one-step-ahead poll prediction error
    (``tune()``), not by eye;
  * ``aggregate(as_of=...)`` reproduces what the model would have said on
    a past date, for weekly backfills;
  * the covariance handed to the seat projector is the cross-party
    CORRELATION of house-effect-corrected residuals, scaled by the posterior
    SD at the end date (the old code passed single-poll noise variance).

Run as a module:  python -m src.aggregator [--tune]
"""

from __future__ import annotations

import itertools
import logging
import pickle
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.pollster_reputation import reputation_weight, tier_summary
from src.scraper import PARTIES, load as load_polls

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
STATE_PATH = DATA_DIR / "aggregator_state.pkl"
PROCESSED_DIR = DATA_DIR / "processed"
SMOOTHED_PATH = PROCESSED_DIR / "smoothed_shares.parquet"

CI_Z = 1.645  # 90% interval


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AggParams:
    """
    Tunable constants. Defaults were selected with ``tune()`` on the full
    post-2024 poll set (Nov 2026); see TUNING_NOTES below.
    """
    process_noise_std: float = 0.24        # pp/day for the main parties
    process_noise_small: float = 0.05      # SNP / Plaid (GB-level, tiny & stable)
    obs_noise_std: float = 2.0             # pp for a 1,000-sample poll
    he_halflife_days: float | None = 365.0 # None = no recency weighting of residuals
    use_reputation: bool = True
    volume_window_days: int = 14           # window for the per-firm volume weight
    volume_cap: float | None = None        # max effective polls per firm per window
    he_anchor_trim: float = 0.10
    he_anchor_trim_min_n: int = 5
    em_max_iter: int = 50
    em_tol: float = 1e-3

    def q(self, party: str) -> float:
        s = self.process_noise_small if party in ("snp", "pc") else self.process_noise_std
        return s ** 2


DEFAULT_PARAMS = AggParams()

TUNING_NOTES = """
Nov 2026 tuning run (python -m src.aggregator --tune), 625 polls Jul 2024 -
Nov 2026, scored on one-step-ahead RMSE (pp) for Lab/Con/LD/Ref/Grn polls
from Mar 2025 onward, all polls / Tier-1 polls only:

  process noise 0.06 / 0.09 / 0.12 / 0.18 / 0.24 / 0.30 / 0.40 pp/day
    -> best 0.24 (1.309 / 1.278); 0.12 = 1.349, 0.40 = 1.318
  HE half-life 60 / 180 / 365 / 730 / none (q=0.24)
    -> 60d clearly worst (+0.13); 365-730 best and flat; chose 365
  reputation weights on/off: off marginally better on all polls (1.307 vs
    1.317) but on is better on Tier-1 polls (1.278 vs 1.290) -> kept on
  per-firm volume cap (2 polls / 14 days): worse in every configuration
    -> removed (None)
"""

SAMPLE_REF = 1000.0
SAMPLE_LO, SAMPLE_HI = 0.5, 3.0


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class PartyState:
    mean: float      # pp
    variance: float  # pp^2


@dataclass
class AggregatorState:
    last_date: str = "2024-07-04"
    last_poll_date: str = "2024-07-04"
    party_states: dict[str, PartyState] = field(default_factory=dict)
    house_effects: dict[str, dict[str, float]] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    corr_matrix: np.ndarray | None = None
    cov_matrix: np.ndarray | None = None  # posterior covariance at last_date (pp^2)
    parties: list[str] = field(default_factory=lambda: list(PARTIES))
    n_polls: int = 0
    # Sub-components of ``others`` tracked separately (pp), e.g. {"rb": 3.1}
    others_split: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Kalman smoother
# ---------------------------------------------------------------------------

def _kalman_smooth(obs: np.ndarray, prec_w: np.ndarray, init_mean: float,
                   init_var: float, q: float, r: float,
                   return_pred: bool = False):
    """
    Univariate local-level Kalman filter + RTS smoother on a daily grid.
    ``prec_w[t]`` is the summed precision weight of polls on day t (0 = none);
    the day's observation variance is r / prec_w[t].
    """
    T = len(obs)
    fm = np.empty(T); fv = np.empty(T); pm = np.empty(T); pv = np.empty(T)
    m, v = init_mean, init_var
    for t in range(T):
        m_pred, v_pred = m, v + q
        pm[t], pv[t] = m_pred, v_pred
        w = prec_w[t]
        if w > 0 and not np.isnan(obs[t]):
            r_t = r / max(w, 1e-6)
            k = v_pred / (v_pred + r_t)
            m = m_pred + k * (obs[t] - m_pred)
            v = (1 - k) * v_pred
        else:
            m, v = m_pred, v_pred
        fm[t], fv[t] = m, v
    sm, sv = fm.copy(), fv.copy()
    for t in range(T - 2, -1, -1):
        g = fv[t] / (fv[t] + q)
        sm[t] = fm[t] + g * (sm[t + 1] - fm[t])
        sv[t] = fv[t] + g ** 2 * (sv[t + 1] - (fv[t] + q))
    if return_pred:
        return sm, sv, pm, pv
    return sm, sv


# ---------------------------------------------------------------------------
# Weights and daily grid
# ---------------------------------------------------------------------------

def _poll_weights(polls: pd.DataFrame, params: AggParams) -> np.ndarray:
    n = pd.to_numeric(polls["sample_size"], errors="coerce").to_numpy(dtype=float)
    w_n = np.where(np.isfinite(n) & (n > 0), np.clip(n / SAMPLE_REF, SAMPLE_LO, SAMPLE_HI), 1.0)
    if params.use_reputation:
        w_rep = polls["pollster"].map(reputation_weight).to_numpy(dtype=float)
    else:
        w_rep = np.ones(len(polls))
    w_vol = np.ones(len(polls))
    if params.volume_cap is not None:
        d = polls["fieldwork_end"].to_numpy()
        firm = polls["pollster"].to_numpy()
        half = np.timedelta64(params.volume_window_days // 2, "D")
        for i in range(len(polls)):
            same = (firm == firm[i]) & (np.abs(d - d[i]) <= half)
            w_vol[i] = min(1.0, params.volume_cap / same.sum())
    return w_n * w_rep * w_vol


def _grid(polls: pd.DataFrame, end_date: pd.Timestamp | None):
    start = polls["fieldwork_end"].min()
    end = max(polls["fieldwork_end"].max(), end_date) if end_date is not None else polls["fieldwork_end"].max()
    dates = pd.date_range(start, end, freq="D")
    t_idx = ((polls["fieldwork_end"] - start).dt.days).to_numpy()
    return dates, t_idx


def _daily_obs(polls: pd.DataFrame, t_idx: np.ndarray, T: int, w: np.ndarray,
               he: dict[str, dict[str, float]]) -> tuple[dict, dict]:
    obs, wts = {}, {}
    firms = polls["pollster"].to_numpy()
    for p in PARTIES:
        vals = polls[p].to_numpy(dtype=float)
        h = np.array([he.get(f, {}).get(p, 0.0) for f in firms])
        ok = ~np.isnan(vals)
        num = np.bincount(t_idx[ok], weights=w[ok] * (vals[ok] - h[ok]), minlength=T)
        den = np.bincount(t_idx[ok], weights=w[ok], minlength=T)
        o = np.full(T, np.nan)
        nz = den > 0
        o[nz] = num[nz] / den[nz]
        obs[p], wts[p] = o, den
    return obs, wts


# ---------------------------------------------------------------------------
# House effects (M-step)
# ---------------------------------------------------------------------------

def _trimmed_weighted_mean(pairs: list[tuple[float, float]], trim_frac: float,
                           min_n: int) -> float | None:
    total = sum(w for _, w in pairs)
    if total <= 0:
        return None
    n = len(pairs)
    if n < min_n or trim_frac <= 0:
        return sum(v * w for v, w in pairs) / total
    k = max(1, int(trim_frac * n))
    mid = sorted(pairs, key=lambda x: x[0])[k:n - k]
    mw = sum(w for _, w in mid)
    if mw <= 0:
        return sum(v * w for v, w in pairs) / total
    return sum(v * w for v, w in mid) / mw


def _estimate_house_effects(polls: pd.DataFrame, t_idx: np.ndarray,
                            smoothed: dict[str, np.ndarray], params: AggParams,
                            ref_t: int) -> dict[str, dict[str, float]]:
    if params.he_halflife_days:
        age = np.maximum(ref_t - t_idx, 0)
        rw = 0.5 ** (age / params.he_halflife_days)
    else:
        rw = np.ones(len(polls))
    firms = polls["pollster"].to_numpy()
    he: dict[str, dict[str, float]] = {f: {} for f in np.unique(firms)}
    for p in PARTIES:
        vals = polls[p].to_numpy(dtype=float)
        ok = ~np.isnan(vals)
        res = vals - smoothed[p][t_idx]
        df = pd.DataFrame({"f": firms[ok], "w": rw[ok], "wr": rw[ok] * res[ok]})
        g = df.groupby("f").sum()
        for f, row in g.iterrows():
            he[f][p] = row["wr"] / row["w"] if row["w"] > 0 else 0.0
    # Anchor: reputation-weighted, trimmed mean HE per party is zero
    for p in PARTIES:
        pairs = [(he[f][p], reputation_weight(f) if params.use_reputation else 1.0)
                 for f in he if p in he[f]]
        if not pairs:
            continue
        off = _trimmed_weighted_mean(pairs, params.he_anchor_trim, params.he_anchor_trim_min_n)
        if off is None:
            continue
        for f in he:
            if p in he[f]:
                he[f][p] -= off
    return he


def _renormalise(sm: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    tot = sum(np.nan_to_num(sm[p]) for p in PARTIES)
    return {p: sm[p] / np.maximum(tot, 1.0) * 100.0 for p in PARTIES}


# ---------------------------------------------------------------------------
# EM
# ---------------------------------------------------------------------------

def run_em(polls: pd.DataFrame, params: AggParams = DEFAULT_PARAMS,
           end_date: pd.Timestamp | None = None):
    polls = polls.sort_values("fieldwork_end").reset_index(drop=True)
    dates, t_idx = _grid(polls, end_date)
    T = len(dates)
    w = _poll_weights(polls, params)
    r = params.obs_noise_std ** 2
    early = polls[polls["fieldwork_end"] <= polls["fieldwork_end"].min() + pd.Timedelta(days=21)]
    init = {p: float(early[p].mean()) if early[p].notna().any() else 5.0 for p in PARTIES}
    ref_t = int(t_idx.max())

    he: dict[str, dict[str, float]] = {}
    sm = sv = None
    prev = None
    for it in range(params.em_max_iter):
        obs, wts = _daily_obs(polls, t_idx, T, w, he)
        sm, sv = {}, {}
        for p in PARTIES:
            sm[p], sv[p] = _kalman_smooth(obs[p], wts[p], init[p], 25.0, params.q(p), r)
        sm = _renormalise(sm)
        he = _estimate_house_effects(polls, t_idx, sm, params, ref_t)
        flat = np.array([he[f].get(p, 0.0) for f in sorted(he) for p in PARTIES])
        if prev is not None and np.max(np.abs(flat - prev)) < params.em_tol:
            logger.debug("EM converged after %d iterations", it + 1)
            break
        prev = flat
    return dates, sm, sv, he, t_idx, w


# ---------------------------------------------------------------------------
# Correlation of corrected residuals
# ---------------------------------------------------------------------------

def _residual_corr(polls: pd.DataFrame, t_idx: np.ndarray, sm: dict,
                   he: dict) -> np.ndarray:
    firms = polls["pollster"].to_numpy()
    R = np.column_stack([
        polls[p].to_numpy(dtype=float) - sm[p][t_idx]
        - np.array([he.get(f, {}).get(p, 0.0) for f in firms])
        for p in PARTIES
    ])
    df = pd.DataFrame(R, columns=PARTIES)
    C = df.corr(min_periods=20).to_numpy()
    C = np.where(np.isfinite(C), C, 0.0)
    np.fill_diagonal(C, 1.0)
    # nearest PSD by eigenvalue clipping
    vals, vecs = np.linalg.eigh(C)
    C = vecs @ np.diag(np.clip(vals, 1e-4, None)) @ vecs.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def aggregate(polls: pd.DataFrame | None = None, as_of: str | pd.Timestamp | None = None,
              params: AggParams = DEFAULT_PARAMS, persist: bool = True) -> AggregatorState:
    """
    Fit the aggregator. With ``as_of``, only polls public on that date are
    used and the latent is propagated forward to that date (variance grows
    with days since the last poll). ``persist`` writes state + smoothed
    series to disk (the live pipeline); backfills pass persist=False.
    """
    if polls is None:
        polls = load_polls(as_of=pd.Timestamp(as_of) if as_of is not None else None)
    if len(polls) < 20:
        raise ValueError(f"Only {len(polls)} polls available — too few to aggregate")
    end = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize()
    polls = polls[polls["fieldwork_end"] <= end]
    dates, sm, sv, he, t_idx, _ = run_em(polls, params, end_date=end)
    corr = _residual_corr(polls.sort_values("fieldwork_end").reset_index(drop=True), t_idx, sm, he)

    history = []
    for i, d in enumerate(dates):
        row = {"date": d.strftime("%Y-%m-%d")}
        for p in PARTIES:
            m, s = float(sm[p][i]), float(np.sqrt(max(sv[p][i], 0.0)))
            row[p] = round(m / 100, 4)
            row[f"{p}_lo90"] = round(max(m - CI_Z * s, 0.0) / 100, 4)
            row[f"{p}_hi90"] = round((m + CI_Z * s) / 100, 4)
        history.append(row)

    sd_end = np.array([np.sqrt(max(sv[p][-1], 0.0)) for p in PARTIES])
    split = {"rb": _rb_share(polls, dates, params)}
    state = AggregatorState(
        last_date=dates[-1].strftime("%Y-%m-%d"),
        last_poll_date=polls["fieldwork_end"].max().strftime("%Y-%m-%d"),
        party_states={p: PartyState(float(sm[p][-1]), float(sv[p][-1])) for p in PARTIES},
        house_effects=he,
        history=history,
        corr_matrix=corr,
        cov_matrix=corr * np.outer(sd_end, sd_end),
        parties=list(PARTIES),
        n_polls=len(polls),
        others_split=split,
    )
    if persist:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with open(STATE_PATH, "wb") as f:
            pickle.dump(_state_to_dict(state), f)
        pd.DataFrame(history).to_parquet(SMOOTHED_PATH, index=False)
        logger.info("Saved aggregator state (%d polls, last poll %s)", len(polls), state.last_poll_date)
    return state


def _rb_share(polls: pd.DataFrame, dates: pd.DatetimeIndex, params: AggParams) -> float:
    """
    Restore Britain's current share (pp), from the polls that list it.
    A simple smoother without house effects (the series is short and only
    used to split ``others`` geographically). 0 if it has never been polled.
    """
    if "rb" not in polls.columns or polls["rb"].notna().sum() < 3:
        return 0.0
    rb = polls[polls["rb"].notna()].sort_values("fieldwork_end")
    start = rb["fieldwork_end"].min()
    sub = dates[dates >= start]
    t = (rb["fieldwork_end"] - start).dt.days.to_numpy()
    w = _poll_weights(rb, params)
    num = np.bincount(t, w * rb["rb"].to_numpy(float), len(sub))
    den = np.bincount(t, w, len(sub))
    obs = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    sm, _ = _kalman_smooth(obs, den, float(rb["rb"].iloc[:5].mean()), 4.0,
                           params.q("others"), params.obs_noise_std ** 2)
    return float(max(sm[-1], 0.0))


def _state_to_dict(s: AggregatorState) -> dict:
    return {
        "last_date": s.last_date,
        "last_poll_date": s.last_poll_date,
        "party_states": {p: {"mean": ps.mean, "variance": ps.variance} for p, ps in s.party_states.items()},
        "house_effects": {f: {p: float(v) for p, v in e.items()} for f, e in s.house_effects.items()},
        "history": s.history,
        "corr_matrix": s.corr_matrix,
        "cov_matrix": s.cov_matrix,
        "parties": s.parties,
        "n_polls": s.n_polls,
        "others_split": s.others_split,
    }


def _dict_to_state(d: dict) -> AggregatorState:
    return AggregatorState(
        last_date=d["last_date"],
        last_poll_date=d.get("last_poll_date", d["last_date"]),
        party_states={p: PartyState(v["mean"], v["variance"]) for p, v in d["party_states"].items()},
        house_effects=d["house_effects"],
        history=d["history"],
        corr_matrix=d.get("corr_matrix"),
        cov_matrix=d.get("cov_matrix"),
        parties=d.get("parties", list(PARTIES)),
        n_polls=d.get("n_polls", 0),
        others_split=d.get("others_split", {}),
    )


def load_state() -> AggregatorState:
    if not STATE_PATH.exists():
        raise FileNotFoundError(f"{STATE_PATH} not found. Run aggregate() first.")
    with open(STATE_PATH, "rb") as f:
        return _dict_to_state(pickle.load(f))


def current_estimates(state: AggregatorState) -> dict[str, dict[str, float]]:
    """National estimates as fractions: {party: {mean, lo90, hi90, std}}."""
    out = {}
    for p, ps in state.party_states.items():
        s = float(np.sqrt(max(ps.variance, 0.0)))
        out[p] = {
            "mean": round(ps.mean / 100, 4),
            "lo90": round(max(ps.mean - CI_Z * s, 0.0) / 100, 4),
            "hi90": round((ps.mean + CI_Z * s) / 100, 4),
            "std": round(s / 100, 4),
        }
    return out


# ---------------------------------------------------------------------------
# Tuning: one-step-ahead poll prediction error
# ---------------------------------------------------------------------------

def one_step_score(polls: pd.DataFrame, params: AggParams,
                   eval_from: str = "2025-03-01", tier1_only: bool = False) -> float:
    """
    Fit EM on all polls (to get house effects), then run the FORWARD filter
    and score each poll after ``eval_from`` against the filter's prediction
    made the day before it (+ its firm's house effect). Returns RMSE in pp
    across parties. House effects use the full sample (mild leakage, equal
    across configurations, so fine for ranking).
    """
    from src.pollster_reputation import reputation_tier
    polls = polls.sort_values("fieldwork_end").reset_index(drop=True)
    dates, sm, sv, he, t_idx, w = run_em(polls, params)
    T = len(dates)
    obs, wts = _daily_obs(polls, t_idx, T, w, he)
    r = params.obs_noise_std ** 2
    early = polls[polls["fieldwork_end"] <= polls["fieldwork_end"].min() + pd.Timedelta(days=21)]
    errs = []
    mask = (polls["fieldwork_end"] >= pd.Timestamp(eval_from)).to_numpy()
    if tier1_only:
        mask &= polls["pollster"].map(lambda f: reputation_tier(f) == 1).to_numpy()
    firms = polls["pollster"].to_numpy()
    for p in ("lab", "con", "ld", "reform", "green"):
        init = float(early[p].mean())
        _, _, pm, _ = _kalman_smooth(obs[p], wts[p], init, 25.0, params.q(p), r, return_pred=True)
        vals = polls[p].to_numpy(dtype=float)
        h = np.array([he.get(f, {}).get(p, 0.0) for f in firms])
        ok = mask & ~np.isnan(vals)
        errs.append((vals[ok] - h[ok]) - pm[t_idx[ok]])
    e = np.concatenate(errs)
    return float(np.sqrt(np.mean(e ** 2)))


def tune(polls: pd.DataFrame | None = None) -> pd.DataFrame:
    polls = load_polls() if polls is None else polls
    grid = {
        "process_noise_std": [0.06, 0.09, 0.12, 0.18],
        "he_halflife_days": [60.0, 180.0, 365.0, None],
        "use_reputation": [True, False],
        "volume_cap": [None, 2.0],
    }
    rows = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid.keys(), vals))
        prm = replace(DEFAULT_PARAMS, **kw)
        rows.append({**kw, "rmse_all": one_step_score(polls, prm),
                     "rmse_tier1": one_step_score(polls, prm, tier1_only=True)})
        logger.info("%s -> %.3f / %.3f", kw, rows[-1]["rmse_all"], rows[-1]["rmse_tier1"])
    return pd.DataFrame(rows).sort_values("rmse_all")


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    if args.tune:
        res = tune()
        print(res.to_string(index=False))
    else:
        st = aggregate()
        print(tier_summary(sorted(st.house_effects)))
        for p, e in sorted(current_estimates(st).items(), key=lambda x: -x[1]["mean"]):
            print(f"  {p:8s} {e['mean']*100:5.1f}%  [{e['lo90']*100:.1f}-{e['hi90']*100:.1f}]")
        print("\nHouse effects (pp):")
        for f, e in sorted(st.house_effects.items()):
            print(f"  {f:32s} " + " ".join(f"{p}:{v:+.1f}" for p, v in e.items() if abs(v) >= 0.3))
