"""
seat_projector.py
-----------------
Monte Carlo seat projections ("if an election were held today").

Seat universe (650):
  * 631 modelled GB seats (MRP or swing baseline)
  * the Speaker's seat (Chorley), fixed as ``speaker``
  * 18 Northern Ireland seats, fixed as ``ni`` (different party system)

Per draw d:
  1. National GB shares = aggregator posterior mean
       + posterior noise         (MVN, aggregator posterior covariance)
       + systematic poll error   (MVN, SD = SYS_ERR_PP x sqrt(share / 25%),
                                  correlated with the residual correlation)
     clipped at a small floor and renormalised.
  2. Seat log-shares = baseline log-shares
       + region error  N(0, SIGMA_REGION) per region x party
       + seat error    N(0, SIGMA_SEAT)   per seat x party
  3. Calibration: an additive shift per party on the log-share scale,
     solved so the vote-weighted GB aggregate of the softmax equals the
     national draw (``calibrate_logshift``). This is the ONLY place the
     model is calibrated to the polls. Parties that do not stand in a seat
     (log-share -inf, e.g. SNP outside Scotland) stay at zero.
  4. FPTP: argmax per seat.

The old projector scaled shares multiplicatively, never modelled ``others``,
gave all-zero seats (NI + census gaps) to Labour via argmax index 0 (32
phantom seats), used single-poll noise as national uncertainty, and had no
seat- or region-level error.

Uncertainty constants (documented choices; see methodology page):
  SYS_ERR_PP   1.5pp at a 25% share: typical GB final-poll average error.
  SIGMA_REGION 0.08 on the log-share scale (about +/-8% relative).
  SIGMA_SEAT   0.15 on the log-share scale (about +/-4.5pp for a party on 30%).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.aggregator import AggregatorState, load_state
from src.mrp import VOTE_PARTIES

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_PATH = DATA_DIR / "results_2024.csv"

N_DRAWS = 10_000
CI_LO, CI_HI = 5, 95          # 90% intervals (keys lo90 / hi90)
N_MARGINALS = 20
SYS_ERR_PP = 1.5
SIGMA_REGION = 0.08
SIGMA_SEAT = 0.15
SEED = 20240704

NAT_PARTIES = list(VOTE_PARTIES)      # parties in the poll aggregate
# Competing parties in the seat model: the aggregate's parties plus new
# parties split out of "others". Restore Britain (founded 2025, after BES W30)
# has no survey-based geography; it is given Reform UK's seat pattern, the
# closest available proxy, so it no longer inflates the 2024 independents
# that make up the rest of "others".
NEW_PARTY_PROXY = {"rb": "reform"}
PARTIES = NAT_PARTIES + list(NEW_PARTY_PROXY)
FIXED = ["speaker", "ni"]
ALL_SEAT_KEYS = PARTIES + FIXED
TOTAL_SEATS = 650


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def calibrate_logshift(log_s: np.ndarray, target: np.ndarray, w: np.ndarray,
                       iters: int = 200, tol: float = 1e-9) -> np.ndarray:
    """
    Find delta (per party; per draw if log_s is 3-D) such that
    sum_i w_i softmax(log_s_i + delta) / sum w = target. Returns the shares.

    log_s  (..., n_seats, n_parties), -inf where a party does not stand
    target (..., n_parties), sums to 1
    w      (n_seats,)
    """
    w = w / w.sum()
    active = target > 0
    # A party with a zero target gets zero share everywhere
    log_s = np.where(active[..., None, :], log_s, -np.inf)
    delta = np.zeros(log_s.shape[:-2] + (log_s.shape[-1],))
    for _ in range(iters):
        S = _softmax(log_s + delta[..., None, :])
        cur = np.einsum("...ij,i->...j", S, w)
        step = np.where(active, np.log(np.maximum(target, 1e-12) / np.maximum(cur, 1e-12)), 0.0)
        delta = delta + step
        if np.max(np.abs(step)) < tol:
            break
    return _softmax(log_s + delta[..., None, :])


# ---------------------------------------------------------------------------
# National draws
# ---------------------------------------------------------------------------

def sample_national(state: AggregatorState, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, len(PARTIES)) national shares; new parties are split out of others."""
    nat = _sample_aggregate(state, n, rng)
    others = nat[:, NAT_PARTIES.index("others")]
    o_mean = max(state.party_states["others"].mean, 1e-6)
    cols = [nat]
    for new_p in NEW_PARTY_PROXY:
        frac = min(state.others_split.get(new_p, 0.0) / o_mean, 0.95)
        part = others * frac
        nat[:, NAT_PARTIES.index("others")] -= part
        cols.append(part[:, None])
    return np.hstack(cols)


def _sample_aggregate(state: AggregatorState, n: int, rng: np.random.Generator) -> np.ndarray:
    parties = state.parties
    idx = [parties.index(p) for p in NAT_PARTIES]
    mean = np.array([state.party_states[p].mean for p in NAT_PARTIES])          # pp
    cov_post = np.asarray(state.cov_matrix)[np.ix_(idx, idx)]
    corr = np.asarray(state.corr_matrix)[np.ix_(idx, idx)]
    sys_sd = SYS_ERR_PP * np.sqrt(np.maximum(mean, 0.1) / 25.0)
    cov = cov_post + corr * np.outer(sys_sd, sys_sd)
    draws = rng.multivariate_normal(mean, cov, size=n, method="eigh")
    draws = np.maximum(draws, 0.05)
    return draws / draws.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def _fixed_seats() -> tuple[int, int, str | None]:
    r = pd.read_csv(RESULTS_PATH)
    n_ni = int((r["region_label"] == "northern_ireland").sum())
    spk = r.loc[r["speaker_seat"], "constituency_code"]
    return n_ni, int(len(spk)), (spk.iloc[0] if len(spk) else None)


def project_model(baseline: pd.DataFrame, national: np.ndarray,
                  rng: np.random.Generator, batch: int = 500) -> dict:
    """Run the Monte Carlo for one baseline. ``national`` is (D, k) fractions."""
    D = national.shape[0]
    baseline = _with_new_parties(baseline)
    n, k = len(baseline), len(PARTIES)
    base = baseline[PARTIES].to_numpy(float)
    with np.errstate(divide="ignore"):
        log_b = np.log(np.where(base > 0, base, 0.0))
    w = baseline["exp_votes"].to_numpy(float)
    regions = baseline["region_label"].to_numpy()
    reg_codes, reg_idx = np.unique(regions, return_inverse=True)

    win_counts = np.zeros((n, k), dtype=np.int64)
    seat_counts = np.zeros((D, k), dtype=np.int32)
    shares_all = np.zeros((D, n, k), dtype=np.float32)

    for s in range(0, D, batch):
        e = min(s + batch, D)
        b = e - s
        reg_err = rng.normal(0, SIGMA_REGION, size=(b, len(reg_codes), k))[:, reg_idx, :]
        seat_err = rng.normal(0, SIGMA_SEAT, size=(b, n, k))
        S = calibrate_logshift(log_b[None] + reg_err + seat_err, national[s:e], w)
        winners = S.argmax(axis=-1)                       # (b, n)
        for j in range(k):
            seat_counts[s:e, j] = (winners == j).sum(axis=1)
        np.add.at(win_counts, (np.tile(np.arange(n), b), winners.ravel()), 1)
        shares_all[s:e] = S.astype(np.float32)

    assert np.all(seat_counts.sum(axis=1) == n), "seat counts do not sum to modelled seats"
    return {"seat_counts": seat_counts, "win_prob": win_counts / D, "shares": shares_all}


def _with_new_parties(baseline: pd.DataFrame) -> pd.DataFrame:
    b = baseline.copy()
    for new_p, proxy in NEW_PARTY_PROXY.items():
        if new_p not in b.columns:
            b[new_p] = b[proxy]
    return b


def _summarise(counts: np.ndarray, n_ni: int, n_spk: int) -> dict:
    out = {}
    for j, p in enumerate(PARTIES):
        c = counts[:, j]
        out[p] = {"mean": round(float(c.mean()), 1), "median": int(np.median(c)),
                  "lo90": int(np.percentile(c, CI_LO)), "hi90": int(np.percentile(c, CI_HI)),
                  "p_majority": round(float(np.mean(c >= 326)), 4),
                  "p_largest": 0.0}
    largest = counts.argmax(axis=1)
    for j, p in enumerate(PARTIES):
        out[p]["p_largest"] = round(float(np.mean(largest == j)), 4)
    out["speaker"] = {"mean": float(n_spk), "median": n_spk, "lo90": n_spk, "hi90": n_spk}
    out["ni"] = {"mean": float(n_ni), "median": n_ni, "lo90": n_ni, "hi90": n_ni}
    return out


def _compute_marginals_from_mc(mean_shares, win_prob, codes, names, parties,
                               incumbents_2024=None, n_marginals=N_MARGINALS) -> list[dict]:
    """Tightest seats by gap between the top two parties' mean simulated shares."""
    incumbents_2024 = incumbents_2024 or {}
    order = np.argsort(-mean_shares, axis=1)
    rows = []
    for s in range(mean_shares.shape[0]):
        a, b = order[s, 0], order[s, 1]
        fs, ss = float(mean_shares[s, a]), float(mean_shares[s, b])
        rows.append({
            "constituency": names[s], "constituency_code": codes[s],
            "leader": parties[a], "runner_up": parties[b],
            "leader_share": round(fs, 4), "runner_up_share": round(ss, 4),
            "margin": round(fs - ss, 4), "swing_needed": round((fs - ss) / 2, 4),
            "p_win_leader": round(float(win_prob[s, a]), 4),
            "incumbent_2024": incumbents_2024.get(codes[s]),
            # back-compat aliases used by older site code
            "incumbent": parties[a], "challenger": parties[b],
            "incumbent_share": round(fs, 4), "challenger_share": round(ss, 4),
        })
    rows.sort(key=lambda x: x["margin"])
    return rows[:n_marginals]


def _load_incumbents_2024() -> dict[str, str]:
    r = pd.read_csv(RESULTS_PATH)
    cols = [f"{p}_2024" for p in NAT_PARTIES]
    win = np.array(NAT_PARTIES)[r[cols].to_numpy().argmax(axis=1)]
    out = dict(zip(r["constituency_code"], win))
    for code in r.loc[r["region_label"] == "northern_ireland", "constituency_code"]:
        out[code] = "ni"
    for code in r.loc[r["speaker_seat"], "constituency_code"]:
        out[code] = "speaker"
    return out


def _per_seat(baseline: pd.DataFrame, res: dict) -> tuple[dict, dict]:
    S = res["shares"]
    mean, lo, hi = S.mean(0), np.percentile(S, CI_LO, 0), np.percentile(S, CI_HI, 0)
    probs, shares = {}, {}
    for i, row in baseline.reset_index(drop=True).iterrows():
        code = row["constituency_code"]
        meta = {"name": row["constituency_name"], "region": row["region_label"]}
        probs[code] = {**meta, "probs": {p: round(float(res["win_prob"][i, j]), 4)
                                         for j, p in enumerate(PARTIES) if res["win_prob"][i, j] > 0}}
        shares[code] = {**meta, "shares": {p: {"mean": round(float(mean[i, j]), 4),
                                               "lo90": round(float(lo[i, j]), 4),
                                               "hi90": round(float(hi[i, j]), 4)}
                                           for j, p in enumerate(PARTIES) if mean[i, j] > 0.001}}
    return probs, shares


def project(baselines: dict[str, pd.DataFrame], state: AggregatorState | None = None,
            n_draws: int = N_DRAWS, seed: int = SEED, per_seat: bool = True) -> dict:
    """
    baselines: {"mrp": df, "swing": df} with columns constituency_code,
    constituency_name, region_label, <PARTIES>, exp_votes (631 GB seats).
    """
    state = state or load_state()
    rng = np.random.default_rng(seed)
    national = sample_national(state, n_draws, rng)
    n_ni, n_spk, spk_code = _fixed_seats()
    incumbents = _load_incumbents_2024()

    out = {"seat_projections": {}, "seat_probabilities": {}, "seat_shares": {},
           "marginals": [], "n_draws": n_draws}
    for name, base in baselines.items():
        base = base[base["constituency_code"] != spk_code].reset_index(drop=True)
        if base[NAT_PARTIES].isna().any().any() or (base[NAT_PARTIES].sum(axis=1) <= 0).any():
            raise ValueError(f"{name}: baseline has missing or all-zero seats")
        total = len(base) + n_ni + n_spk
        if total != TOTAL_SEATS:
            raise ValueError(f"{name}: {len(base)} modelled + {n_ni} NI + {n_spk} Speaker = {total}, not 650")
        res = project_model(base, national, rng)
        out["seat_projections"][name] = _summarise(res["seat_counts"], n_ni, n_spk)
        if per_seat:
            out["seat_probabilities"][name], out["seat_shares"][name] = _per_seat(base, res)
        if name == "mrp" or not out["marginals"]:
            out["marginals"] = _compute_marginals_from_mc(
                res["shares"].mean(0), res["win_prob"], base["constituency_code"].tolist(),
                base["constituency_name"].tolist(), PARTIES, incumbents)
        proj = out["seat_projections"][name]
        logger.info("%s: %s", name.upper(), ", ".join(
            f"{p} {proj[p]['mean']:.0f} [{proj[p]['lo90']}-{proj[p]['hi90']}]"
            for p in sorted(PARTIES, key=lambda q: -proj[q]["mean"])))
    return out
