"""
mrp.py
------
Multilevel regression and poststratification (MRP).

Regression (offline, ``python -m src.mrp --refit``)
  Data: BES Internet Panel Wave 30 (May 2025), respondents with a party vote
  intention (don't knows and won't-votes excluded).
  One binary multilevel logit per party, fitted with statsmodels'
  BinomialBayesMixedGLM (variational Bayes):

    logit P(vote k) = b0 + age band + sex + degree + ethnicity
                      + nation dummies
                      + recalled 2024 vote
                      + area terms: logit 2024 share of k and of Lab/Con/LD/Ref
                        in the respondent's seat, "k held the seat in 2024",
                        Leave %, graduate %
                      + u_region + u_seat          (random intercepts)

  SNP is fitted on Scottish respondents only, Plaid on Welsh only.
  A turnout model has the same structure, with outcome "very likely to vote"
  and the seat's 2024 turnout as the area term.

  Recalled 2024 vote is an individual predictor AND a dimension of the
  poststratification frame: each seat's census cells are raked to the seat's
  actual 2024 result (see _add_past_vote), so training and prediction use the
  same variable. (The pre-Nov-2026 model trained on individual past vote but
  predicted with the seat's vote SHARE plugged into the same coefficient.)

Poststratification (``poststratify()``)
  For every constituency x 40 demographic cells (data/census_2021.csv):
    P(party k) from each model -> normalised across parties per cell,
    P(turnout) shifted per seat so implied turnout matches 2024,
    seat share_k = sum(pop x turnout x share_k) / sum(pop x turnout).
  Output: data/processed/mrp_shares.parquet (BASELINE shares; national
  calibration to the poll aggregate happens in seat_projector.py, in one
  place, by a multinomial logit shift).

Coefficients are stored as plain JSON (data/mrp_model.json), not pickled
model objects.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
BES_PATH = DATA_DIR / "bes_2024.csv"
RESULTS_PATH = DATA_DIR / "results_2024.csv"
CENSUS_PATH = DATA_DIR / "census_2021.csv"
MODEL_PATH = DATA_DIR / "mrp_model.json"
PROCESSED_DIR = DATA_DIR / "processed"
MRP_SHARES_PATH = PROCESSED_DIR / "mrp_shares.parquet"

MODEL_VERSION = "mrp-v2"

VOTE_PARTIES = ["lab", "con", "ld", "reform", "green", "snp", "pc", "others"]
NATION_ONLY = {"snp": "scotland", "pc": "wales"}
BES_CODE = {"others": "other"}  # party key -> BES vote_intention code
AREA_RIVALS = ["lab", "con", "ld", "reform"]

AGE_LEVELS = ["18-24", "25-34", "35-49", "50-64", "65+"]
AGE_REF = "35-49"
SEX_LEVELS = ["male", "female"]
EDU_LEVELS = ["degree", "no_degree"]
ETH_LEVELS = ["white_british", "other"]

# Recalled 2024 vote. "none" = did not vote / too young / can't recall.
PAST_LEVELS = ["lab", "con", "ld", "reform", "green", "snp", "pc", "other", "none"]
PAST_REF = "none"
PAST_RESULT_COL = {"lab": "lab_2024", "con": "con_2024", "ld": "ld_2024",
                   "reform": "reform_2024", "green": "green_2024", "snp": "snp_2024",
                   "pc": "pc_2024", "other": "others_2024"}


# ---------------------------------------------------------------------------
# Area features
# ---------------------------------------------------------------------------

def _logit(x):
    x = np.clip(np.asarray(x, dtype=float), 0.005, 0.95)
    return np.log(x / (1 - x))


def area_features(results: pd.DataFrame) -> pd.DataFrame:
    """Standardised seat-level predictors, indexed by constituency_code."""
    r = results.set_index("constituency_code")
    gb = r[r["region_label"] != "northern_ireland"]
    feats = pd.DataFrame(index=r.index)
    for p in VOTE_PARTIES:
        feats[f"a_{p}"] = _logit(r[f"{p}_2024"])
    feats["a_leave"] = r["pct_leave"]
    grad = r["pct_graduate"]
    if grad.isna().any():
        grad = grad.fillna(grad.groupby(r["region_label"]).transform("mean"))
    feats["a_grad"] = grad
    feats["a_turnout"] = _logit(r["valid_votes_2024"] / r["electorate_2024"])
    stats = {}
    for c in [c for c in feats.columns if c.startswith("a_")]:
        mu, sd = feats.loc[gb.index, c].mean(), feats.loc[gb.index, c].std()
        feats[c] = (feats[c] - mu) / (sd if sd > 0 else 1.0)
        stats[c] = (float(mu), float(sd))
    # Incumbency: party won the seat in 2024 (unstandardised 0/1). Lets the
    # model learn that support is stickier where a party holds the seat
    # (incumbency, tactical squeeze), which uniform transitions understate.
    winner = r[[f"{p}_2024" for p in VOTE_PARTIES]].idxmax(axis=1).str.replace("_2024", "", regex=False)
    for p in VOTE_PARTIES:
        feats[f"h_{p}"] = (winner == p).astype(float)
    feats["region"] = r["region_label"]
    return feats


def _area_cols(party: str) -> list[str]:
    if party == "turnout":
        return ["a_turnout", "a_leave", "a_grad"]
    cols = [f"a_{party}", f"h_{party}"] + [f"a_{q}" for q in AREA_RIVALS if q != party]
    return cols + ["a_leave", "a_grad"]


# ---------------------------------------------------------------------------
# Design matrices (shared by fit and predict)
# ---------------------------------------------------------------------------

def _fixed_design(df: pd.DataFrame, party: str, use_past: bool = True) -> tuple[np.ndarray, list[str]]:
    cols, names = [np.ones(len(df))], ["intercept"]
    for a in AGE_LEVELS:
        if a != AGE_REF:
            cols.append((df["age_band"] == a).to_numpy(float)); names.append(f"age_{a}")
    cols.append((df["sex"] == "female").to_numpy(float)); names.append("female")
    cols.append((df["education"] == "degree").to_numpy(float)); names.append("degree")
    cols.append((df["ethnicity"] == "other").to_numpy(float)); names.append("ethnic_other")
    if use_past:
        for pv in PAST_LEVELS:
            if pv != PAST_REF:
                cols.append((df["past"] == pv).to_numpy(float)); names.append(f"past_{pv}")
    if party not in NATION_ONLY:
        cols.append((df["region"] == "scotland").to_numpy(float)); names.append("scotland")
        cols.append((df["region"] == "wales").to_numpy(float)); names.append("wales")
    for c in _area_cols(party):
        cols.append(df[c].to_numpy(float)); names.append(c)
    return np.column_stack(cols), names


def _re_design(df: pd.DataFrame, regions: list[str], seats: list[str]):
    r_idx = {r: i for i, r in enumerate(regions)}
    s_idx = {s: i for i, s in enumerate(seats)}
    n = len(df)
    ri = df["region"].map(r_idx).to_numpy()
    si = df["pcon_code"].map(s_idx).to_numpy()
    rows = np.r_[np.arange(n), np.arange(n)]
    cols = np.r_[ri, len(regions) + si]
    Z = sp.csr_matrix((np.ones(2 * n), (rows, cols)), shape=(n, len(regions) + len(seats)))
    ident = np.r_[np.zeros(len(regions), int), np.ones(len(seats), int)]
    return Z, ident


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def _fit_one(df: pd.DataFrame, y: np.ndarray, party: str, use_past: bool = True) -> dict:
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    regions = sorted(df["region"].unique())
    seats = sorted(df["pcon_code"].unique())
    X, names = _fixed_design(df, party, use_past)
    Z, ident = _re_design(df, regions, seats)
    model = BinomialBayesMixedGLM(y, X, Z, ident,
                                  vcp_p=1.0, fe_p=2.0, fep_names=names,
                                  vcp_names=["region", "seat"])
    res = model.fit_vb()
    re_mean = np.asarray(res.vc_mean)
    out = {
        "party": party,
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "fixed": dict(zip(names, map(float, res.fe_mean))),
        "re_sd": {"region": float(np.exp(res.vcp_mean[0])), "seat": float(np.exp(res.vcp_mean[1]))},
        "region_re": dict(zip(regions, map(float, re_mean[:len(regions)]))),
        "seat_re": dict(zip(seats, map(float, re_mean[len(regions):]))),
    }
    logger.info("  %-8s n=%5d pos=%5d  sd(region)=%.2f sd(seat)=%.2f", party, out["n"],
                out["n_pos"], out["re_sd"]["region"], out["re_sd"]["seat"])
    return out


def _past_category(s: pd.Series) -> pd.Series:
    return s.where(s.isin(PAST_LEVELS[:-1]), "none")


def _training_frame(bes: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    df = bes.merge(feats, left_on="pcon_code", right_index=True, how="inner")
    df["past"] = _past_category(df["past_vote_2024"])
    return df.reset_index(drop=True)


def fit(outcome: str = "vote_intention", feats_override: pd.DataFrame | None = None,
        save: bool = True, use_past: bool = True) -> dict:
    """Fit all party models + turnout. ``outcome`` may be 'past_vote_2024' for validation."""
    bes = pd.read_csv(BES_PATH)
    results = pd.read_csv(RESULTS_PATH)
    feats = feats_override if feats_override is not None else area_features(results)
    df = _training_frame(bes, feats)
    voters = df[df[outcome].isin(["lab", "con", "ld", "reform", "green", "snp", "pc", "other"])]
    logger.info("Fitting MRP on %d respondents with a party choice (%s)", len(voters), outcome)

    models = {}
    for p in VOTE_PARTIES:
        sub = voters if p not in NATION_ONLY else voters[voters["region"] == NATION_ONLY[p]]
        y = (sub[outcome] == BES_CODE.get(p, p)).to_numpy(float)
        models[p] = _fit_one(sub.reset_index(drop=True), y, p, use_past)
    tdf = df[df["turnout_very_likely"].notna()].reset_index(drop=True)
    models["turnout"] = _fit_one(tdf, tdf["turnout_very_likely"].to_numpy(float), "turnout", use_past)

    payload = {"version": MODEL_VERSION, "outcome": outcome,
               "bes_wave": "W30 (May 2025)", "models": models}
    if save:
        MODEL_PATH.write_text(json.dumps(payload, indent=1))
        logger.info("Saved %s", MODEL_PATH)
    return payload


def load_model() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Run: python -m src.mrp --refit")
    return json.loads(MODEL_PATH.read_text())


# ---------------------------------------------------------------------------
# Poststratification
# ---------------------------------------------------------------------------

def _linpred(m: dict, frame: pd.DataFrame, party: str) -> np.ndarray:
    use_past = any(k.startswith("past_") for k in m["fixed"])
    X, names = _fixed_design(frame, party, use_past)
    beta = np.array([m["fixed"][n] for n in names])
    eta = X @ beta
    eta += frame["region"].map(m["region_re"]).fillna(0.0).to_numpy()
    eta += frame["pcon_code"].map(m["seat_re"]).fillna(0.0).to_numpy()
    return eta


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_turnout(eta: np.ndarray, pop: np.ndarray, seat_idx: np.ndarray,
                       target: np.ndarray, iters: int = 60) -> np.ndarray:
    """Per-seat additive logit shift so sum(pop*p)/sum(pop) hits target (bisection)."""
    n = len(target)
    lo, hi = np.full(n, -6.0), np.full(n, 6.0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        p = _expit(eta + mid[seat_idx])
        num = np.bincount(seat_idx, pop * p, n)
        den = np.bincount(seat_idx, pop, n)
        too_high = num / den > target
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    return _expit(eta + ((lo + hi) / 2)[seat_idx])


def build_frame(results: pd.DataFrame, feats: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    census = pd.read_csv(CENSUS_PATH)
    gb_codes = results.loc[results["region_label"] != "northern_ireland", "constituency_code"]
    missing = sorted(set(gb_codes) - set(census["constituency_code"]))
    if missing:
        msg = f"census_2021.csv is missing {len(missing)} GB seats: {missing[:6]}"
        if strict:
            raise RuntimeError(msg)
        logger.warning("%s — filling with regional average demographics (strict=False)", msg)
        reg = results.set_index("constituency_code")["region_label"]
        c = census.assign(region=census["constituency_code"].map(reg))
        prof = c.groupby(["region", "age", "sex", "education", "ethnicity"])["proportion"].mean().reset_index()
        adds = []
        for code in missing:
            rr = results[results["constituency_code"] == code].iloc[0]
            pr = prof[prof["region"] == rr["region_label"]].copy()
            pr["proportion"] /= pr["proportion"].sum()
            pr["population"] = pr["proportion"] * rr["electorate_2024"]
            pr["constituency_code"] = code
            pr["constituency_name"] = rr["constituency_name"]
            adds.append(pr.drop(columns="region"))
        census = pd.concat([census] + adds, ignore_index=True)
    fr = census.rename(columns={"constituency_code": "pcon_code", "age": "age_band"})
    fr = fr[fr["pcon_code"].isin(gb_codes)]
    fr = _add_past_vote(fr, results)
    fr = fr.merge(feats, left_on="pcon_code", right_index=True, how="left")
    return fr.reset_index(drop=True)


def _bes_seeds() -> dict[str, np.ndarray]:
    """Weighted BES joint of (40 demographic cells x 9 past-vote levels) per nation."""
    bes = pd.read_csv(BES_PATH)
    res = pd.read_csv(RESULTS_PATH).set_index("constituency_code")["region_label"]
    bes["nation"] = bes["pcon_code"].map(res).map(
        lambda r: r if r in ("scotland", "wales") else "england")
    bes["past"] = _past_category(bes["past_vote_2024"])
    bes["cell"] = _cell_index(bes)
    seeds = {}
    for nat, g in bes.groupby("nation"):
        m = np.full((40, len(PAST_LEVELS)), 0.5)
        np.add.at(m, (g["cell"].to_numpy(), g["past"].map(PAST_LEVELS.index).to_numpy()),
                  g["weight"].fillna(1.0).to_numpy())
        seeds[nat] = m
    return seeds


def _cell_index(df: pd.DataFrame) -> np.ndarray:
    a = df["age_band"].map(AGE_LEVELS.index).to_numpy()
    s = df["sex"].map(SEX_LEVELS.index).to_numpy()
    e = df["education"].map(EDU_LEVELS.index).to_numpy()
    t = df["ethnicity"].map(ETH_LEVELS.index).to_numpy()
    return ((a * 2 + s) * 2 + e) * 2 + t


def _add_past_vote(fr: pd.DataFrame, results: pd.DataFrame, iters: int = 100) -> pd.DataFrame:
    """
    Expand each seat's 40 demographic cells by recalled 2024 vote (9 levels).
    Per seat, IPF rakes a BES-derived seed (nation-specific joint of
    demographics x past vote) to two margins: the census demographic counts
    and the seat's actual 2024 result (valid votes x party shares; "none" =
    adults - valid votes).
    """
    seeds = _bes_seeds()
    fr = fr.copy()
    fr["cell"] = _cell_index(fr)
    seats = sorted(fr["pcon_code"].unique())
    n, k = len(seats), len(PAST_LEVELS)
    R = np.zeros((n, 40))
    s_idx = {c: i for i, c in enumerate(seats)}
    np.add.at(R, (fr["pcon_code"].map(s_idx).to_numpy(), fr["cell"].to_numpy()),
              fr["population"].to_numpy(float))
    res = results.set_index("constituency_code").loc[seats]
    A = R.sum(1)
    V = np.minimum(res["valid_votes_2024"].to_numpy(float), 0.95 * A)
    C = np.zeros((n, k))
    for j, pv in enumerate(PAST_LEVELS[:-1]):
        C[:, j] = V * res[PAST_RESULT_COL[pv]].to_numpy(float)
    C[:, -1] = A - V
    nation = res["region_label"].map(lambda r: r if r in ("scotland", "wales") else "england")
    X = np.stack([seeds[nat] for nat in nation])
    X = np.where(C[:, None, :] > 0, X, 0.0)
    for _ in range(iters):
        X *= (R / np.maximum(X.sum(2), 1e-12))[:, :, None]
        X *= (C / np.maximum(X.sum(1), 1e-12))[:, None, :]
    base = fr.drop_duplicates(["pcon_code", "cell"]).set_index(["pcon_code", "cell"])
    si, ci, pj = np.nonzero(X > 1e-9)
    out = pd.DataFrame({"pcon_code": np.array(seats)[si], "cell": ci,
                        "past": np.array(PAST_LEVELS)[pj], "population": X[si, ci, pj]})
    demo = base[["age_band", "sex", "education", "ethnicity", "constituency_name"]].reset_index()
    out = out.merge(demo, on=["pcon_code", "cell"], how="left")
    return out.drop(columns="cell")


def poststratify(model: dict | None = None, strict: bool = True, save: bool = True,
                 feats: pd.DataFrame | None = None) -> pd.DataFrame:
    model = model or load_model()
    results = pd.read_csv(RESULTS_PATH)
    feats = area_features(results) if feats is None else feats
    fr = build_frame(results, feats, strict=strict)

    seats = sorted(fr["pcon_code"].unique())
    s_idx = {s: i for i, s in enumerate(seats)}
    seat_idx = fr["pcon_code"].map(s_idx).to_numpy()
    pop = fr["population"].to_numpy(float)
    res_i = results.set_index("constituency_code").loc[seats]

    # Turnout: target = 2024 valid votes / adult population in the frame
    adult = np.bincount(seat_idx, pop, len(seats))
    target = np.clip(res_i["valid_votes_2024"].to_numpy() / adult, 0.25, 0.92)
    p_turn = _calibrate_turnout(_linpred(model["models"]["turnout"], fr, "turnout"),
                                pop, seat_idx, target)

    # Party probabilities, normalised across parties within each cell
    P = np.zeros((len(fr), len(VOTE_PARTIES)))
    for j, p in enumerate(VOTE_PARTIES):
        pj = _expit(_linpred(model["models"][p], fr, p))
        if p in NATION_ONLY:
            pj = np.where(fr["region"].to_numpy() == NATION_ONLY[p], pj, 0.0)
        P[:, j] = pj
    P /= P.sum(axis=1, keepdims=True)

    w = pop * p_turn
    shares = np.column_stack([np.bincount(seat_idx, w * P[:, j], len(seats)) for j in range(P.shape[1])])
    votes = np.bincount(seat_idx, w, len(seats))
    shares /= votes[:, None]

    out = pd.DataFrame(shares, columns=VOTE_PARTIES)
    out.insert(0, "constituency_code", seats)
    out.insert(1, "constituency_name", res_i["constituency_name"].to_numpy())
    out.insert(2, "region_label", res_i["region_label"].to_numpy())
    out["turnout_adults"] = votes / adult
    out["exp_votes"] = votes
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out.to_parquet(MRP_SHARES_PATH, index=False)
        logger.info("Saved MRP baseline shares for %d seats", len(out))
    return out


def load_mrp_shares() -> pd.DataFrame:
    return pd.read_parquet(MRP_SHARES_PATH)


# ---------------------------------------------------------------------------
# Validation: recover 2024 constituency results without seeing them
# ---------------------------------------------------------------------------

def validate_2024(strict: bool = True) -> pd.DataFrame:
    """
    Leakage-free check of the MRP machinery. Refit every model on RECALLED
    2024 vote with the 2024-result area terms AND the past-vote predictors
    removed (only Leave %, graduate %, nation, demographics, random effects),
    poststratify (the frame's past-vote dimension then sums out), calibrate
    to the actual 2024 GB shares, and compare to the actual 2024 seat results.
    This tests the regression + random effects + census frame, i.e. how well
    the model locates support it has not been told about.
    """
    from src.seat_projector import calibrate_logshift

    results = pd.read_csv(RESULTS_PATH)
    feats = area_features(results)
    blind = feats.copy()
    for p in VOTE_PARTIES:
        blind[f"a_{p}"] = 0.0  # remove 2024-result information
        blind[f"h_{p}"] = 0.0
    # Past vote must be dropped as a predictor: the outcome IS past vote.
    model = fit(outcome="past_vote_2024", feats_override=blind, save=False, use_past=False)

    sh = poststratify(model, strict=strict, save=False, feats=blind)

    res = results.set_index("constituency_code").loc[sh["constituency_code"]]
    actual = res[[f"{p}_2024" for p in VOTE_PARTIES]].to_numpy()
    w = res["valid_votes_2024"].to_numpy(float)
    target = (actual * w[:, None]).sum(0) / w.sum()
    pred = calibrate_logshift(np.log(np.clip(sh[VOTE_PARTIES].to_numpy(), 1e-9, 1)), target, w)
    rows = []
    for j, p in enumerate(VOTE_PARTIES):
        a, b = actual[:, j], pred[:, j]
        mask = a > 0 if p not in NATION_ONLY else res["region_label"].eq(NATION_ONLY[p]).to_numpy()
        rows.append({"party": p, "corr": np.corrcoef(a[mask], b[mask])[0, 1],
                     "mae_pp": np.mean(np.abs(a[mask] - b[mask])) * 100})
    win_acc = np.mean(actual.argmax(1) == pred.argmax(1))
    df = pd.DataFrame(rows)
    logger.info("Blind 2024 validation — winner accuracy %.1f%%\n%s", 100 * win_acc,
                df.round(3).to_string(index=False))
    df.attrs["winner_accuracy"] = win_acc
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--lenient", action="store_true", help="allow missing census seats")
    a = ap.parse_args()
    if a.validate:
        validate_2024(strict=not a.lenient)
    else:
        if a.refit or not MODEL_PATH.exists():
            fit()
        sh = poststratify(strict=not a.lenient)
        print(sh[["constituency_name"] + VOTE_PARTIES].head(10).round(3).to_string(index=False))
