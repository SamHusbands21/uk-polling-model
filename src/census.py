"""
census.py
---------
Builds the MRP poststratification frame: adults (18+) in every GB 2024
Westminster constituency, cross-classified by

  age (18-24, 25-34, 35-49, 50-64, 65+) x sex x degree x ethnicity
  (white_british / other)  ->  40 cells per seat, 632 seats.

England & Wales (575 seats)
  Census 2021, ONS custom-dataset API, area type ``p19wpc`` (the 2024
  "post-2019" constituencies). For each seat the three 3-way tables
  age x sex x qualification, age x qualification x ethnicity and
  age x sex x ethnicity are fetched and IPF recovers the 4-way joint (only
  the 4-way interaction is unobserved; ONS disclosure control refuses the
  4-way table itself for many seats). Degree = "Level 4 qualifications or
  above".

Scotland (57 seats)
  Scotland's Census 2022 (NRS) tables at "UK Parliamentary Constituency
  2024", from the UK Data Service:
    UV102b  age (20 bands) x sex
    UV501b  highest qualification x age (5 bands, 16+)
    UV201   ethnic group (all ages)
  IPF rakes a seed (the England & Wales national 40-cell joint, which
  carries realistic age x education x ethnicity interactions) to each seat's
  age x sex, age x degree and ethnicity margins. Degree = "Degree level
  qualifications or above". The ethnicity margin is all-ages; it is adjusted
  to adults with the E&W adult/all-ages ratio for the non-White-British share.

The previous version allocated LA-level marginals to seats by ward count,
assumed the four variables were independent, used all-ages sex/ethnicity
margins, dropped ages 49 and 64, missed 14 English seats, and gave every
Scottish seat identical synthetic demographics.

Output: data/census_2021.csv
  constituency_code, constituency_name, age, sex, education, ethnicity,
  population, proportion
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
EW_CACHE = RAW_DIR / "census_ew_p19wpc"
SCOT_DIR = RAW_DIR / "scotland_census"
OUT_CSV = DATA_DIR / "census_2021.csv"
RESULTS_PATH = DATA_DIR / "results_2024.csv"

ONS_API = "https://api.beta.ons.gov.uk/v1/population-types/UR/census-observations"

AGE_LEVELS = ["18-24", "25-34", "35-49", "50-64", "65+"]
SEX_LEVELS = ["male", "female"]
EDU_LEVELS = ["degree", "no_degree"]
ETH_LEVELS = ["white_british", "other"]

# resident_age_23a option ids -> band (ids 1-7 are under 18)
EW_AGE = {8: "18-24", 9: "18-24", 10: "25-34", 11: "25-34", 12: "35-49", 13: "35-49",
          14: "35-49", 15: "50-64", 16: "50-64", 17: "50-64", 18: "65+", 19: "65+",
          20: "65+", 21: "65+", 22: "65+", 23: "65+"}
EW_DEGREE_LABEL = "Level 4 qualifications or above"
EW_WB_LABEL = "White: English, Welsh, Scottish, Northern Irish or British"

SCOT_FILES = {
    "age_sex": "census_2022_UV102b_age_in_20_group_by_sex_United_Kingdom_Parliamentary_Constituency_2024.csv",
    "qual_age": "Census_2022_UV501B_Highest_level_of_qualification_by_age_5groups_United_Kingdom_Parliamentary_Constituency_2024.csv",
    "eth": "census_2022_UV201_ethnic_group_UK_parliamentary_constituency_2024.csv",
}
SCOT_URL = "https://ukds-ckan.s3.eu-west-1.amazonaws.com/2022/NRS/{table}/{file}"
SCOT_TABLE = {"age_sex": "UV102b", "qual_age": "UV501b", "eth": "UV201"}
SCOT_AGE = {"18 - 19": "18-24", "20 - 24": "18-24", "25 - 29": "25-34", "30 - 34": "25-34",
            "35 - 39": "35-49", "40 - 44": "35-49", "45 - 49": "35-49", "50 - 54": "50-64",
            "55 - 59": "50-64", "60 - 64": "50-64", "65 - 69": "65+", "70 - 74": "65+",
            "75 - 79": "65+", "80 - 84": "65+", "85 and over": "65+"}
SCOT_QUAL_AGE = {"16 to 24": "18-24", "25 to 34": "25-34", "35 to 49": "35-49",
                 "50 to 64": "50-64", "65 and over": "65+"}


# ---------------------------------------------------------------------------
# England & Wales
# ---------------------------------------------------------------------------

EW_TABLES = {
    "asq": "resident_age_23a,sex,highest_qualification_7a",
    "aqe": "resident_age_23a,highest_qualification_7a,ethnic_group_tb_8a",
    "ase": "resident_age_23a,sex,ethnic_group_tb_8a",
    # 2-way fallbacks, used only when a seat's 3-way table is blocked
    "as": "resident_age_23a,sex",
    "aq": "resident_age_23a,highest_qualification_7a",
    "ae": "resident_age_23a,ethnic_group_tb_8a",
    "qe": "highest_qualification_7a,ethnic_group_tb_8a",
}
THREE_WAY = {"asq": ["age", "sex", "education"], "aqe": ["age", "education", "ethnicity"],
             "ase": ["age", "sex", "ethnicity"]}
FALLBACK = {"asq": ["as", "aq"], "aqe": ["aq", "ae", "qe"], "ase": ["as", "ae"]}
TWO_WAY = {"as": ["age", "sex"], "aq": ["age", "education"], "ae": ["age", "ethnicity"],
           "qe": ["education", "ethnicity"]}
AXIS = {"age": 0, "sex": 1, "education": 2, "ethnicity": 3}
DIM_FIELD = {"resident_age_23a": "age", "sex": "sex", "highest_qualification_7a": "qual",
             "ethnic_group_tb_8a": "eth"}


def _fetch_ew_table(code: str, key: str) -> list[dict] | None:
    """One 3-way table for one seat. (The 4-way table is refused by ONS
    disclosure control for many seats; all 3-way tables are always allowed.)"""
    path = EW_CACHE / f"{code}_{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(10):
        try:
            r = requests.get(ONS_API, params={"area-type": f"p19wpc,{code}",
                                              "dimensions": EW_TABLES[key]}, timeout=120)
            if r.status_code == 400:  # blocked by disclosure control
                EW_CACHE.mkdir(parents=True, exist_ok=True)
                path.write_text("null")
                return None
            r.raise_for_status()
            rows = []
            for o in r.json()["observations"]:
                row = {"n": o["observation"]}
                for d in o["dimensions"][1:]:
                    f = DIM_FIELD[d["dimension_id"]]
                    row[f] = int(d["option_id"]) if f == "age" else d["option"]
                rows.append(row)
            EW_CACHE.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows))
            return rows
        except Exception as exc:
            logger.warning("ONS API %s/%s attempt %d failed: %s", code, key, attempt + 1, exc)
            time.sleep(min(10 * (attempt + 1), 60))
    raise RuntimeError(f"Could not fetch census table {key} for {code}")


def _recode(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    if "age" in d:
        d = d[d["age"].isin(EW_AGE)].copy()
        d["age"] = d["age"].map(EW_AGE)
    else:  # qual x eth tables: drop under-16 "Does not apply" rows
        d = d[(d.get("qual", "") != "Does not apply") & (d.get("eth", "") != "Does not apply")]
    if "sex" in d:
        d["sex"] = d["sex"].str.lower()
    if "qual" in d:
        d = d[d["qual"] != "Does not apply"]
        d["education"] = np.where(d["qual"].str.startswith(EW_DEGREE_LABEL), "degree", "no_degree")
    if "eth" in d:
        d = d[d["eth"] != "Does not apply"]
        d["ethnicity"] = np.where(d["eth"] == EW_WB_LABEL, "white_british", "other")
    return d


def _array(d: pd.DataFrame, dims: list[str]) -> np.ndarray:
    levels = {"age": AGE_LEVELS, "sex": SEX_LEVELS, "education": EDU_LEVELS, "ethnicity": ETH_LEVELS}
    g = d.groupby(dims)["n"].sum()
    idx = pd.MultiIndex.from_product([levels[x] for x in dims])
    return g.reindex(idx, fill_value=0).to_numpy(float).reshape([len(levels[x]) for x in dims])


EW_BLOCKED: dict[str, list[str]] = {}


def _ew_seat_joint(code: str) -> np.ndarray:
    margins = []
    for key, dims in THREE_WAY.items():
        rows = _fetch_ew_table(code, key)
        if rows is not None:
            margins.append((dims, _array(_recode(pd.DataFrame(rows)), dims)))
            continue
        EW_BLOCKED.setdefault(code, []).append(key)
        for fk in FALLBACK[key]:
            frows = _fetch_ew_table(code, fk)
            if frows is None:
                raise RuntimeError(f"{code}: 3-way {key} and 2-way {fk} both blocked")
            margins.append((TWO_WAY[fk], _array(_recode(pd.DataFrame(frows)), TWO_WAY[fk])))
    # the qual x eth table covers 16+, everything else 18+: anchor totals to
    # the first age-based margin (independent perturbation also differs)
    tot = next(m.sum() for dims, m in margins if "age" in dims)
    spec = [(tuple(AXIS[d] for d in dims), m * (tot / m.sum())) for dims, m in margins]
    return _ipf(np.ones((5, 2, 2, 2)), spec)


def build_ew(codes: list[str]) -> pd.DataFrame:
    jobs = [(c, k) for c in codes for k in THREE_WAY]
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(lambda ck: _fetch_ew_table(*ck), jobs))
    rows = []
    for code in codes:
        x = _ew_seat_joint(code)
        for i, ag in enumerate(AGE_LEVELS):
            for j, sx in enumerate(SEX_LEVELS):
                for k, ed in enumerate(EDU_LEVELS):
                    for l, et in enumerate(ETH_LEVELS):
                        rows.append({"constituency_code": code, "age": ag, "sex": sx,
                                     "education": ed, "ethnicity": et, "population": x[i, j, k, l]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scotland
# ---------------------------------------------------------------------------

def _scot_csv(key: str) -> pd.DataFrame:
    path = SCOT_DIR / SCOT_FILES[key]
    if not path.exists():
        SCOT_DIR.mkdir(parents=True, exist_ok=True)
        url = SCOT_URL.format(table=SCOT_TABLE[key], file=SCOT_FILES[key])
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    df = pd.read_csv(path, skiprows=10, encoding="utf-8-sig")
    df = df.dropna(subset=[df.columns[1]])
    df = df[df.iloc[:, 0] == "Individuals"]
    return df


def _ipf(seed: np.ndarray, margins: list[tuple[tuple[int, ...], np.ndarray]],
         iters: int = 500, tol: float = 1e-8) -> np.ndarray:
    """IPF over arbitrary-dimension margins: list of (axes_kept, target)."""
    x = seed.astype(float).copy()
    for _ in range(iters):
        prev = x.copy()
        for axes, target in margins:
            other = tuple(i for i in range(x.ndim) if i not in axes)
            cur = x.sum(axis=other, keepdims=True)
            t = target.reshape([x.shape[i] if i in axes else 1 for i in range(x.ndim)])
            with np.errstate(divide="ignore", invalid="ignore"):
                x = x * np.where(cur > 0, t / cur, 0.0)
        if np.max(np.abs(x - prev)) < tol * max(x.sum(), 1):
            break
    return x


def build_scotland(results: pd.DataFrame, ew: pd.DataFrame) -> pd.DataFrame:
    scot = results[results["region_label"] == "scotland"]
    name_to_code = dict(zip(scot["constituency_name"], scot["constituency_code"]))

    a = _scot_csv("age_sex")
    a.columns = ["c", "seat", "age", "sex", "n"] + list(a.columns[5:])
    a = a[a["age"].isin(SCOT_AGE) & a["sex"].isin(["Male", "Female"])]
    a["age"] = a["age"].map(SCOT_AGE)
    a["sex"] = a["sex"].str.lower()
    age_sex = a.groupby(["seat", "age", "sex"])["n"].sum()

    q = _scot_csv("qual_age")
    q.columns = ["c", "seat", "age", "qual", "n"] + list(q.columns[5:])
    q = q[q["age"].isin(SCOT_QUAL_AGE)]
    q["age"] = q["age"].map(SCOT_QUAL_AGE)
    tot = q[q["qual"] == "All people aged 16 and over"].set_index(["seat", "age"])["n"]
    deg = q[q["qual"] == "Degree level qualifications or above"].set_index(["seat", "age"])["n"]
    deg_share = (deg / tot).fillna(0)

    e = _scot_csv("eth")
    e.columns = ["c", "seat", "eth", "n"] + list(e.columns[4:])
    e = e.set_index(["seat", "eth"])["n"]
    wb_all = (e.xs("White: White Scottish", level="eth") + e.xs("White: Other White British", level="eth")) \
        / e.xs("All People", level="eth")

    # Adult adjustment for the all-ages ethnicity margin, from E&W
    ew_adult_other = ew.loc[ew["ethnicity"] == "other", "population"].sum() / ew["population"].sum()
    ew_all_other = _ew_all_ages_other_share()
    adj = ew_adult_other / ew_all_other

    seed = (ew.groupby(["age", "sex", "education", "ethnicity"])["population"].sum()
            .reindex(pd.MultiIndex.from_product([AGE_LEVELS, SEX_LEVELS, EDU_LEVELS, ETH_LEVELS]))
            .to_numpy().reshape(5, 2, 2, 2))

    rows = []
    unmatched = sorted(set(age_sex.index.get_level_values(0)) - set(name_to_code))
    if unmatched:
        raise ValueError(f"Scottish census seats not matched to results names: {unmatched}")
    for seat, code in name_to_code.items():
        m_as = np.array([[age_sex.get((seat, ag, sx), 0) for sx in SEX_LEVELS] for ag in AGE_LEVELS], float)
        n_age = m_as.sum(1)
        ds = np.array([deg_share.get((seat, ag), 0) for ag in AGE_LEVELS])
        m_ae = np.column_stack([n_age * ds, n_age * (1 - ds)])
        other = min((1 - wb_all[seat]) * adj, 0.99)
        m_eth = m_as.sum() * np.array([1 - other, other])
        x = _ipf(seed, [((0, 1), m_as), ((0, 2), m_ae), ((3,), m_eth)])
        for i, ag in enumerate(AGE_LEVELS):
            for j, sx in enumerate(SEX_LEVELS):
                for k, ed in enumerate(EDU_LEVELS):
                    for l, et in enumerate(ETH_LEVELS):
                        rows.append({"constituency_code": code, "age": ag, "sex": sx,
                                     "education": ed, "ethnicity": et, "population": x[i, j, k, l]})
    return pd.DataFrame(rows)


def _ew_all_ages_other_share() -> float:
    """All-ages non-White-British share in E&W, from the cached per-seat files."""
    num = den = 0.0
    for path in EW_CACHE.glob("*_ase.json"):
        raw = json.loads(path.read_text())
        if raw is None:
            continue
        d = pd.DataFrame(raw)
        d = d[d["eth"] != "Does not apply"]
        den += d["n"].sum()
        num += d.loc[d["eth"] != EW_WB_LABEL, "n"].sum()
    return num / den


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_census(force: bool = False) -> pd.DataFrame:
    if OUT_CSV.exists() and not force:
        logger.info("%s exists — skipping (use --force)", OUT_CSV)
        return pd.read_csv(OUT_CSV)
    results = pd.read_csv(RESULTS_PATH)
    ew_codes = results.loc[results["constituency_code"].str.match(r"^[EW]"), "constituency_code"].tolist()
    logger.info("Fetching Census 2021 4-way joint for %d E&W seats …", len(ew_codes))
    ew = build_ew(ew_codes)
    logger.info("Building Scotland frame (Census 2022, NRS) …")
    sc = build_scotland(results, ew)
    df = pd.concat([ew, sc], ignore_index=True)
    df = df.merge(results[["constituency_code", "constituency_name"]], on="constituency_code")
    df["proportion"] = df["population"] / df.groupby("constituency_code")["population"].transform("sum")
    validate(df, results)
    df = df[["constituency_code", "constituency_name", "age", "sex", "education", "ethnicity",
             "population", "proportion"]]
    df.to_csv(OUT_CSV, index=False)
    logger.info("Saved %s (%d seats x 40 cells)", OUT_CSV, df["constituency_code"].nunique())
    return df


def validate(df: pd.DataFrame, results: pd.DataFrame) -> None:
    gb = results.loc[results["region_label"] != "northern_ireland"]
    missing = set(gb["constituency_code"]) - set(df["constituency_code"])
    if missing:
        raise ValueError(f"Census frame missing {len(missing)} GB seats: {sorted(missing)[:10]}")
    cells = df.groupby("constituency_code").size()
    if (cells != 40).any():
        raise ValueError(f"Seats without 40 cells: {cells[cells != 40].index.tolist()[:10]}")
    pop = df.groupby("constituency_code")["population"].sum()
    ratio = pop / gb.set_index("constituency_code")["electorate_2024"]
    if (pop <= 0).any() or not ratio.between(0.6, 2.0).all():
        raise ValueError(f"Implausible adult population / electorate ratios:\n{ratio[~ratio.between(0.6, 2.0)]}")
    logger.info("Adult population / electorate: median %.2f, range %.2f-%.2f",
                ratio.median(), ratio.min(), ratio.max())


def load() -> pd.DataFrame:
    return pd.read_csv(OUT_CSV)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    build_census(force=ap.parse_args().force)
