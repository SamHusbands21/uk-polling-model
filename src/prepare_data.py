"""
prepare_data.py
---------------
Builds the two structural inputs:

  data/bes_2024.csv      BES Internet Panel Wave 30 (fielded 2-22 May 2025)
  data/results_2024.csv  2024 GE results by 2024 constituency + area features

BES variables (BES2024_W30_Panel_v30.1.dta, combined W1-30 panel):
  wt_new_W30             W30 weight (defines the W30 sample)
  new_pcon_codeW30       2024-boundary constituency (NOT pcon_codeW30, which
                         is the 2010-2019 boundary code; the pre-Nov-2026
                         version used that and matched ~10% of respondents)
  ageW30                 age at W30 (NOT ``Age``, which is indexed to 2014)
  gender, p_edlevelW30, p_ethnicityW30
  generalElectionVoteW30 vote intention, May 2025
  p_past_vote_2024       recalled 2024 vote (profile variable)
  turnoutUKGeneralW30    likelihood to vote (5-point)

Reading the 3.5 GB .dta takes ~30s; the needed columns are cached to
data/raw/bes_w30_extract.parquet.

Usage:
  python -m src.prepare_data [--force]
"""

from __future__ import annotations

import argparse
import io
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

BES_DTA = DATA_DIR / "BES2024_W30_Panel_v30.1.dta"
BES_EXTRACT = RAW_DIR / "bes_w30_extract.parquet"
BES_OUT = DATA_DIR / "bes_2024.csv"

HOC_XLS = DATA_DIR / "HoC-GE2024-results-by-constituency.xlsx"
RESULTS_OUT = DATA_DIR / "results_2024.csv"
CENSUS_PATH = DATA_DIR / "census_2021.csv"
WARD_LOOKUP_PATH = RAW_DIR / "ward_pcon24_lookup.csv"

EU_REF_URL = ("https://www.electoralcommission.org.uk/sites/default/files/2019-07/"
              "EU-referendum-result-data.csv")
EU_REF_RAW = RAW_DIR / "eu_ref_lca.csv"

BES_COLUMNS = [
    "id", "starttimeW30", "wt_new_W30", "gorW30", "new_pcon_codeW30", "ageW30",
    "gender", "p_edlevelW30", "p_ethnicityW30", "generalElectionVoteW30",
    "p_past_vote_2024", "turnoutUKGeneralW30", "euRefVoteW9",
]

# Exact label -> code. Unlisted labels raise, so a new BES coding can't
# silently become "other".
VOTE_LABELS = {
    "Labour": "lab",
    "Conservative": "con",
    "Liberal Democrat": "ld",
    "Brexit Party/Reform UK": "reform",
    "Reform UK": "reform",
    "Green Party": "green",
    "Scottish National Party (SNP)": "snp",
    "Plaid Cymru": "pc",
    "Other": "other",
    "An independent candidate": "other",
    "United Kingdom Independence Party (UKIP)": "other",
    "Don't know": "dk",
    "I would/did not vote": "nonvote",
}

TURNOUT_VERY_LIKELY = "Very likely that I would vote"

# 2016 referendum counting areas -> 2024 local authority (reorganisations
# 2019-2023 and Scottish council code changes). Votes are summed into the
# successor. Without this 49 GB seats got pct_leave = 0.
LCA_SUCCESSOR = {
    # Buckinghamshire (2020)
    "E07000004": "E06000060", "E07000005": "E06000060",
    "E07000006": "E06000060", "E07000007": "E06000060",
    # Bournemouth, Christchurch & Poole / Dorset (2019)
    "E06000028": "E06000058", "E06000029": "E06000058", "E07000048": "E06000058",
    "E07000049": "E06000059", "E07000050": "E06000059", "E07000051": "E06000059",
    "E07000052": "E06000059", "E07000053": "E06000059",
    # North Yorkshire (2023)
    "E07000163": "E06000065", "E07000164": "E06000065", "E07000165": "E06000065",
    "E07000166": "E06000065", "E07000167": "E06000065", "E07000168": "E06000065",
    "E07000169": "E06000065",
    # Cumbria (2023)
    "E07000026": "E06000063", "E07000028": "E06000063", "E07000029": "E06000063",
    "E07000027": "E06000064", "E07000030": "E06000064", "E07000031": "E06000064",
    # Somerset (2023)
    "E07000187": "E06000066", "E07000188": "E06000066", "E07000189": "E06000066",
    "E07000190": "E06000066", "E07000191": "E06000066",
    # Northamptonshire (2021)
    "E07000150": "E06000061", "E07000152": "E06000061",
    "E07000153": "E06000061", "E07000156": "E06000061",
    "E07000151": "E06000062", "E07000154": "E06000062", "E07000155": "E06000062",
    # Suffolk (2019)
    "E07000205": "E07000244", "E07000206": "E07000244",
    "E07000201": "E07000245", "E07000204": "E07000245",
    # Scottish council code changes (2018-19)
    "S12000015": "S12000047", "S12000024": "S12000048",
    "S12000046": "S12000049", "S12000044": "S12000050",
}

# HoC region names -> slug used everywhere downstream
REGION_SLUG = {
    "north east": "north_east", "north west": "north_west",
    "yorkshire and the humber": "yorkshire", "east midlands": "east_midlands",
    "west midlands": "west_midlands", "east of england": "east", "london": "london",
    "south east": "south_east", "south west": "south_west",
    "scotland": "scotland", "wales": "wales", "northern ireland": "northern_ireland",
}


# ---------------------------------------------------------------------------
# BES
# ---------------------------------------------------------------------------

def _extract_bes() -> pd.DataFrame:
    if BES_EXTRACT.exists():
        return pd.read_parquet(BES_EXTRACT)
    if not BES_DTA.exists():
        raise FileNotFoundError(
            f"{BES_DTA} not found. Download the BES Internet Panel W1-30 combined "
            "file (Stata) from britishelectionstudy.com.")
    import pandas.io.stata as stata_mod
    orig = stata_mod.StataReader._read_strls

    def _patched(self):  # strl encoding quirk in the BES file
        enc = self._encoding
        self._encoding = "latin-1"
        try:
            orig(self)
        finally:
            self._encoding = enc

    stata_mod.StataReader._read_strls = _patched
    try:
        parts = []
        with pd.read_stata(BES_DTA, columns=BES_COLUMNS, iterator=True,
                           chunksize=20000, convert_categoricals=True) as rd:
            for ch in rd:
                parts.append(ch[ch["wt_new_W30"].notna()])
    finally:
        stata_mod.StataReader._read_strls = orig
    df = pd.concat(parts, ignore_index=True)
    for c in df.columns:
        if str(df[c].dtype) == "category":
            df[c] = df[c].astype(object).where(df[c].notna(), None)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(BES_EXTRACT, index=False)
    return df


def _map_vote(s: pd.Series) -> pd.Series:
    s = s.where(~s.isin(["nan", "None", ""]), None)
    unknown = set(s.dropna().unique()) - set(VOTE_LABELS)
    if unknown:
        raise ValueError(f"Unmapped BES vote labels: {sorted(unknown)}")
    return s.map(VOTE_LABELS)


def _age_band(a: float) -> str:
    if a < 25:
        return "18-24"
    if a < 35:
        return "25-34"
    if a < 50:
        return "35-49"
    if a < 65:
        return "50-64"
    return "65+"


def prepare_bes(force: bool = False) -> pd.DataFrame:
    if BES_OUT.exists() and not force:
        logger.info("%s exists — skipping (use --force)", BES_OUT)
        return pd.read_csv(BES_OUT)
    raw = _extract_bes()
    df = pd.DataFrame({"id": raw["id"]})
    df["weight"] = pd.to_numeric(raw["wt_new_W30"], errors="coerce")
    df["pcon_code"] = raw["new_pcon_codeW30"].replace({"": None, "nan": None})
    df["age"] = pd.to_numeric(raw["ageW30"], errors="coerce")
    df["age_band"] = df["age"].map(lambda a: _age_band(a) if pd.notna(a) else None)
    df["sex"] = raw["gender"].map({"Male": "male", "Female": "female"})
    edu = raw["p_edlevelW30"].replace({"nan": None})
    df["education"] = np.where(edu.isin(["Undergraduate", "Postgrad"]), "degree",
                               np.where(edu.notna(), "no_degree", None))
    eth = raw["p_ethnicityW30"].replace({"nan": None, "Prefer not to say": None})
    df["ethnicity"] = np.where(eth == "White British", "white_british",
                               np.where(eth.notna(), "other", None))
    df["vote_intention"] = _map_vote(raw["generalElectionVoteW30"])
    df["past_vote_2024"] = _map_vote(raw["p_past_vote_2024"])
    t = raw["turnoutUKGeneralW30"].replace({"nan": None})
    df["turnout_very_likely"] = np.where(t == TURNOUT_VERY_LIKELY, 1.0,
                                         np.where(t.notna(), 0.0, np.nan))
    df["fieldwork"] = pd.to_datetime(raw["starttimeW30"]).dt.date

    n0 = len(df)
    df = df[df["pcon_code"].notna() & df["pcon_code"].str.match(r"^[ESW]\d{8}$")]
    df = df.dropna(subset=["age_band", "sex", "education", "ethnicity"])
    logger.info("BES W30: %d respondents, %d with complete demographics + GB seat",
                n0, len(df))
    df.to_csv(BES_OUT, index=False)
    return df


# ---------------------------------------------------------------------------
# Area features
# ---------------------------------------------------------------------------

def _load_ward_lookup() -> pd.DataFrame:
    lk = pd.read_csv(WARD_LOOKUP_PATH, dtype=str)
    lk.columns = [re.sub(r"[^A-Za-z0-9_]", "", c) for c in lk.columns]
    for c in lk.columns:
        lk[c] = lk[c].str.strip("'\" \t").str.strip()
    return lk


def _fetch_eu_ref() -> pd.DataFrame:
    if EU_REF_RAW.exists():
        return pd.read_csv(EU_REF_RAW)
    r = requests.get(EU_REF_URL, timeout=60,
                     headers={"User-Agent": "uk-polling-model/2.0"})
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(EU_REF_RAW, index=False)
    return df


def compute_pct_leave(codes: pd.Series) -> pd.Series:
    """
    Leave share per 2024 constituency: counting-area results (mapped to 2024
    LADs via LCA_SUCCESSOR) allocated to seats in proportion to each LAD's
    wards falling in the seat. Raises if any GB seat is unmatched.
    """
    eu = _fetch_eu_ref()
    eu = eu[eu["Area_Code"].str.match(r"^[ESW]")].copy()
    eu["lad"] = eu["Area_Code"].map(lambda c: LCA_SUCCESSOR.get(c, c))
    lad = eu.groupby("lad")[["Leave", "Valid_Votes"]].sum()

    lk = _load_ward_lookup()
    wc = lk.groupby(["LAD24CD", "PCON24CD"]).size().rename("n").reset_index()
    wc["w"] = wc["n"] / wc.groupby("LAD24CD")["n"].transform("sum")
    wc = wc.merge(lad, left_on="LAD24CD", right_index=True, how="left")
    missing = wc.loc[wc["Leave"].isna() & wc["PCON24CD"].str.match(r"^[ESW]"), "LAD24CD"].unique()
    if len(missing):
        raise ValueError(f"EU referendum data missing for 2024 LADs: {list(missing)}")
    wc["leave"] = wc["Leave"] * wc["w"]
    wc["valid"] = wc["Valid_Votes"] * wc["w"]
    pc = wc.groupby("PCON24CD")[["leave", "valid"]].sum()
    out = (pc["leave"] / pc["valid"]).reindex(codes.values)
    gb = codes.str.match(r"^[ESW]").values
    if out[gb].isna().any():
        raise ValueError(f"pct_leave missing for: {list(codes[gb & out.isna().values])[:10]}")
    return pd.Series(out.values, index=codes.index)


def compute_pct_graduate(codes: pd.Series) -> pd.Series:
    """Degree share of adults from the poststratification frame."""
    if not CENSUS_PATH.exists():
        logger.warning("census_2021.csv missing — pct_graduate left NaN")
        return pd.Series(np.nan, index=codes.index)
    c = pd.read_csv(CENSUS_PATH)
    tot = c.groupby("constituency_code")["population"].sum()
    deg = c[c["education"] == "degree"].groupby("constituency_code")["population"].sum()
    return pd.Series((deg / tot).reindex(codes.values).values, index=codes.index)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def prepare_results(force: bool = False) -> pd.DataFrame:
    if RESULTS_OUT.exists() and not force:
        logger.info("%s exists — skipping (use --force)", RESULTS_OUT)
        return pd.read_csv(RESULTS_OUT)
    raw = pd.read_excel(HOC_XLS, sheet_name="Data", header=2)
    df = pd.DataFrame()
    df["constituency_code"] = raw["ONS ID"].astype(str).str.strip()
    df["constituency_name"] = raw["Constituency name"].astype(str).str.strip()
    df["electorate_2024"] = pd.to_numeric(raw["Electorate"], errors="coerce").astype(int)
    df["valid_votes_2024"] = pd.to_numeric(raw["Valid votes"], errors="coerce").astype(int)

    def region(row) -> str:
        country = str(row.get("Country name", "")).lower()
        if "scotland" in country:
            return "scotland"
        if "wales" in country:
            return "wales"
        if "northern ireland" in country:
            return "northern_ireland"
        return REGION_SLUG[str(row.get("Region name", "")).lower().strip()]

    df["region_label"] = raw.apply(region, axis=1)
    valid = df["valid_votes_2024"].astype(float)
    cols = {"lab_2024": "Lab", "con_2024": "Con", "ld_2024": "LD", "reform_2024": "RUK",
            "green_2024": "Green", "snp_2024": "SNP", "pc_2024": "PC"}
    named = 0.0
    for out, src in cols.items():
        v = pd.to_numeric(raw[src], errors="coerce").fillna(0)
        df[out] = v / valid
        named = named + v
    # Everything else (independents, Speaker, NI parties, minor parties)
    df["others_2024"] = ((valid - named) / valid).clip(lower=0)
    df["speaker_seat"] = raw.get("Result", pd.Series("", index=raw.index)).astype(str).str.contains("Spk", case=False) \
        | ((df["lab_2024"] == 0) & (df["con_2024"] == 0) & (df["region_label"] != "northern_ireland"))
    df["pct_leave"] = compute_pct_leave(df["constituency_code"])
    df["pct_graduate"] = compute_pct_graduate(df["constituency_code"])
    df.to_csv(RESULTS_OUT, index=False)
    logger.info("Saved results_2024.csv (%d seats; speaker seat: %s)", len(df),
                df.loc[df["speaker_seat"], "constituency_name"].tolist())
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                        datefmt="%H:%M:%S")
    prepare_results(force=args.force)
    prepare_bes(force=args.force)


if __name__ == "__main__":
    main()
