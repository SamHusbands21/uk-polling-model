"""
scraper.py
----------
Scrapes GB Westminster voting-intention polls from Wikipedia, archives them,
and writes the cleaned poll set to data/processed/polls.parquet.

Design notes (rewritten Nov 2026 after an audit found the old parser was
silently discarding ~80% of polls):

* Only the national voting-intention tables are parsed. They are the
  ``wikitable``s that sit directly under a 4-digit year heading ("2026",
  "2025", ...). Regional / Scottish / Welsh / battleground / seat-projection
  tables are excluded by heading, not by numeric heuristics.
* The year of every row comes from its table heading. Wikipedia omits the
  year on most rows; the old parser guessed ``today.year`` which pushed 2025
  polls into the future once the calendar rolled over. Tables are keyed by
  the year of fieldwork END, so "30 Dec - 3 Jan" under "2025" ends in 2025
  and starts in 2024.
* Shares are always percentages. The old ``val <= 1 -> val * 100`` rule
  turned every "1%" Plaid/SNP cell into 100% and the >60pp sanity filter
  then dropped the whole poll.
* Minor parties without a model of their own (e.g. Restore Britain "RB")
  are summed into ``others``.
* Every scrape is merged into ``history/polls_archive.csv`` (tracked in
  git) with a ``first_seen`` date, so as-of backfills are reproducible and
  history survives Wikipedia pruning rows.

Run as a module:  python -m src.scraper [--offline]
"""

from __future__ import annotations

import argparse
import logging
import re
from datetime import date
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WIKI_URL = (
    "https://en.wikipedia.org/wiki/"
    "Opinion_polling_for_the_next_United_Kingdom_general_election"
)

ROOT = Path(__file__).parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
HISTORY_DIR = ROOT / "history"
RAW_HTML = RAW_DIR / "wiki_polls_raw.html"
OUT_PARQUET = PROCESSED_DIR / "polls.parquet"
ARCHIVE_CSV = HISTORY_DIR / "polls_archive.csv"

ELECTION_2024 = pd.Timestamp("2024-07-04")

# Canonical internal party keys (order matters downstream)
PARTIES = ["lab", "con", "ld", "reform", "green", "snp", "pc", "others"]

# Exact (normalised) header -> internal key. Exact matching only: the old
# substring matcher could map unrelated headers onto parties.
PARTY_MAP: dict[str, str] = {
    "lab": "lab", "labour": "lab",
    "con": "con", "conservative": "con", "conservatives": "con",
    "ld": "ld", "lib dem": "ld", "lib dems": "ld", "liberal democrats": "ld",
    "ref": "reform", "reform": "reform", "reform uk": "reform", "ruk": "reform",
    "grn": "green", "green": "green", "greens": "green",
    "snp": "snp",
    "pc": "pc", "plaid": "pc", "plaid cymru": "pc",
    "oth": "others", "other": "others", "others": "others",
    # Minor parties folded into others (no BES-based model for them)
    "rb": "others", "restore britain": "others",
    "yp": "others", "your party": "others",
    "wpb": "others", "workers party": "others",
}

POLLSTER_ALIASES: dict[str, str] = {
    "findoutnow": "Find Out Now",
    "find out now": "Find Out Now",
    "lord ashcroft": "Lord Ashcroft Polls",
    "lord ashcroft polls": "Lord Ashcroft Polls",
    "we think": "WeThink",
    "wethink": "WeThink",
    "more in common": "More in Common",
    "morein common": "More in Common",
    "bmg": "BMG Research",
    "bmg research": "BMG Research",
    "yougov": "YouGov",
    "you gov": "YouGov",
    "jl partners": "JL Partners",
    "j l partners": "JL Partners",
    "j.l. partners": "JL Partners",
    "freshwater": "Freshwater Strategy",
    "freshwater strategy": "Freshwater Strategy",
    "merlin": "Merlin Strategy",
    "merlin strategy": "Merlin Strategy",
    "focal data": "Focaldata",
    "focaldata": "Focaldata",
}

# Restore Britain is summed into ``others`` for the aggregator but also kept
# separately, so the seat model can give it its own geography.
NEW_PARTY_COLS = {"rb": "rb", "restore britain": "rb"}

ARCHIVE_COLS = (
    ["poll_id", "pollster", "is_mrp", "client", "area", "fieldwork_start",
     "fieldwork_end", "sample_size"] + PARTIES + ["rb", "first_seen", "last_seen"]
)

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

# ---------------------------------------------------------------------------
# Cell helpers
# ---------------------------------------------------------------------------

def _strip_footnotes(val) -> str:
    """Remove footnote markers like [a], [1], [ 2 ], [note 2]."""
    return re.sub(r"\[[^\]]*\]", "", str(val)).strip()


def _canonical_pollster(name: str) -> str:
    """Canonical firm name. MRP mega-polls are folded into the parent firm
    (the ``is_mrp`` flag is set separately) so house effects are per firm."""
    cleaned = re.sub(r"\s+", " ", _strip_footnotes(name)).strip()
    cleaned = re.sub(r"\s*\(MRP\)\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    return POLLSTER_ALIASES.get(cleaned.lower(), cleaned)


def _is_mrp(name: str) -> bool:
    return bool(re.search(r"\(MRP\)", _strip_footnotes(name), re.IGNORECASE))


def _parse_share(raw) -> float | None:
    """Parse a vote-share cell into percentage points (0-100). Never rescales."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = _strip_footnotes(raw).replace(",", "").replace("%", "").strip()
    if s in ("", "-", "–", "—", "N/A", "n/a", "nan", "�"):
        return None
    m = re.fullmatch(r"<\s*(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1)) / 2.0
    try:
        return float(s)
    except ValueError:
        return None


def _parse_sample(raw) -> int | None:
    v = _parse_share(raw)
    if v is None or v < 100:
        return None
    return int(v)


def _month(token: str) -> int | None:
    return _MONTHS.get(token.lower()[:3])


def _parse_fieldwork(raw, table_year: int) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """
    Parse a fieldwork cell ("25-26 Nov", "14 Dec - 9 Jan", "5 Jan 2026",
    "28 Dec 2025 - 2 Jan 2026") into (start, end). ``table_year`` is the year
    of the table heading, which is the year fieldwork ended unless the cell
    says otherwise.
    """
    s = _strip_footnotes(raw)
    # Dashes of every flavour (and the replacement char some caches contain)
    # are range separators. Never delete them: "10-13 Apr" must not become
    # "1013 Apr".
    s = re.sub(r"[‐-―�\-]+", " - ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None, None

    parts = [p.strip() for p in s.split(" - ") if p.strip()]
    if not parts or len(parts) > 2:
        return None, None

    tok = r"(\d{1,2})?\s*([A-Za-z]{3,9})?\s*(\d{4})?"
    parsed = []
    for p in parts:
        m = re.fullmatch(tok, p)
        if not m or not any(m.groups()):
            return None, None
        day, mon, yr = m.groups()
        parsed.append([int(day) if day else None, _month(mon) if mon else None,
                       int(yr) if yr else None])

    end = parsed[-1]
    start = parsed[0]
    if end[1] is None:
        return None, None
    if end[0] is None:  # month-only, e.g. "Jan 2026"
        end[0] = 28
    end_year = end[2] or table_year
    if start[1] is None:
        start[1] = end[1]
    if start[0] is None:
        start[0] = 1 if len(parsed) == 1 else end[0]
    if start[2] is not None:
        start_year = start[2]
    else:
        start_year = end_year - 1 if start[1] > end[1] else end_year
    try:
        end_ts = pd.Timestamp(year=end_year, month=end[1], day=end[0])
        start_ts = pd.Timestamp(year=start_year, month=start[1], day=start[0])
    except ValueError:
        return None, None
    if start_ts > end_ts:
        start_ts = end_ts
    return start_ts, end_ts


def _normalise_col(col) -> str:
    if isinstance(col, tuple):
        meaningful = [str(c) for c in col
                      if str(c).strip() and str(c).lower() != "nan"
                      and "unnamed" not in str(c).lower()]
        # Deepest meaningful level is the party abbreviation in two-row headers
        col = meaningful[-1] if meaningful else str(col[0])
    return re.sub(r"\s+", " ", _strip_footnotes(col)).strip().lower()


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _fetch_html(offline: bool = False) -> str:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if offline:
        if not RAW_HTML.exists():
            raise FileNotFoundError(f"--offline given but {RAW_HTML} does not exist")
        logger.info("Offline: using cached HTML %s", RAW_HTML)
        return RAW_HTML.read_bytes().decode("utf-8")
    logger.info("Downloading %s", WIKI_URL)
    resp = requests.get(
        WIKI_URL,
        headers={"User-Agent": "uk-polling-model/2.0 (open-source research project)"},
        timeout=60,
    )
    resp.raise_for_status()
    html = resp.content.decode("utf-8")
    RAW_HTML.write_bytes(resp.content)
    return html


# ---------------------------------------------------------------------------
# Table parsing
# ---------------------------------------------------------------------------

def _national_tables(html: str) -> list[tuple[int, str]]:
    """Return (year, table_html) for each wikitable directly under a year heading."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    out: list[tuple[int, str]] = []
    for tbl in soup.select("table.wikitable"):
        heading = tbl.find_previous(["h2", "h3", "h4"])
        text = heading.get_text(" ", strip=True) if heading else ""
        text = re.sub(r"\[\s*edit\s*\]", "", text).strip()
        if not re.fullmatch(r"(19|20)\d{2}", text):
            continue
        out.append((int(text), str(tbl)))
    return out


def _parse_table(year: int, table_html: str) -> list[dict]:
    tbl = pd.read_html(StringIO(table_html), flavor="lxml")[0]
    tbl.columns = [_normalise_col(c) for c in tbl.columns]
    cols = list(tbl.columns)

    def find(*keys):
        return next((c for c in cols if any(k in c for k in keys)), None)

    date_col = find("date", "fieldwork", "conducted")
    pollster_col = find("pollster", "polling firm")
    client_col = find("client")
    area_col = find("area")
    n_col = find("sample")
    if date_col is None or pollster_col is None:
        return []

    party_cols = [(c, PARTY_MAP[c]) for c in cols if c in PARTY_MAP]
    if not any(k == "lab" for _, k in party_cols) or not any(k == "con" for _, k in party_cols):
        return []

    records = []
    for _, row in tbl.iterrows():
        pollster_raw = str(row.get(pollster_col, ""))
        date_raw = str(row.get(date_col, ""))
        # Event rows ("2026 local elections") span the full width, so every
        # cell holds the same text.
        if pollster_raw == date_raw:
            continue
        start, end = _parse_fieldwork(date_raw, year)
        if end is None:
            continue
        shares: dict[str, float | None] = {p: None for p in PARTIES}
        shares["rb"] = None
        for c, key in party_cols:
            v = _parse_share(row.get(c))
            if v is None:
                continue
            shares[key] = v if shares[key] is None else shares[key] + v
            if c in NEW_PARTY_COLS:
                shares[NEW_PARTY_COLS[c]] = v
        if "election" in pollster_raw.lower():  # actual results rows
            continue
        records.append({
            "pollster": _canonical_pollster(pollster_raw),
            "is_mrp": _is_mrp(pollster_raw),
            "client": _strip_footnotes(row.get(client_col, "")) if client_col else "",
            "area": _strip_footnotes(row.get(area_col, "")).upper() if area_col else "",
            "fieldwork_start": start,
            "fieldwork_end": end,
            "sample_size": _parse_sample(row.get(n_col)) if n_col else None,
            **shares,
        })
    return records


def _parse_tables(html: str) -> pd.DataFrame:
    tables = _national_tables(html)
    if not tables:
        raise ValueError("No year-headed national poll tables found on the Wikipedia page")
    frames = []
    for year, t in tables:
        recs = _parse_table(year, t)
        logger.info("Table %d: %d rows", year, len(recs))
        if recs:
            frames.append(pd.DataFrame(recs))
    if not frames:
        raise ValueError("Poll tables found but no rows parsed")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def _poll_id(df: pd.DataFrame) -> pd.Series:
    n = df["sample_size"].astype("Int64").astype(str)
    return df["pollster"] + "|" + pd.to_datetime(df["fieldwork_end"]).dt.strftime("%Y-%m-%d") + "|" + n


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pollster"] = df["pollster"].map(_canonical_pollster)
    df = df[df["fieldwork_end"] >= ELECTION_2024]
    if "area" in df.columns:
        df = df[df["area"].isin(["GB", "UK", "", "NAN"]) | df["area"].isna()]
    df = df[df["lab"].notna() & df["con"].notna()]

    shares = df[PARTIES]
    bad = (shares > 60).any(axis=1)
    if bad.any():
        logger.warning("Dropping %d rows with an implausible share > 60pp", int(bad.sum()))
    df = df[~bad]

    total = df[PARTIES].sum(axis=1, min_count=1)
    low = total < 90
    if low.any():
        logger.info("Dropping %d rows whose shares sum to < 90pp", int(low.sum()))
    df = df[~low]

    small = df["sample_size"].notna() & (df["sample_size"] < 500)
    df = df[~small]

    df["poll_id"] = _poll_id(df)
    df = df.drop_duplicates("poll_id", keep="first")
    return df.sort_values("fieldwork_end").reset_index(drop=True)


def _sanity_check(df: pd.DataFrame, today: pd.Timestamp) -> None:
    if (df["fieldwork_end"] > today + pd.Timedelta(days=1)).any():
        bad = df.loc[df["fieldwork_end"] > today, ["pollster", "fieldwork_end"]].head()
        raise ValueError(f"Polls dated in the future — date parsing is broken:\n{bad}")
    recent = (df["fieldwork_end"] >= today - pd.Timedelta(days=60)).sum()
    if recent < 30:
        raise ValueError(
            f"Only {recent} polls in the last 60 days — the scraper is probably broken "
            "or the Wikipedia page has moved."
        )


# ---------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------

def _load_archive() -> pd.DataFrame:
    if not ARCHIVE_CSV.exists():
        return pd.DataFrame(columns=ARCHIVE_COLS)
    a = pd.read_csv(ARCHIVE_CSV, parse_dates=["fieldwork_start", "fieldwork_end",
                                             "first_seen", "last_seen"])
    a["sample_size"] = a["sample_size"].astype("Int64")
    return a


def update_archive(scraped: pd.DataFrame, today: pd.Timestamp,
                   first_seen_unknown: bool = False) -> pd.DataFrame:
    """
    Merge a fresh scrape into the archive. Values are refreshed from the
    latest scrape (Wikipedia corrections win); ``first_seen`` is preserved.
    Rows no longer on the page are kept with their old ``last_seen``.
    """
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    arch = _load_archive()
    new = scraped.copy()
    new["sample_size"] = new["sample_size"].astype("Int64")
    new["last_seen"] = today
    prior_first = dict(zip(arch["poll_id"], pd.to_datetime(arch["first_seen"]))) if len(arch) else {}
    is_new = ~new["poll_id"].isin(prior_first.keys())
    # Keep the archived first_seen (possibly unknown/NaT for polls that were
    # already on the page when the archive was created). Only polls seen for
    # the first time in this scrape get today's date.
    new["first_seen"] = pd.to_datetime(pd.Series([prior_first.get(i, pd.NaT) for i in new["poll_id"]],
                                                 index=new.index, dtype="object"))
    if not first_seen_unknown:
        new.loc[is_new, "first_seen"] = today
    kept = arch[~arch["poll_id"].isin(new["poll_id"])]
    merged = pd.concat([kept, new[ARCHIVE_COLS]], ignore_index=True)
    merged = merged.sort_values(["fieldwork_end", "pollster"]).reset_index(drop=True)
    out = merged.copy()
    for c in ("fieldwork_start", "fieldwork_end", "first_seen", "last_seen"):
        out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    out.to_csv(ARCHIVE_CSV, index=False)
    logger.info("Archive: %d polls (%d new this scrape)", len(merged),
                0 if first_seen_unknown else int(is_new.sum()))
    return merged


def _model_set(archive: pd.DataFrame, scraped: pd.DataFrame) -> pd.DataFrame:
    """
    Polls the model uses: everything on the page now, plus archived polls
    older than the page's earliest date (pruned history). Archived polls
    inside the page's date range that are no longer listed were removed by
    editors (usually duplicates/corrections) and are excluded.
    """
    page_min = scraped["fieldwork_end"].min()
    pruned = archive[(~archive["poll_id"].isin(scraped["poll_id"]))
                     & (archive["fieldwork_end"] < page_min)]
    cols = ["poll_id", "pollster", "is_mrp", "client", "area", "fieldwork_start",
            "fieldwork_end", "sample_size"] + PARTIES + ["rb", "first_seen"]
    cur = archive[archive["poll_id"].isin(scraped["poll_id"])]
    return pd.concat([cur[cols], pruned[cols]], ignore_index=True).sort_values(
        "fieldwork_end").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrape(offline: bool = False, today: date | None = None) -> pd.DataFrame:
    """Scrape, sanity-check, archive and save the model's poll set."""
    today_ts = pd.Timestamp(today or date.today())
    html = _fetch_html(offline=offline)
    cleaned = _clean(_parse_tables(html))
    _sanity_check(cleaned, today_ts)
    first_run = not ARCHIVE_CSV.exists()
    archive = update_archive(cleaned, today_ts, first_seen_unknown=first_run)
    polls = _model_set(archive, cleaned)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    polls.to_parquet(OUT_PARQUET, index=False)
    logger.info("Saved %d polls (%s to %s) to %s", len(polls),
                polls["fieldwork_end"].min().date(), polls["fieldwork_end"].max().date(),
                OUT_PARQUET)
    return polls


def load(as_of: pd.Timestamp | None = None, publication_lag_days: int = 2) -> pd.DataFrame:
    """
    Load the processed poll set. With ``as_of``, return only polls that would
    have been public on that date: first_seen <= as_of where known, otherwise
    fieldwork_end <= as_of - publication_lag_days.
    """
    if not OUT_PARQUET.exists():
        raise FileNotFoundError(f"{OUT_PARQUET} not found. Run scrape() first.")
    df = pd.read_parquet(OUT_PARQUET)
    if as_of is not None:
        as_of = pd.Timestamp(as_of)
        cutoff = as_of - pd.Timedelta(days=publication_lag_days)
        known = df["first_seen"].notna() if "first_seen" in df.columns else pd.Series(False, index=df.index)
        visible = (known & (pd.to_datetime(df.get("first_seen")) <= as_of)) | (~known & (df["fieldwork_end"] <= cutoff))
        df = df[visible & (df["fieldwork_end"] <= as_of)].reset_index(drop=True)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-7s  %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    df = scrape(offline=args.offline)
    print(f"\n{len(df)} polls")
    print(df.groupby(df["fieldwork_end"].dt.to_period("Q")).size().to_string())
    print(df["pollster"].value_counts().to_string())
    print(df[["pollster", "fieldwork_end", "sample_size"] + PARTIES].tail(10).to_string(index=False))
