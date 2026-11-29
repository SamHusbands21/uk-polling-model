import pandas as pd
import pytest

from src.scraper import (_canonical_pollster, _clean, _national_tables, _parse_fieldwork,
                         _parse_share, _parse_tables)

T = pd.Timestamp


@pytest.mark.parametrize("raw,expected", [
    ("1%", 1.0), ("0%", 0.0), ("24%", 24.0), ("<1%", 0.5), ("12.5%", 12.5),
    ("–", None), ("-", None), ("", None), ("N/A", None), ("3%[a]", 3.0), (None, None),
])
def test_parse_share_never_rescales(raw, expected):
    assert _parse_share(raw) == expected


@pytest.mark.parametrize("raw,year,start,end", [
    ("25–26 Nov", 2026, "2026-11-25", "2026-11-26"),
    ("10–13 Apr", 2026, "2026-04-10", "2026-04-13"),
    ("10�13 Apr", 2026, "2026-04-10", "2026-04-13"),   # mangled dash must not merge digits
    ("14 Dec – 9 Jan", 2026, "2025-12-14", "2026-01-09"),
    ("30 Dec – 3 Jan", 2025, "2024-12-30", "2025-01-03"),
    ("28 Jan – 2 Feb", 2026, "2026-01-28", "2026-02-02"),
    ("18 Mar", 2025, "2025-03-18", "2025-03-18"),
    ("28 Dec 2025 – 2 Jan 2026", 2026, "2025-12-28", "2026-01-02"),
    ("5 Jan 2026", 2026, "2026-01-05", "2026-01-05"),
])
def test_parse_fieldwork_uses_table_year(raw, year, start, end):
    s, e = _parse_fieldwork(raw, year)
    assert (s, e) == (T(start), T(end))


def test_parse_fieldwork_rejects_event_text():
    assert _parse_fieldwork("Keir Starmer resigns as Labour leader", 2026) == (None, None)


def test_canonical_pollster_folds_mrp_and_aliases():
    assert _canonical_pollster("YouGov (MRP) [12]") == "YouGov"
    assert _canonical_pollster("FindOutNow") == "Find Out Now"
    assert _canonical_pollster("Find Out Now/ Electoral Calculus (MRP)") == "Find Out Now/Electoral Calculus"


HEADER = ("<tr><th>Date(s) conducted</th><th>Pollster</th><th>Client</th><th>Area</th>"
          "<th>Sample size</th><th>Lab</th><th>Con</th><th>Ref</th><th>LD</th><th>Grn</th>"
          "<th>SNP</th><th>PC</th><th>RB</th><th>Others</th><th>Lead</th></tr>")


def _row(date, pollster, n, lab, con, ref, ld, grn, snp, pc, rb, oth, area="GB"):
    cells = [date, pollster, "N/A", area, n, lab, con, ref, ld, grn, snp, pc, rb, oth, "1"]
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


FIXTURE = f"""
<html><body>
<h3>2026</h3>
<table class="wikitable">{HEADER}
{_row("25–26 Nov", "Find Out Now [2]", "2,874", "26%", "21%", "21%", "9%", "12%", "3%", "1%", "–", "7%")}
{_row("14 Dec – 9 Jan", "YouGov (MRP)", "17,230", "18%", "19%", "26%", "14%", "15%", "3%", "1%", "2%", "2%")}
{_row("2–4 Jan", "Tiny Poll Co", "300", "30%", "20%", "20%", "10%", "10%", "3%", "1%", "2%", "4%")}
</table>
<h3>Scotland</h3>
<table class="wikitable">{HEADER}
{_row("1–3 Nov", "Survation", "1,000", "20%", "10%", "15%", "5%", "6%", "35%", "–", "–", "9%")}
</table>
<h3>2025</h3>
<table class="wikitable">{HEADER}
{_row("30 Dec – 3 Jan", "Deltapoll", "1,532", "30%", "23%", "22%", "12%", "9%", "3%", "1%", "–", "1%")}
</table>
</body></html>
"""


def test_only_year_tables_parsed_and_minor_parties_summed():
    assert [y for y, _ in _national_tables(FIXTURE)] == [2026, 2025]
    raw = _parse_tables(FIXTURE)
    assert len(raw) == 4  # Scotland table excluded by heading
    fon = raw[raw["pollster"] == "Find Out Now"].iloc[0]
    assert fon["pc"] == 1.0 and fon["others"] == 7.0  # PC 1% kept; RB dash ignored
    yg = raw[raw["pollster"] == "YouGov"].iloc[0]
    assert yg["others"] == 4.0 and bool(yg["is_mrp"])  # RB 2 + Others 2
    assert yg["fieldwork_end"] == T("2026-01-09")
    dp = raw[raw["pollster"] == "Deltapoll"].iloc[0]
    assert dp["fieldwork_start"] == T("2024-12-30") and dp["fieldwork_end"] == T("2025-01-03")


def test_clean_drops_small_samples_keeps_one_percent_polls():
    c = _clean(_parse_tables(FIXTURE))
    assert "Tiny Poll Co" not in set(c["pollster"])
    assert {"Find Out Now", "YouGov", "Deltapoll"} <= set(c["pollster"])


def test_archive_preserves_unknown_first_seen(tmp_path, monkeypatch):
    import src.scraper as sc
    monkeypatch.setattr(sc, "HISTORY_DIR", tmp_path)
    monkeypatch.setattr(sc, "ARCHIVE_CSV", tmp_path / "polls_archive.csv")
    polls = _clean(_parse_tables(FIXTURE))
    sc.update_archive(polls, T("2026-11-29"), first_seen_unknown=True)
    a = sc.update_archive(polls, T("2026-12-06"))          # same polls, a week later
    assert a["first_seen"].isna().all()                     # must NOT be stamped 2026-12-06
    extra = polls.iloc[[0]].copy()
    extra["poll_id"] = "New Firm|2026-12-05|1000"
    a = sc.update_archive(pd.concat([polls, extra]), T("2026-12-06"))
    assert a.loc[a["poll_id"] == "New Firm|2026-12-05|1000", "first_seen"].iloc[0] == T("2026-12-06")
    assert a["first_seen"].notna().sum() == 1
