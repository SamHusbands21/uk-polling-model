# UK Political Polling Tracker

A GB general-election **nowcast** ("if an election were held today"):

Wikipedia polls → Kalman/EM poll aggregator → MRP and proportional-swing seat baselines → Monte Carlo seat projections → website bundle.

Published at `polling.html` on the personal site; updated every Sunday by GitHub Actions.

## Structure

```
src/
  scraper.py            Wikipedia national VI tables -> history/polls_archive.csv + polls.parquet
  aggregator.py         Kalman smoother per party, EM house effects, as-of support, tuning
  pollster_reputation.py  Hand-curated pollster tiers (weights 1.0 / 0.6 / 0.3)
  prepare_data.py       BES W30 extract -> bes_2024.csv; HoC results + Leave % -> results_2024.csv
  census.py             Census 2021 (E&W, ONS API) + 2022 (Scotland, NRS) -> 40-cell frame per seat
  mrp.py                Multilevel logits (BinomialBayesMixedGLM) + turnout model + poststratification
  swing_model.py        Proportional-swing baseline from 2024 results
  seat_projector.py     Monte Carlo: national + systematic + regional + seat error, logit-shift calibration
  generate_outputs.py   Website JSON/PNGs + validation gate
  pipeline.py           Weekly run (fails loudly; never publishes partial output)
  backfill.py           Rebuild weekly seat history with the current model, using as-of poll data
history/                Tracked: seat_history.json, polls_archive.csv (committed by CI each week)
tests/                  pytest (parser, Kalman, calibration, census frame, past-vote raking)
```

## Running

Requires **Python 3.15**. Runtime dependencies are pinned in `requirements.txt`;
`requirements-dev.txt` adds the test tools.

```bash
py -3.15 -m venv .venv                       # Windows; elsewhere: python3.15 -m venv .venv
.venv\Scripts\activate                       # elsewhere: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q tests
python -m src.pipeline              # scrape, aggregate, project, write output/
python -m src.pipeline --offline    # reuse cached Wikipedia HTML
python -m src.backfill              # recompute weekly history (2,000 draws/week)
python -m src.aggregator --tune     # re-run the aggregator tuning grid
python -m src.mrp --refit           # refit MRP (~10 min)
python -m src.mrp --validate        # blind 2024 validation
```

## Structural data (one-off, not in git)

| File | Built by | Source |
|---|---|---|
| `data/bes_2024.csv` | `prepare_data.py` | BES Internet Panel W1-30 combined (`BES2024_W30_Panel_v30.1.dta`, registration required) |
| `data/results_2024.csv` | `prepare_data.py` | HoC Library GE2024 results xlsx; Electoral Commission EU-ref counting areas |
| `data/census_2021.csv` | `census.py` | ONS custom-dataset API (`p19wpc`), UK Data Service NRS tables |
| `data/mrp_model.json` | `mrp.py --refit` | fitted coefficients + random effects |

CI downloads these four files from a release in the private `uk-polling-data` repo (`polling-data-v2`). BES microdata must never be committed here (`.gitignore` covers it).

## Model summary

- **Aggregator:** local-level Kalman smoother per party with house effects estimated by EM. Effects are anchored to a reputation-weighted, trimmed zero mean across pollsters. Process noise and house-effect half-life were tuned by one-step-ahead poll prediction error (see `TUNING_NOTES` in `aggregator.py`).
- **MRP:** BES Wave 30 (May 2025), one binary multilevel logit per party, with random intercepts for region and constituency.
  - Individual predictors: age, sex, degree, ethnicity, recalled 2024 vote.
  - Area predictors: 2024 shares, Leave %, graduate %.
  - A turnout model weights cells, calibrated to each seat's 2024 turnout.
  - The frame is Census demographics × recalled 2024 vote, raked per seat to the seat's actual 2024 result.
- **Swing benchmark:** each seat's 2024 result under proportional national swing.
- **Seats:** 631 contested GB seats, plus the Speaker (fixed) and 18 NI seats (fixed), giving 650. Each Monte Carlo draw is calibrated to that draw's national shares by a per-party logit shift. Intervals are 90%.

## Limitations

- BES Wave 30 is from May 2025. Shifts in *who* supports each party since then are captured only through national calibration plus fixed demographic patterns.
- Restore Britain and other new parties are folded into Others, because BES W30 predates them.
- Northern Ireland is not modelled.
- The Wikipedia page structure can change. The scraper fails loudly rather than publishing bad data.
