# Backlog

Most recent first.

---

## Done: Nov 2026 overhaul (branch `overhaul/mrp-v2`)

An audit found the published numbers were wrong in several independent ways. All fixed:

- **Scraper.** It dropped ~80% of polls: "1%" was parsed as 100%, then filtered out. It also assigned years from `today` instead of the table heading. It now reads only year-headed tables and keeps an archive with `first_seen` dates.
- **Seat projector.** It gave 32 phantom seats to Labour (NI seats and census-gap seats with all-zero shares, resolved by argmax to index 0). It never modelled Others, used single-poll noise as national uncertainty, and had no seat- or region-level error.
- **"MRP".** It had no random effects. It trained on individual past vote but predicted with constituency vote share. BES respondents were matched on **2010-19** constituency codes (~10% matched) and **2014** age. 49 seats had Leave = 0.
- **Census frame.** It assumed independent marginals, allocated by ward count, missed 14 English seats and used synthetic Scotland data.
- **"XGBoost".** It never trained (the training columns were empty), so it silently ran uniform swing. It has been replaced by an honest proportional-swing benchmark.
- **Aggregator.** `r / max(w, 1)` disabled sub-unit weights. Settings had been hand-tuned against the broken data and are now tuned by one-step-ahead error.
- **CI.** Seat history never accumulated (`output/` is gitignored). An immutable cache pinned stale Wikipedia HTML. Errors were swallowed. The schedule was auto-disabled after 60 days without commits.
- **.gitignore.** Inline comments meant `data/bes_2024.csv` was not actually ignored.

## Ideas

- Refresh the MRP when a newer BES wave (W31+) is released. This needs a new extract plus `--refit`.
- Model Restore Britain separately once a BES wave includes it.
- Per-party reputation weights (currently per firm).
- Hierarchical seat-level error calibrated against 2024 MRP-vs-result errors (constants are currently documented choices).
