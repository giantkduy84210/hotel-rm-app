# Hotel RM DSS — application (CO4031)

Decision support system for hotel revenue management on the Antonio et al. (2019)
dataset (119,390 bookings, H1 resort / H2 city, Jul 2015 – Aug 2017), with the
**model base management subsystem (MBMS)** as the course topic.

The project's data-management half — source exploration, ETL, star schema, quality
gates, the shared analytical views and the warehouse audit layer — is documented in
[`docs/data_dictionary.md`](docs/data_dictionary.md) and reproduced by the scripts below.

## Quick start

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows
# .venv/bin/pip install -r requirements.txt                             # macOS/Linux

.venv/Scripts/python scripts/fetch_data.py   # public release -> data/raw/H1.csv, H2.csv
.venv/Scripts/python etl.py                  # build warehouse + 6 gates + audit + views
.venv/Scripts/python -m pytest tests/ -q     # 71 known-answer and warehouse-contract tests
.venv/Scripts/python experiments/profile_raw.py      # outputs/profile_raw.md (data study)
.venv/Scripts/python experiments/backtest_m1.py      # M1 backtest; winner stored in catalog
.venv/Scripts/python experiments/replay_m4.py        # M4 replay evaluation
.venv/Scripts/python experiments/scenarios.py        # S1-S4 demonstration scenarios
.venv/Scripts/python api.py                          # FastAPI service on :8000
# Frontend: cd ../hotel-rm-web && npm run dev           # Next.js UI on :3000
```

`scripts/fetch_data.py` downloads the combined public release once, validates its
fingerprint (119,390 rows; the four anomaly counts the cleaning log depends on), splits
it by property into the authors' 31-column `H1.csv` / `H2.csv` schema and records the
URL, SHA-256 and license in `data/raw/SOURCE.json`. If the files already exist it does
nothing; `--force` re-downloads.

## Structure

| path | role |
|---|---|
| `etl.py` | profile → clean (4 logged rules) → transform (5 operations) → load → 6 gates → audit tables + 4 views → atomic publish |
| `warehouse/hotel_rm.duckdb` | star schema: `fact_room_night` (booking-night), `fact_daily_occupancy` (dense), 7 conformed dimensions, 4 views, MBMS tables, audit tables |
| `warehouse/schema.sql` | generated DDL of the published warehouse |
| `warehouse/etl_summary.json` | source SHA-256, cleaning log, gate observations, KPIs |
| `docs/data_dictionary.md` | grain, keys, every column, cleaning/gate rules, limitations |
| `mbms.py` | model directory (`model_catalog`), `run_model()` execution/command processor, run log (`fact_scenario_run`) |
| `models/` | M1 Holt-Winters + baselines, M2 Littlewood, M3 allocation MILP, M4 overbooking, M5 pricing goal seeking |
| `experiments/profile_raw.py` | executable data study → `outputs/profile_raw.md` / `.json` |
| `experiments/olap_queries.py` | the 9 OLAP demonstration queries |
| `tests/` | model known-answers, ETL rule tests, warehouse contract tests |
| `api.py` | FastAPI REST service wrapping the registry and warehouse queries (typed contract for the Next.js UI) |

## Warehouse contract (executed numbers)

| item | value |
|---|---|
| raw bookings | 119,390 (H1 40,060 + H2 79,330) |
| cleaning | −1 negative ADR, −1 ADR > €1,000, −190 impossible parties, −645 zero-night stays |
| clean bookings | 118,553 |
| booking-nights | 408,381 |
| dense snapshot | 12,896 rows (806 nights × 16 hotel/room-type combinations; 3,844 zero-sale) |
| capacity | H1 187, H2 226 (max nightly rooms sold after 2015-09-30) |
| realised revenue | H1 €11,601,634.03 · H2 €14,385,342.00 |
| ADR / occupancy / RevPAR | H1 €96.83 / 79.5% / €76.97 · H2 €106.98 / 73.8% / €78.97 |

The six gates cover referential integrity (all seven dimensions), row-count + grain
reconciliation, cancellation consistency, revenue reconciliation (warehouse vs source),
capacity, and true grid density. The build is atomic: a failing gate leaves the previously
published warehouse untouched.

## Design decisions worth knowing

- **Grain**: booking-night, not booking. Rates are per night and every revenue-management
  decision is per night.
- **Ratio-of-sums KPIs**: ADR = Σ revenue / Σ room-nights, never `AVG(rate)`.
- **Cancelled business**: `RevenueBooked` (all bookings) and `RevenueRealised` (kept only)
  are separate measures; occupancy counts kept stays only.
- **Capacity is estimated** — the source has no inventory attribute. See the limitations
  section of the data dictionary.
- **Views, not duplicated SQL**: `v_booking`, `v_daily_hotel`, `v_kpi_monthly`,
  `v_kpi_month_of_year` are the single definition used by the UI, the models and the experiments.
- **Model window**: `dim_date.InModelWindow` flags the arrival window (≤ 2017-08-31); later
  stay-nights stay in the facts but are excluded from model inputs.
- **Run history survives data refreshes**: `etl.py` preserves `model_catalog` and
  `fact_scenario_run` when it rebuilds the warehouse.

## Data

`H1.csv` / `H2.csv` from Antonio, Almeida & Nunes (2019), “Hotel booking demand datasets”,
Data in Brief 22:41–49 (doi:10.1016/j.dib.2018.11.126), CC BY 4.0.
