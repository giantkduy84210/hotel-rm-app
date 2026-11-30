# Changelog — data exploration & warehouse

Scope: the data-management half of the Hotel RM DSS — source study, ETL, star schema,
quality gates, audit layer, shared analytical views and the warehouse-facing parts of the
application. A few model/experiment call sites changed only because they read the
warehouse; those are listed separately.

Date: **2026-11-30** · base commit: `c445340` · branch: `feat/data-warehouse`

---

## 1. Baseline verified before any change

The pipeline was rebuilt from the public release and cross-checked against the report
before editing anything. The original ETL was numerically correct:

| item | value |
|---|---|
| raw bookings | 119,390 (H1 40,060 + H2 79,330) |
| cleaning | 1 negative ADR, 1 ADR > €1,000, 190 impossible parties, 645 zero-night stays |
| clean bookings | 118,553 |
| booking-nights | 408,381 |
| dense snapshot | 12,896 rows (806 nights × 16 hotel/room-type combinations) |
| capacity | H1 187, H2 226 |
| realised revenue | H1 €11,601,634.03 · H2 €14,385,342.00 |
| ADR | H1 €96.83 · H2 €106.98 |

So the changes below are **hardening and traceability**, not a correction of the headline
figures. The exceptions are the model-facing date arithmetic and the replay evaluation,
which did change some numbers (section 5).

---

## 2. Added

### 2.1 Reproducible source acquisition

`scripts/fetch_data.py`

- Downloads the combined public release once (URL configurable), validates its fingerprint
  (119,390 rows; the four anomaly counts above), splits it by property and writes
  `data/raw/H1.csv` / `H2.csv` in the authors' 31-column PascalCase schema.
- Normalises `reservation_status_date` from the mirror's `dd-mm-yy` to ISO.
- Writes `data/raw/SOURCE.json` with URL, download time, SHA-256, license (CC BY 4.0) and
  the anomaly fingerprint.
- Refuses to build if a mirror serves a different file; `--force` re-downloads.

A clean clone can now rebuild the warehouse without a manual dataset download.

### 2.2 Executable data study

`experiments/profile_raw.py` → `outputs/profile_raw.md` + `outputs/profile_raw.json`

Twelve sections computed from the CSV files, not transcribed:

1. source/window/shape and the exact-duplicate analysis;
2. missing values and full column profile (dtype, missing %, unique, min/median/mean/max,
   top values);
3. data-quality findings mapped to the cleaning rule that handles each, with the offending
   ADR records shown;
4. cancellation identity (`IsCanceled = Canceled + No-Show`) per hotel;
5. business profile of kept stays (bookings, room-nights, revenue, ADR, occupancy, RevPAR,
   party, lead time);
6. monthly seasonality;
7. market-segment mix and cancellation rate by segment;
8. booking window by segment (the Littlewood premise: Groups median 162 days vs Direct 12);
9. show-up rate `p(h)` by hotel × season × cut-off 1/7/14/30 (the M4 input);
10. capacity derivation and the five busiest nights;
11. censoring at the end of the window;
12. reconciliation with the report.

The script asserts the report's row counts and cleaning counts and fails if they drift.

### 2.3 Warehouse audit layer

New tables inside `warehouse/hotel_rm.duckdb`, written on every successful build:

| table | content |
|---|---|
| `etl_run` | run timestamp, source, raw/clean rows, booking-nights, snapshot rows, gates passed, duration, PASS/FAIL |
| `dq_gate_result` | one row per gate: observed vs expected, pass flag, detail |
| `cleaning_rule` | rule, rows removed, written rationale |

Plus `warehouse/etl_summary.json` (source SHA-256, cleaning log, gate observations, KPI
block), `warehouse/cleaning_log.json` and `warehouse/schema.sql` (generated DDL of the
complete published warehouse: 14 tables + 4 views).

### 2.4 Shared analytical views

Created by the ETL and used by the UI, the models and the experiments:

| view | grain | purpose |
|---|---|---|
| `v_booking` | one row per booking | booking-level attributes, nights, booked/realised revenue, real calendar dates |
| `v_daily_hotel` | hotel × night | rooms sold, capacity, revenue, occupancy, ADR, RevPAR |
| `v_kpi_monthly` | hotel × month | ratio-of-sums monthly KPIs |
| `v_kpi_season` | hotel × season | baseline inputs for M4 (ADR) and M5 (occupancy, ADR, RevPAR) |

They remove the duplicated analytical SQL that previously lived in `app.py`, M1, M4, M5
and the OLAP script — the report already claimed this layer existed; now it does.

### 2.5 Data dictionary

`docs/data_dictionary.md` — grain, keys, every column of every table/view, KPI formulas,
cleaning rules, the six gates, design decisions and known limitations. Written to be used
directly in the report appendix / defence.

### 2.6 Warehouse contract tests

- `tests/test_etl_rules.py` (5 tests): cleaning rules, date assembly, stay explosion across
  a month boundary, capacity warm-up, unparseable-date failure.
- `tests/test_warehouse.py` (12 tests): schema objects, row counts, grain uniqueness,
  foreign keys, revenue reconciliation, capacity/density, KPI identities, booking view,
  segment flag, date flags, audit tables, cleaning log.

Total suite is now **32 tests** (the 15 model known-answer tests are unchanged).

---

## 3. Changed — ETL and warehouse

### 3.1 Atomic publish

`etl.py` now builds into `hotel_rm.building.duckdb`, runs the gates and only then replaces
`hotel_rm.duckdb`. A failing gate deletes the build file and leaves the previously
published warehouse untouched (previously the live file was deleted at the start of the
run).

### 3.2 The six quality gates are now real assertions

| gate | before | now |
|---|---|---|
| 1 referential integrity | only `dim_date` + `dim_hotel` | all **7 dimensions** on both facts |
| 2 row-count | distinct bookings only | distinct bookings **+ `(BookingId, StayNight)` unique + total room-nights = source nights** |
| 3 cancellation | source identity only | source identity **+ per-booking fact check + value comparison** |
| 4 revenue | tautology at booking level | warehouse-level `booked − cancelled = realised` **per hotel, and vs source ADR × nights** |
| 5 capacity | over-capacity count | over-capacity + **capacity = max observed** |
| 6 density | compared the same query with itself (always PASS) | **true grid check** (12,896), duplicate-key check and zero-sale-row check |

### 3.3 Dimensions

- `dim_date`: added `Quarter`, `IsHoliday`, `HolidayName` (Portugal national holidays
  2015–2017, including the 2013–2015 suspension of Corpus Christi / 5 Oct / 1 Nov / 1 Dec),
  `InModelWindow` (≤ 2017-08-31). `Date` is now a real `DATE`.
- `dim_market_segment`: added `SegmentGroup` (`Group` / `Transient` / `Other`) and
  `IsGroup` — the group-versus-transient flag the report describes.
- `dim_hotel`: added `CapacityBasis`; `WarmupEnd` is now `DATE`.

### 3.4 Facts

- `fact_room_night`: added `RevenueBooked` (rate promised for the night),
  `BookingStatus` (Check-Out / Canceled / No-Show), `BookingDateKey`, and real `DATE`
  columns `ArrivalDate`, `BookingDate`, `CancelDate`. The date columns let callers do
  calendar arithmetic without joining `dim_date`, whose span does not cover booking and
  cancellation dates.
- `fact_daily_occupancy` unchanged in content; the data dictionary now warns explicitly
  that `Capacity` is hotel-level and repeated on every room-type row.

### 3.5 MBMS preservation

- A warehouse rebuild no longer erases `model_catalog` / `fact_scenario_run`; they are
  copied from the previous file and restored into the new one.
- `run_model()` now assigns explicit `run_id`s (the old `DEFAULT` produced NULL because the
  column has no default), and `init_mbms()` backfills NULL ids from older builds.

---

## 4. Changed — application and model call sites (data path only)

- `app.py`
  - Dashboard: added **RevPAR** as a fifth KPI with its own formula/caveat panel; KPIs,
    monthly chart and occupancy scatter now read `v_kpi_monthly` / `v_daily_hotel`; the
    model window is `dim_date.InModelWindow`, not a hard-coded date.
  - Analytics: two new tabs — **Model inputs** (show-up `p(h)`, lead time by segment,
    group vs transient) and **Data quality** (gate table, cleaning log, audit explanation).
  - Friendly startup guard if the warehouse is missing or was built by an older ETL.
- `models/m1_forecast.py`: series read from `v_daily_hotel`; `DateOffset` instead of
  `Timedelta` (removes a pandas/numpy deprecation).
- `models/m4_overbooking.py`: show-up probability reads `v_booking` and compares **real
  dates** (`date_diff`), not `YYYYMMDD` integers; season ADR reads `v_kpi_season`.
- `models/m5_pricing.py`: season baselines read `v_kpi_season` (one query instead of two,
  identical numbers).
- `models/m3_allocation.py`: constraint access via `prob.constraints` (works on PuLP 2.9;
  the previous `get_constraint_by_name` no longer exists); `DateOffset` instead of
  `Timedelta`.
- `experiments/replay_m4.py`: stay nights are enumerated on the calendar
  (`arrival + i days`), not by adding integers to a `YYYYMMDD` key; bookings are ordered by
  booking date with `BookingId` as a deterministic tie-breaker.
- `experiments/olap_queries.py`: Q3/Q5/Q8 use `v_booking`; Q6 uses the `IsGroup` flag; all
  8 queries print result tables.
- `requirements.txt`: major-version bounds (pandas 2.x, PuLP 2.x, DuckDB 2.x,
  statsmodels 0.14, SciPy 2.x, Streamlit 2.x, Plotly 7.x, pytest 9.x). A fresh install was
  otherwise pulling PuLP 4.x, which broke M3.

---

## 5. Numbers that changed vs. the report/final deck

These are the only figures that moved. They moved because the old code did arithmetic on
`YYYYMMDD` keys, which silently drops every stay night that crosses a month boundary and
loses cancellations dated before the warehouse's date span.

| item | report/deck | now | cause |
|---|---|---|---|
| show-up `p(h=7)` range | 0.912–0.972 | **0.905–0.968** | real-date cut-off comparison |
| H2 `B*` High | 239 | **241** | p changed in the 4th decimal |
| S1 H2 | 239 → 252 | **241 → 254** (overbooking 15 → 28) | same |
| Replay H1 no-OB / optimal / accept-all | 4,651,993 / 4,776,803 (+2.7%) / 6,607,764 | **4,909,174 / 5,069,549 (+3.3%) / 7,249,638** | calendar stay nights |
| Replay H2 | 5,314,911 / 5,695,614 (+7.2%) / 9,135,224 | **5,417,627 / 5,848,859 (+8.0%) / 9,586,670** | same |
| 80% stress walks (H1/H2) | 5,971 / 9,320 | **8,190 / 10,618** | same |
| no-OB loss vs accept-all | 30–42% | **32–44%** | same |
| H2 Holt–Winters baseline | 27.62 / 42.78 / 0.142 | **27.86 / 43.33 / 0.1432** | statsmodels version; winner unchanged (`snaive7`) |
| logged runs in a fresh build | 87 | **44** | the number is dynamic; the old 87 came from accumulated runs on another machine |

Unchanged: 118,553 bookings, 408,381 booking-nights, 12,896 snapshot rows, capacity,
revenue, ADR, S2, S3 (140.66 / 218.95), S4 (Z* €199,078; bid 33.6–129.9; breakeven
107.17), H1 backtest (17.68 / 26.88 / 0.113).

The deck/report sources were **not** edited; search for `0.912`, `239`, `4,651,993`,
`5,314,911`, `87 runs` when updating them.

---

## 6. Fixed (summary)

1. Gate 6 was a tautology; gate 1 covered 2 of 7 dimensions; gate 4 was a tautology; gate
   2 did not check the grain.
2. Shared views claimed by the report did not exist.
3. Group flag and holiday flags claimed by the report did not exist.
4. `DATA_END` was declared but unused; the UI hard-coded the window.
5. ETL deleted the whole database on rebuild, erasing the MBMS run history.
6. `run_id` was NULL for every logged run.
7. M4 / replay used invalid date arithmetic on `YYYYMMDD` keys.
8. `v_booking` lost cancellations dated before `dim_date`'s span (2,340 rows; 3 bookings
   wrong at the cut-off boundary).
9. Unpinned requirements pulled PuLP 4.x, breaking M3.
10. No data acquisition, data study or warehouse tests.

---

## 7. Verification performed

```bash
python scripts/fetch_data.py       # source fingerprint OK
python etl.py                      # 6/6 gates PASS, atomic publish
python -m pytest tests/ -q         # 32 passed
python experiments/profile_raw.py  # outputs/profile_raw.md
python experiments/backtest_m1.py  # winners: H1 holt_winters, H2 snaive7
python experiments/olap_queries.py # 8/8 queries
python experiments/replay_m4.py    # deterministic replay (BookingId tie-break)
python experiments/scenarios.py    # S1-S4, 44 runs logged
streamlit run app.py               # 5 screens render; new tabs checked
```

Executed results: 118,553 / 408,381 / 12,896; capacity 187/226; revenue H1 €11,601,634.03 /
H2 €14,385,342.00; ADR €96.83 / €106.98; occupancy 79.5% / 73.8%; RevPAR €76.97 / €78.97.

---

## 8. Reproducibility

`data/raw/` and `warehouse/` are git-ignored (they are generated). To rebuild:

```bash
python scripts/fetch_data.py
python etl.py
python -m pytest tests/ -q
```

The ETL preserves `model_catalog` and `fact_scenario_run`; the audit tables and views are
recreated on every build. `outputs/profile_raw.{md,json}` are committed as evidence of the
data study; `experiments/results/` remains git-ignored.

---

## 9. Known limitations and review notes

- **M2 decision vs Δ revenue**: with H1 High, 25 rooms at 70% of the transient rate, the
  model returns REJECT by the protection-level rule (`G > C − y*`) while the expected
  revenue difference is positive (+€1,210) and the breakeven rate (€86.37) is below the
  offered rate. The protection rule is marginal, the Δ comparison is average; both are
  reported. This inconsistency pre-dates this work and was **not** changed because it
  changes the S2 narrative.
- **Replay same-day order**: the data has date, not time. Bookings are processed by booking
  date, ties broken by `BookingId`, so the replay is reproducible but the intra-day order is
  an assumption.
- **Capacity** remains estimated from the maximum nightly rooms sold (no inventory column);
  genuine overbooking is unobserved.
- **12 of 31 source columns stay out of the warehouse** by design: `Meal`, `Country`,
  `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`,
  `AssignedRoomType`, `BookingChanges`, `Agent`, `Company`, `DaysInWaitingList`,
  `RequiredCarParkingSpaces`, `TotalOfSpecialRequests`. They are profiled but not modelled;
  adding `Country`/`Meal` as dimensions would contradict the report's "7 conformed
  dimensions". The high-signal ones for a future M4 stratification are repeat-guest,
  booking changes, special requests and waiting-list days.
- **Municipal holidays** (e.g. Lisbon 13 June, Faro 7 September) are not flagged; only
  national holidays are.
- **Per-type capacity**: `fact_daily_occupancy.Capacity` is hotel-level and repeated on
  room-type rows; per-type occupancy must not use it. M3 estimates per-type capacity
  separately.
