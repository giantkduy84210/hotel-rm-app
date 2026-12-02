# Warehouse data dictionary — Hotel RM DSS

This document is the contract between the data-management subsystem and everything that
reads it (the Next.js interface over the FastAPI service, the five models, the experiments,
the tests). It describes the published DuckDB file `warehouse/hotel_rm.duckdb`, built by
`python etl.py`.

The source is Antonio, Almeida & Nunes (2019), *Hotel booking demand datasets*, Data in Brief
22:41–49 (CC BY 4.0): 119,390 bookings from two Portuguese hotels, July 2015 – August 2017.
`scripts/fetch_data.py` rebuilds the two source files (`H1.csv`, `H2.csv`) from the public
release and validates their fingerprint.

---

## 1. Design at a glance

```
                         dim_date ─────┐
        dim_hotel ────────┐             │
   dim_room_type ─────────┤             │
dim_market_segment ───────┤   fact_room_night  (grain: booking-night)
dim_customer_type ────────┤   fact_daily_occupancy (grain: hotel × date × room type)
dim_deposit_type ─────────┤             │
dim_channel ──────────────┘             │
                                        ▼
                 v_booking · v_daily_hotel · v_kpi_monthly · v_kpi_month_of_year
                                        │
                     Next.js UI + FastAPI · M1–M5 · experiments · tests
```

Kimball four-step design (report §3.2):

1. **Business process** — the nightly sale of room inventory.
2. **Grain** — one row per booking per stay night (`fact_room_night`), plus a dense daily
   snapshot per hotel × date × room type (`fact_daily_occupancy`).
3. **Dimensions** — seven conformed dimensions: date, hotel, room type, market segment,
   customer type, deposit type, distribution channel.
4. **Facts** — rate, booked revenue, realised revenue, cancellation status, party size, lead
   time, stay-night index, booking identifiers.

**Surrogate keys.** Every dimension has an integer key (`DateKey`, `HotelKey`, `RoomTypeKey`,
…). `Fact` tables carry only those keys plus measures and degenerate attributes. `BookingId`
is a degenerate key (`H1_0`, `H2_0`, …) because a separate booking dimension would add a
one-to-one join without analytical benefit.

**Ratio-of-sums KPIs.** ADR, occupancy and RevPAR are computed from additive base measures at
query time, never by averaging pre-computed per-row rates:

```
ADR       = Σ realised revenue / Σ room-nights sold
Occupancy = Σ rooms sold       / Σ rooms available
RevPAR    = Σ realised revenue / Σ rooms available  =  ADR × Occupancy
```

---

## 2. Dimensions

### `dim_date` — 806 rows, one per stay night 2015-07-01 … 2017-09-13

| column | type | meaning |
|---|---|---|
| `Date` | DATE | calendar date (primary key by `DateKey`) |
| `DateKey` | BIGINT | `YYYYMMDD` integer key used by the facts |
| `Year`, `Quarter`, `Month`, `Day` | INTEGER | calendar parts |
| `MonthName`, `DayName` | VARCHAR | English names for display |
| `DayOfWeek` | INTEGER | 0 = Monday … 6 = Sunday |
| `WeekOfYear` | BIGINT | ISO week |
| `IsWeekend` | BIGINT | 1 for Saturday/Sunday |
| `IsHoliday`, `HolidayName` | BIGINT, VARCHAR | Portugal **national** holidays 2015–2017 from our hardcoded calendar; municipal holidays excluded (the two hotels are in different municipalities) |
| `InModelWindow` | BIGINT | 1 if `DateKey ≤ 20170831` — the arrival window of the source; later stay-nights are censored |

Note on holidays: Corpus Christi, 5 October, 1 November and 1 December were suspended in
Portugal from 2013 to 2015 and restored in 2016, so e.g. 2015-10-05 is not flagged and
2016-10-05 is. The list is a documented assumption (`etl.PORTUGAL_HOLIDAYS`), not a source
column.

### `dim_hotel` — 2 rows

| column | meaning |
|---|---|
| `HotelKey` | 1 = H1, 2 = H2 |
| `HotelCode`, `HotelName`, `City` | H1 Resort Hotel (Algarve) / H2 City Hotel (Lisbon) |
| `CapacityEstimate` | 187 (H1) / 226 (H2) rooms — **estimated**, see below |
| `CapacityBasis` | textual statement of how the estimate was produced |
| `WarmupEnd` | 2015-09-30: the first weeks are excluded from the estimate |

The source has no inventory attribute. Capacity is the maximum number of rooms sold on any
single night after the warm-up window. Consequences: occupancy may be slightly overstated,
and genuine overbooking is never observed (censored data).

### `dim_room_type` — anonymised source codes A, B, C, D, E, F, G, H, L, P

`ReservedRoomType` (source code) + `RoomTypeKey`. The source deliberately anonymises types;
no physical description is invented.

### `dim_market_segment` — 8 rows

| column | meaning |
|---|---|
| `MarketSegment` | source segment |
| `MarketSegmentKey` | surrogate key |
| `SegmentGroup` | `Group` (Groups), `Transient` (Corporate, Direct, Offline TA/TO, Online TA), `Other` (Aviation, Complementary, Undefined) |
| `IsGroup` | 1 only for `Groups` — the group-versus-transient flag used by the group-share query |

The `Other` class is deliberate: aviation crew, complimentary stays and undefined records are
neither group nor individual commercial demand, and forcing them into either class would
distort the group share.

### `dim_customer_type` — Contract, Group, Transient, Transient-Party
### `dim_deposit_type` — No Deposit, Non Refund, Refundable
### `dim_channel` — Corporate, Direct, GDS, TA/TO, Undefined

These are the source categories, unchanged.

---

## 3. Facts

### `fact_room_night` — 408,381 rows, grain: one booking × one stay night

| column | type | meaning |
|---|---|---|
| `HotelKey`, `DateKey` | BIGINT | stay night |
| `ReservedRoomTypeKey`, `MarketSegmentKey`, `CustomerTypeKey`, `DepositTypeKey`, `DistributionChannelKey` | BIGINT | conformed dimension keys |
| `IsCanceled` | BIGINT | 1 if the booking was cancelled or a no-show |
| `BookingStatus` | VARCHAR | `Check-Out`, `Canceled`, `No-Show` (degenerate) |
| `ADR` | DOUBLE | the booking's nightly rate, repeated on every night of the stay |
| `RevenueBooked` | DOUBLE | rate promised for this night, whether or not the stay happened |
| `RevenueRealised` | DOUBLE | `ADR` if the booking was kept, else 0 |
| `LeadTime` | BIGINT | days between booking and arrival |
| `Adults`, `Children`, `Babies` | BIGINT | party size |
| `StayNight` | BIGINT | 1 … n within the booking |
| `BookingId` | VARCHAR | degenerate booking key, stable across the stay |
| `ArrivalDateKey`, `BookingDateKey`, `CancelDateKey` | BIGINT | arrival date, booking date (`arrival − lead time`), cancellation/status date (NULL when kept) |
| `ArrivalDate`, `BookingDate`, `CancelDate` | DATE | the same three dates as real calendar dates, so callers can do date arithmetic without joining `dim_date` (booking and cancellation dates can fall outside its span) |

`(BookingId, StayNight)` is unique — enforced by gate 2. The `…DateKey` columns are `YYYYMMDD`
integers for joins; **never do arithmetic on them** (subtracting days across a month boundary
is wrong). Use the DATE columns or `dim_date.Date`.

### `fact_daily_occupancy` — 12,896 rows, dense grid

Grain: hotel × stay date × room type. Rows are emitted for every combination in the span,
including zero-sale nights — occupancy is a ratio to available rooms and the empty nights are
the low-season problem itself.

| column | meaning |
|---|---|
| `HotelCode`, `ReservedRoomType` | natural labels kept for readability |
| `HotelKey`, `DateKey`, `RoomTypeKey` | dimension keys |
| `StayDate` | DATE |
| `RoomsSold` | kept rooms sold for that hotel/date/type |
| `Capacity` | **hotel-level** capacity, repeated on every type row |

Because `Capacity` is hotel-level, per-room-type occupancy computed from this table would be
wrong. Hotel occupancy must sum `RoomsSold` across types first (`v_daily_hotel` does).

The grid is 806 nights × 16 hotel/room-type combinations = 12,896 rows, of which 3,844 are
zero-sale combinations.

---

## 4. Shared analytical views

These views are the single definition of the analytical SQL used by the interface, the models
and the experiments. They are created by `etl.py` and exported to `warehouse/schema.sql`.

### `v_booking` — 118,553 rows, one per booking
Booking-level attributes that otherwise repeat on every night: hotel, segment, channel,
customer, deposit, room type, `Nights`, `ADR`, `RevenueBooked`, `RevenueRealised`,
`IsCanceled`, `BookingStatus`, `LeadTime`, party size, plus real calendar dates `ArrivalDate`,
`BookingDate`, `CancelDate`. This is the view M4 uses for cut-off show-up rates and the
interface uses for booking-level analyses.

### `v_daily_hotel` — 1,586 rows, hotel × night
`RoomsSold`, `Capacity`, `Revenue`, `Occupancy`, `ADR`, `RevPAR`. The ratio-of-sums identity
`RevPAR = ADR × Occupancy` holds to floating precision (tested).

### `v_kpi_monthly` — hotel × month
`RoomNights`, `RoomNightsAvailable`, `Revenue`, `ADR`, `Occupancy`, `RevPAR`. Used by the
dashboard.

### `v_kpi_month_of_year` — hotel × month of year (1–12)
`RoomNights`, `RoomNightsAvailable`, `Revenue`, `ADR`, `Occupancy`, `RevPAR`, pooled over
the years in the canonical window. These are the baseline inputs of M4 (ADR, show-up rate)
and M5 (occupancy, ADR, RevPAR).

---

## 5. Audit layer (added for traceability)

| table | content |
|---|---|
| `etl_run` | one row per build: timestamp, source, raw/clean rows, booking-nights, snapshot rows, gates passed, duration, PASS/FAIL |
| `dq_gate_result` | one row per gate: observed vs expected, pass flag, detail |
| `cleaning_rule` | rule, rows removed, written rationale |

`warehouse/etl_summary.json` repeats the run summary in JSON (including source SHA-256);
`warehouse/cleaning_log.json` is the cleaning log; `warehouse/schema.sql` is the generated DDL.

---

## 6. Cleaning rules and quality gates

| rule | rows removed | rationale |
|---|---|---|
| negative ADR | 1 | a negative rate is a data error (source minimum −6.38 at H1) |
| extreme ADR > €1,000 | 1 | transparent cap, ~10× a typical city ADR (source maximum 5,400 at H2) |
| impossible party (> 20 adults or zero guests) | 190 | party size cannot be zero or implausibly large (source maximum 55 adults) |
| zero-night stays | 645 | produces no room-night, cannot enter a booking-night fact |

119,390 → 118,553 bookings, expanded to 408,381 booking-nights.

The six gates (all must pass before the warehouse is published):

1. **Referential integrity** — no orphan key in either fact, all seven dimensions.
2. **Row-count and grain reconciliation** — every clean booking appears once, every
   `(BookingId, StayNight)` is unique, and total room-nights equal the source's night counts.
3. **Cancellation consistency** — `IsCanceled = 1` iff the status is `Canceled` or `No-Show`,
   both in the source and per booking in the fact.
4. **Revenue reconciliation** — booked − cancelled = realised per hotel, and the warehouse
   total equals the source's ADR × nights for kept stays.
5. **Capacity assertion** — rooms sold never exceed the estimate, and the estimate equals the
   maximum observed nightly occupancy.
6. **Density check** — the snapshot has exactly the expected grid rows, no duplicate keys, and
   zero-sale rows exist.

The build is atomic: the warehouse is assembled in `hotel_rm.building.duckdb`, gated, and only
then moved over the published file. A failing gate leaves the previous warehouse untouched.

---

## 7. Known limitations (also stated in the report)

* Capacity is estimated; occupancy may be overstated; genuine overbooking is unobserved.
* Bookings are realised demand: cancellations are visible, but turned-away demand is not
  (no regrets/denials column), so forecasts are conservative.
* The source has no price variation across time for the same product: elasticity cannot be
  estimated from it (M5 treats it as an assumption).
* `ReservationStatusDate` is the date of the last status change; for cancellations it is the
  recorded cancellation date, for kept stays it is the check-out date. It is **not** a T−1
  snapshot: the source records the final status. Model input features are restricted to
  information available at or before the decision cut-off (T−1), reconstructing the
  on-the-books state where needed.
* Stay nights after 2017-08-31 are kept in the facts but flagged `InModelWindow = 0` and
  excluded from model inputs.
* Municipal holidays are not modelled; only Portugal national holidays.

---

## 8. Rebuild

```
python scripts/fetch_data.py     # data/raw/H1.csv, H2.csv + SOURCE.json
python etl.py                    # warehouse + audit + views + schema dump
python experiments/profile_raw.py  # outputs/profile_raw.md
python -m pytest tests/ -q       # 71 known-answer and contract tests
```

The ETL preserves `model_catalog` and `fact_scenario_run` across rebuilds: a data refresh does
not erase the run history. `etl_run` and `dq_gate_result` are replaced on every build.
