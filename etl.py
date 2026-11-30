"""
ETL pipeline: Antonio et al. (2019) hotel booking demand -> DuckDB star schema.

Implements Section 4.1 of the report:
  Extract   : read H1.csv / H2.csv (raw PMS extracts, comma-separated)
  Profile   : source audit (row counts, missing values, window, cancellation
              identity, anomaly counts) recorded in the run summary
  Clean     : 4 documented rules, each logging rows removed (cleaning_log.json)
  Transform : 5 operations
              (1) date assembly        (year/month/day components -> arrival date,
                                         booking date = arrival - lead time)
              (2) stay explosion        (booking -> booking-nights, the fact grain)
              (3) surrogate keys       (conformed dimensions get integer keys)
              (4) realised-revenue split (booked revenue vs realised revenue)
              (5) capacity estimation   (max rooms sold on any night after warm-up)
  Load      : DuckDB warehouse (2 fact tables, 7 conformed dimensions)
  Views     : v_booking, v_daily_hotel, v_kpi_monthly, v_kpi_season -- the
              shared analytical layer the UI and the models both read
  Gates     : 6 quality assertions; pipeline exits non-zero if any fails and
              the previously published warehouse is left untouched
  Audit     : etl_run / dq_gate_result / cleaning_rule tables + etl_summary.json
              + schema.sql, so every number in the report is traceable

The build is atomic: the warehouse is assembled in a temporary file, gated,
and only then moved over warehouse/hotel_rm.duckdb.  The MBMS tables
(model_catalog, fact_scenario_run) are preserved across rebuilds -- a
warehouse refresh must not erase the run history.

Usage:  python etl.py [--data-dir data/raw] [--db warehouse/hotel_rm.duckdb]
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

WARMUP_END = "2015-09-30"          # capacity estimated only from nights after warm-up
DATA_END = 20170831                 # canonical analysis window: the paper's arrival dates
                                   # end 2017-08-31; later stay-nights (long stays of late
                                   # arrivals) are censored and excluded from model inputs
SEASON_BY_MONTH = {                # our documented convention (catalog assumption A0)
    12: "Low", 1: "Low", 2: "Low",
    3: "Shoulder", 4: "Shoulder", 5: "Shoulder",
    6: "High", 7: "High", 8: "High",
    9: "Shoulder", 10: "Shoulder", 11: "Low",
}

# Portugal national holidays 2015-2017 (the dataset window).  Corpus Christi,
# 5 October, 1 November and 1 December were suspended 2013-2015 and restored in
# 2016, hence the gap.  Municipal holidays (e.g. Lisbon 13 June, Faro 7
# September) are deliberately excluded: the two hotels sit in different
# municipalities and the source does not identify them precisely.
PORTUGAL_HOLIDAYS = {
    # 2015
    "2015-01-01": "New Year's Day",
    "2015-04-03": "Good Friday",
    "2015-04-05": "Easter Sunday",
    "2015-04-25": "Freedom Day",
    "2015-05-01": "Labour Day",
    "2015-06-10": "Portugal Day",
    "2015-08-15": "Assumption Day",
    "2015-12-08": "Immaculate Conception",
    "2015-12-25": "Christmas Day",
    # 2016
    "2016-01-01": "New Year's Day",
    "2016-03-25": "Good Friday",
    "2016-03-27": "Easter Sunday",
    "2016-04-25": "Freedom Day",
    "2016-05-01": "Labour Day",
    "2016-05-26": "Corpus Christi",
    "2016-06-10": "Portugal Day",
    "2016-08-15": "Assumption Day",
    "2016-10-05": "Republic Day",
    "2016-11-01": "All Saints' Day",
    "2016-12-01": "Restoration of Independence",
    "2016-12-08": "Immaculate Conception",
    "2016-12-25": "Christmas Day",
    # 2017
    "2017-01-01": "New Year's Day",
    "2017-04-14": "Good Friday",
    "2017-04-16": "Easter Sunday",
    "2017-04-25": "Freedom Day",
    "2017-05-01": "Labour Day",
    "2017-06-10": "Portugal Day",
    "2017-06-15": "Corpus Christi",
    "2017-08-15": "Assumption Day",
    "2017-10-05": "Republic Day",
    "2017-11-01": "All Saints' Day",
    "2017-12-01": "Restoration of Independence",
    "2017-12-08": "Immaculate Conception",
    "2017-12-25": "Christmas Day",
}

# group-versus-transient classification of the source's market segments:
# 'Groups' is the contracted group segment; the rest is individual/transient
# business, except aviation crew, complimentary and undefined records, which are
# neither and are kept separate instead of being forced into either class.
SEGMENT_GROUP = {
    "Groups": "Group",
    "Corporate": "Transient",
    "Direct": "Transient",
    "Offline TA/TO": "Transient",
    "Online TA": "Transient",
    "Aviation": "Other",
    "Complementary": "Other",
    "Undefined": "Other",
}

# surrogate-key column names of the conformed dimensions
KEY_NAMES = {"dim_room_type": "RoomTypeKey",
             "dim_market_segment": "MarketSegmentKey",
             "dim_customer_type": "CustomerTypeKey",
             "dim_deposit_type": "DepositTypeKey",
             "dim_channel": "DistributionChannelKey"}

CLEANING_RULES = {
    "negative_adr": "ADR < 0 (the paper reports a minimum of -6.38 at H1); a negative "
                    "rate is a data error and would corrupt every revenue KPI",
    "extreme_adr": "ADR > EUR 1,000 per night (the paper reports a maximum of 5,400 at H2); "
                   "a transparent cap at ~10x a typical city ADR",
    "impossible_party": "more than 20 adults (the paper reports a maximum of 55 at H1) or "
                        "zero guests of any kind; party size cannot be zero or implausibly large",
    "zero_nights": "zero total nights (day-use or data error): the booking produces no "
                   "room-night and therefore cannot enter a booking-night fact",
}

TABLES = ["dim_date", "dim_hotel", "dim_room_type", "dim_market_segment",
          "dim_customer_type", "dim_deposit_type", "dim_channel",
          "fact_room_night", "fact_daily_occupancy"]
VIEWS = ["v_booking", "v_daily_hotel", "v_kpi_monthly", "v_kpi_season"]

VIEW_DDL = """
-- one row per booking: the booking-level attributes that are repeated on every
-- booking-night row in the fact, plus nights and revenue totals.  The fact
-- carries real calendar dates as well as YYYYMMDD keys, so the view is
-- self-contained and callers never do arithmetic on date keys (which is wrong
-- across month boundaries, and fails for dates outside dim_date's span).
CREATE OR REPLACE VIEW v_booking AS
SELECT BookingId,
       ANY_VALUE(HotelKey)               AS HotelKey,
       ANY_VALUE(ReservedRoomTypeKey)    AS RoomTypeKey,
       ANY_VALUE(MarketSegmentKey)       AS MarketSegmentKey,
       ANY_VALUE(CustomerTypeKey)        AS CustomerTypeKey,
       ANY_VALUE(DepositTypeKey)         AS DepositTypeKey,
       ANY_VALUE(DistributionChannelKey) AS DistributionChannelKey,
       ANY_VALUE(ArrivalDateKey)         AS ArrivalDateKey,
       ANY_VALUE(BookingDateKey)         AS BookingDateKey,
       ANY_VALUE(CancelDateKey)          AS CancelDateKey,
       ANY_VALUE(ArrivalDate)            AS ArrivalDate,
       ANY_VALUE(BookingDate)            AS BookingDate,
       ANY_VALUE(CancelDate)             AS CancelDate,
       ANY_VALUE(IsCanceled)             AS IsCanceled,
       ANY_VALUE(BookingStatus)          AS BookingStatus,
       ANY_VALUE(ADR)                    AS ADR,
       ANY_VALUE(LeadTime)               AS LeadTime,
       ANY_VALUE(Adults)                 AS Adults,
       ANY_VALUE(Children)               AS Children,
       ANY_VALUE(Babies)                 AS Babies,
       COUNT(*)                          AS Nights,
       SUM(RevenueBooked)                AS RevenueBooked,
       SUM(RevenueRealised)              AS RevenueRealised
FROM fact_room_night
GROUP BY BookingId;

-- hotel x night: sold rooms and revenue against capacity, with the three KPIs
CREATE OR REPLACE VIEW v_daily_hotel AS
WITH occ AS (
    SELECT HotelKey, DateKey, SUM(RoomsSold) AS RoomsSold, ANY_VALUE(Capacity) AS Capacity
    FROM fact_daily_occupancy GROUP BY 1, 2
), rev AS (
    SELECT HotelKey, DateKey, SUM(RevenueRealised) AS Revenue
    FROM fact_room_night GROUP BY 1, 2
)
SELECT o.HotelKey, o.DateKey, o.RoomsSold, o.Capacity,
       COALESCE(r.Revenue, 0)                            AS Revenue,
       o.RoomsSold::DOUBLE / NULLIF(o.Capacity, 0)       AS Occupancy,
       COALESCE(r.Revenue, 0) / NULLIF(o.RoomsSold, 0)   AS ADR,
       COALESCE(r.Revenue, 0) / NULLIF(o.Capacity, 0)    AS RevPAR
FROM occ o
JOIN dim_date d ON d.DateKey = o.DateKey AND d.InModelWindow = 1
LEFT JOIN rev r ON r.HotelKey = o.HotelKey AND r.DateKey = o.DateKey;

-- hotel x month: ratio-of-sums KPIs (never AVG of pre-computed rates)
CREATE OR REPLACE VIEW v_kpi_monthly AS
SELECT h.HotelCode, h.HotelName, d.Year, d.Month AS MonthNo,
       printf('%04d-%02d', d.Year, d.Month)                    AS Month,
       CAST(SUM(v.RoomsSold) AS BIGINT)                        AS RoomNights,
       CAST(SUM(v.Capacity) AS BIGINT)                         AS RoomNightsAvailable,
       SUM(v.Revenue)                                          AS Revenue,
       SUM(v.Revenue) / NULLIF(SUM(v.RoomsSold), 0)            AS ADR,
       SUM(v.RoomsSold)::DOUBLE / NULLIF(SUM(v.Capacity), 0)   AS Occupancy,
       SUM(v.Revenue) / NULLIF(SUM(v.Capacity), 0)             AS RevPAR
FROM v_daily_hotel v
JOIN dim_hotel h USING (HotelKey)
JOIN dim_date d USING (DateKey)
GROUP BY 1, 2, 3, 4, 5;

-- hotel x season: the baseline inputs of M4 (ADR) and M5 (occupancy, ADR, RevPAR)
CREATE OR REPLACE VIEW v_kpi_season AS
SELECT h.HotelCode, d.Season,
       CAST(SUM(v.RoomsSold) AS BIGINT)                        AS RoomNights,
       CAST(SUM(v.Capacity) AS BIGINT)                         AS RoomNightsAvailable,
       SUM(v.Revenue)                                          AS Revenue,
       SUM(v.Revenue) / NULLIF(SUM(v.RoomsSold), 0)            AS ADR,
       SUM(v.RoomsSold)::DOUBLE / NULLIF(SUM(v.Capacity), 0)   AS Occupancy,
       SUM(v.Revenue) / NULLIF(SUM(v.Capacity), 0)             AS RevPAR
FROM v_daily_hotel v
JOIN dim_hotel h USING (HotelKey)
JOIN dim_date d USING (DateKey)
GROUP BY 1, 2;
"""


# ----------------------------------------------------------------------
# Extract + source audit
# ----------------------------------------------------------------------
def extract(data_dir: Path) -> pd.DataFrame:
    frames = []
    for code, fname in (("H1", "H1.csv"), ("H2", "H2.csv")):
        df = pd.read_csv(data_dir / fname, dtype={"Agent": str, "Company": str})
        df["HotelCode"] = code
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    print(f"[extract] {len(raw):,} bookings read (H1 40,060 + H2 79,330 expected)")
    return raw


def profile_source(raw: pd.DataFrame) -> dict:
    """Audit the raw extract before any rule runs (recorded in the summary)."""
    nights = raw["StaysInWeekendNights"] + raw["StaysInWeekNights"]
    prof = {"rows": int(len(raw)), "hotels": {}}
    for code, g in raw.groupby("HotelCode"):
        prof["hotels"][code] = {
            "rows": int(len(g)),
            "cancelled": int(g["IsCanceled"].sum()),
            "cancellation_rate": round(float(g["IsCanceled"].mean()), 4),
            "avg_lead_time": round(float(g["LeadTime"].mean()), 2),
            "max_stay_nights": int((g["StaysInWeekendNights"]
                                    + g["StaysInWeekNights"]).max()),
        }
    prof["missing"] = {c: int(raw[c].isna().sum())
                       for c in ("Children", "Agent", "Company", "Country")}
    prof["anomalies"] = {
        "negative_adr": int((raw["ADR"] < 0).sum()),
        "adr_gt_1000": int((raw["ADR"] > 1000).sum()),
        "adults_gt_20": int((raw["Adults"] > 20).sum()),
        "zero_guests": int(((raw["Adults"] + raw["Children"].fillna(0)
                             + raw["Babies"]) == 0).sum()),
        "zero_nights": int((nights == 0).sum()),
        "exact_duplicate_rows": int(raw.drop(columns=["HotelCode"]).duplicated().sum()),
    }
    prof["window"] = {
        "arrival_min_year": int(raw["ArrivalDateYear"].min()),
        "arrival_max_year": int(raw["ArrivalDateYear"].max()),
    }
    return prof


# ----------------------------------------------------------------------
# Cleaning (each rule logs the number of rows it removes)
# ----------------------------------------------------------------------
def clean(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    n0 = len(df)

    # fixed-width string fields in the source (room types, segments, ...) carry
    # trailing spaces -- strip every string column first
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].str.strip()

    # 'NA' strings in numeric columns -> missing
    df["Children"] = pd.to_numeric(df["Children"], errors="coerce").fillna(0).astype(int)

    # Rule 1: negative ADR (paper: minimum ADR is -6.38 at H1)
    m = df["ADR"] < 0
    log["negative_adr"] = int(m.sum())
    df = df[~m]

    # Rule 2: extreme ADR outliers (paper: maximum ADR is 5,400 at H2).
    # Transparent cap at 1,000 EUR/night -- ~10x the typical city-hotel ADR.
    m = df["ADR"] > 1000
    log["extreme_adr"] = int(m.sum())
    df = df[~m]

    # Rule 3: impossible party sizes (paper: maximum 55 adults at H1) and
    # bookings with zero guests of any kind
    m = (df["Adults"] > 20) | ((df["Adults"] + df["Children"] + df["Babies"]) == 0)
    log["impossible_party"] = int(m.sum())
    df = df[~m]

    # Rule 4: stays with zero total nights (day-use / data errors; they generate
    # no room-nights, so they are excluded from the facts and logged)
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    m = nights == 0
    log["zero_nights"] = int(m.sum())
    df = df[~m]

    log["rows_in"] = n0
    log["rows_out"] = len(df)
    print(f"[clean] {n0:,} -> {len(df):,} bookings "
          f"(removed: neg-ADR {log['negative_adr']}, extreme-ADR {log['extreme_adr']}, "
          f"party {log['impossible_party']}, zero-nights {log['zero_nights']})")
    return df


# ----------------------------------------------------------------------
# Transform
# ----------------------------------------------------------------------
def transform_dates(df: pd.DataFrame) -> pd.DataFrame:
    """(1) date assembly."""
    month_num = {m: i + 1 for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"])}
    df["ArrivalMonthNum"] = df["ArrivalDateMonth"].map(month_num)
    df["ArrivalDate"] = pd.to_datetime(
        dict(year=df["ArrivalDateYear"], month=df["ArrivalMonthNum"],
             day=df["ArrivalDateDayOfMonth"]), errors="coerce")
    bad = df["ArrivalDate"].isna().sum()
    if bad:
        raise ValueError(f"{bad} bookings have an unparseable arrival date")
    df["ReservationStatusDate"] = pd.to_datetime(df["ReservationStatusDate"], errors="coerce")
    df["BookingDate"] = df["ArrivalDate"] - pd.to_timedelta(df["LeadTime"], unit="D")
    df["DepartureDate"] = df["ArrivalDate"] + pd.to_timedelta(
        df["StaysInWeekendNights"] + df["StaysInWeekNights"], unit="D")
    # booking identity is assigned here, BEFORE stay explosion, so every
    # booking-night of the same booking shares one BookingId
    df["BookingId"] = df["HotelCode"] + "_" + df.index.astype(str)
    return df


def explode_stays(df: pd.DataFrame) -> pd.DataFrame:
    """(2) stay explosion: one row per booking per night of the stay."""
    nights = (df["StaysInWeekendNights"] + df["StaysInWeekNights"]).astype(int)
    parts = []
    for k in range(1, int(nights.max()) + 1):
        sel = df[nights >= k]
        p = sel[[c for c in df.columns]].copy()
        p["StayNight"] = k
        p["StayDate"] = p["ArrivalDate"] + pd.to_timedelta(k - 1, unit="D")
        parts.append(p)
    fn = pd.concat(parts, ignore_index=True)
    print(f"[explode] {len(df):,} bookings -> {len(fn):,} booking-nights")
    return fn


def build_dims(con: duckdb.DuckDBPyConnection, fn: pd.DataFrame, hotels: pd.DataFrame):
    """(3) surrogate keys for the seven conformed dimensions."""
    # dim_date: span of all stay nights (dense)
    d0, d1 = fn["StayDate"].min().normalize(), fn["StayDate"].max().normalize()
    dates = pd.DataFrame({"StayDate": pd.date_range(d0, d1, freq="D")})
    dates["DateKey"] = dates["StayDate"].dt.strftime("%Y%m%d").astype(int)
    dates["Year"] = dates["StayDate"].dt.year
    dates["Quarter"] = (dates["StayDate"].dt.month - 1) // 3 + 1
    dates["Month"] = dates["StayDate"].dt.month
    dates["MonthName"] = dates["StayDate"].dt.strftime("%B")
    dates["Day"] = dates["StayDate"].dt.day
    dates["DayOfWeek"] = dates["StayDate"].dt.day_of_week       # 0 = Monday
    dates["DayName"] = dates["StayDate"].dt.strftime("%A")
    dates["WeekOfYear"] = dates["StayDate"].dt.isocalendar().week.astype(int)
    dates["IsWeekend"] = (dates["DayOfWeek"] >= 5).astype(int)
    dates["Season"] = dates["Month"].map(SEASON_BY_MONTH)
    holiday_name = dates["StayDate"].dt.strftime("%Y-%m-%d").map(PORTUGAL_HOLIDAYS)
    dates["HolidayName"] = holiday_name
    dates["IsHoliday"] = holiday_name.notna().astype(int)
    dates["InModelWindow"] = (dates["DateKey"] <= DATA_END).astype(int)
    dates = dates.rename(columns={"StayDate": "Date"})
    dates["Date"] = dates["Date"].dt.date          # store as DATE, not timestamp
    con.register("dim_date", dates)

    con.register("dim_hotel", hotels)
    for name, col in (("dim_room_type", "ReservedRoomType"),
                      ("dim_market_segment", "MarketSegment"),
                      ("dim_customer_type", "CustomerType"),
                      ("dim_deposit_type", "DepositType"),
                      ("dim_channel", "DistributionChannel")):
        vals = sorted(fn[col].dropna().unique())
        dim = pd.DataFrame({col: vals, KEY_NAMES[name]: range(1, len(vals) + 1)})
        if name == "dim_market_segment":
            dim["SegmentGroup"] = dim[col].map(SEGMENT_GROUP).fillna("Other")
            dim["IsGroup"] = (dim["SegmentGroup"] == "Group").astype(int)
        con.register(name, dim)
    return dates


def estimate_capacity(fn: pd.DataFrame) -> pd.DataFrame:
    """(5) capacity estimation: max rooms sold on any single night after warm-up.

    The dataset has no total-rooms attribute, so capacity is estimated per hotel
    as the maximum number of rooms sold on any single night, counted after a
    warm-up window (documented limitation: occupancy may be overstated; the
    data never observes genuine overbooking).
    """
    kept = fn[fn["IsCanceled"] == 0]
    per_night = kept.groupby(["HotelCode", "StayDate"]).size().rename("RoomsSold").reset_index()
    after = per_night[per_night["StayDate"] > WARMUP_END]
    cap = after.groupby("HotelCode")["RoomsSold"].max()
    hotels = pd.DataFrame({
        "HotelKey": [1, 2],
        "HotelCode": ["H1", "H2"],
        "HotelName": ["Resort Hotel (Algarve)", "City Hotel (Lisbon)"],
        "City": ["Algarve", "Lisbon"],
        "CapacityEstimate": [int(cap.get("H1", 0)), int(cap.get("H2", 0))],
        "CapacityBasis": ["max nightly rooms sold after warm-up",
                          "max nightly rooms sold after warm-up"],
        "WarmupEnd": [pd.Timestamp(WARMUP_END).date()] * 2,
    })
    print(f"[capacity] H1 = {cap.get('H1', 0)} rooms, H2 = {cap.get('H2', 0)} rooms "
          f"(max nightly rooms sold after {WARMUP_END})")
    return hotels


def build_facts(con: duckdb.DuckDBPyConnection, fn: pd.DataFrame, cap: pd.DataFrame):
    """(2/3/4) booking-night fact + dense daily-occupancy snapshot."""
    # (4) booked vs realised revenue: the rate is what the booking promised for
    # that night; realised revenue is zero when the booking was cancelled
    fn = fn.copy()
    fn["RevenueBooked"] = fn["ADR"]
    fn["RevenueRealised"] = np.where(fn["IsCanceled"] == 0, fn["ADR"], 0.0)
    # the source's reservation status is kept as a degenerate attribute so the
    # cancellation gate and no-show analysis stay traceable to the raw record
    fn["BookingStatus"] = fn["ReservationStatus"]
    # booking-window attributes carried on every booking-night row:
    # the arrival date, the booking date and the cancellation date (when
    # cancelled) -- the basis for M4's cutoff-based show-up estimation
    fn["ArrivalDateKey"] = fn["ArrivalDate"].dt.strftime("%Y%m%d").astype(int)
    fn["BookingDateKey"] = fn["BookingDate"].dt.strftime("%Y%m%d").astype(int)
    fn["CancelDateKey"] = fn["ReservationStatusDate"].dt.strftime("%Y%m%d").astype("Int64")
    fn.loc[fn["IsCanceled"] == 0, "CancelDateKey"] = pd.NA
    # calendar dates as well as the YYYYMMDD keys: booking and cancellation
    # dates can fall outside dim_date's span, and callers must be able to do
    # date arithmetic without joining a dimension that may not cover them
    fn["ArrivalDate"] = fn["ArrivalDate"].dt.date
    fn["BookingDate"] = fn["BookingDate"].dt.date
    fn["CancelDate"] = fn["ReservationStatusDate"].dt.date
    fn.loc[fn["IsCanceled"] == 0, "CancelDate"] = pd.NA

    dims = {"ReservedRoomType": "dim_room_type", "MarketSegment": "dim_market_segment",
            "CustomerType": "dim_customer_type", "DepositType": "dim_deposit_type",
            "DistributionChannel": "dim_channel"}
    for col, dim in dims.items():
        keys = con.execute(f"SELECT {col} AS v, {KEY_NAMES[dim]} AS k FROM {dim}").fetchall()
        fn[col + "Key"] = fn[col].map(dict(keys))
    hotel_keys = dict(zip(cap["HotelCode"], cap["HotelKey"]))
    fn["HotelKey"] = fn["HotelCode"].map(hotel_keys)
    fn["DateKey"] = fn["StayDate"].dt.strftime("%Y%m%d").astype(int)

    fact_room_night = fn[[
        "HotelKey", "DateKey", "ReservedRoomTypeKey", "MarketSegmentKey",
        "CustomerTypeKey", "DepositTypeKey", "DistributionChannelKey",
        "IsCanceled", "BookingStatus", "ADR", "RevenueBooked", "RevenueRealised",
        "LeadTime", "Adults", "Children", "Babies", "StayNight", "BookingId",
        "ArrivalDateKey", "BookingDateKey", "CancelDateKey",
        "ArrivalDate", "BookingDate", "CancelDate",
    ]]
    con.register("fact_room_night", fact_room_night)

    # dense snapshot: every (hotel, date, room type observed at that hotel), zero-sale nights included
    kept = fn[fn["IsCanceled"] == 0]
    sold = kept.groupby(["HotelCode", "StayDate", "ReservedRoomType"]).size().rename("RoomsSold").reset_index()
    types = fn.groupby("HotelCode")["ReservedRoomType"].unique().to_dict()
    grid = []
    for code, tlist in types.items():
        dts = pd.date_range(fn["StayDate"].min().normalize(),
                            fn["StayDate"].max().normalize(), freq="D")
        for d in dts:
            for t in tlist:
                grid.append((code, d, t))
    grid = pd.DataFrame(grid, columns=["HotelCode", "StayDate", "ReservedRoomType"])
    snap = grid.merge(sold, how="left", on=["HotelCode", "StayDate", "ReservedRoomType"])
    snap["RoomsSold"] = snap["RoomsSold"].fillna(0).astype(int)
    snap["HotelKey"] = snap["HotelCode"].map(hotel_keys)
    snap["StayDate"] = snap["StayDate"].dt.date     # store as DATE, not timestamp
    snap["DateKey"] = snap["StayDate"].map(lambda d: int(d.strftime("%Y%m%d")))
    room_keys = dict(con.execute("SELECT ReservedRoomType AS v, RoomTypeKey AS k FROM dim_room_type").fetchall())
    snap["RoomTypeKey"] = snap["ReservedRoomType"].map(room_keys)
    capmap = dict(zip(cap["HotelCode"], cap["CapacityEstimate"]))
    snap["Capacity"] = snap["HotelCode"].map(capmap)      # hotel-level estimate (documented)
    con.register("fact_daily_occupancy", snap)
    print(f"[facts] fact_room_night: {len(fact_room_night):,} rows; "
          f"fact_daily_occupancy: {len(snap):,} rows (dense)")


# ----------------------------------------------------------------------
# Quality gates -- six assertions, each returning observed vs expected
# ----------------------------------------------------------------------
def quality_gates(con: duckdb.DuckDBPyConnection,
                  clean_df: pd.DataFrame) -> list:
    gates = []

    def add(no: int, name: str, passed: bool, observed, expected, detail: str = ""):
        gates.append({"gate_no": no, "gate_name": name, "passed": bool(passed),
                      "observed": str(observed), "expected": str(expected),
                      "detail": detail})
        print(f"  gate {no} {name}: {'PASS' if passed else 'FAIL'} "
              f"(observed {observed} / expected {expected})")

    print("[gates] running 6 quality assertions")

    # 1. referential integrity: no orphan foreign keys, across every dimension
    #    of both fact tables (not just date and hotel)
    orphan = con.execute("""
        SELECT
          (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_date d
             ON f.DateKey = d.DateKey WHERE d.DateKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_hotel h
             ON f.HotelKey = h.HotelKey WHERE h.HotelKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_room_type r
             ON f.ReservedRoomTypeKey = r.RoomTypeKey WHERE r.RoomTypeKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_market_segment s
             ON f.MarketSegmentKey = s.MarketSegmentKey WHERE s.MarketSegmentKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_customer_type c
             ON f.CustomerTypeKey = c.CustomerTypeKey WHERE c.CustomerTypeKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_deposit_type p
             ON f.DepositTypeKey = p.DepositTypeKey WHERE p.DepositTypeKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_channel ch
             ON f.DistributionChannelKey = ch.DistributionChannelKey
             WHERE ch.DistributionChannelKey IS NULL)
        + (SELECT COUNT(*) FROM fact_daily_occupancy o LEFT JOIN dim_date d
             ON o.DateKey = d.DateKey WHERE d.DateKey IS NULL)
        + (SELECT COUNT(*) FROM fact_daily_occupancy o LEFT JOIN dim_hotel h
             ON o.HotelKey = h.HotelKey WHERE h.HotelKey IS NULL)
        + (SELECT COUNT(*) FROM fact_daily_occupancy o LEFT JOIN dim_room_type r
             ON o.RoomTypeKey = r.RoomTypeKey WHERE r.RoomTypeKey IS NULL)
    """).fetchone()[0]
    add(1, "referential integrity", orphan == 0, f"{orphan} orphans", "0 orphans",
        "all 7 dimensions enforced on both facts")

    # 2. row-count and grain reconciliation: every clean booking appears once,
    #    every booking-night is unique, and the explosion preserved total nights
    n_fact = con.execute("SELECT COUNT(DISTINCT BookingId) FROM fact_room_night").fetchone()[0]
    dup_keys = con.execute("""
        SELECT COUNT(*) FROM (
          SELECT BookingId, StayNight FROM fact_room_night
          GROUP BY 1, 2 HAVING COUNT(*) > 1)""").fetchone()[0]
    fact_nights = con.execute("SELECT COUNT(*) FROM fact_room_night").fetchone()[0]
    expected_nights = int((clean_df["StaysInWeekendNights"]
                           + clean_df["StaysInWeekNights"]).sum())
    book_resid, night_resid = n_fact - len(clean_df), fact_nights - expected_nights
    add(2, "row-count & grain reconciliation",
        book_resid == 0 and night_resid == 0 and dup_keys == 0,
        f"bookings {book_resid:+d}, room-nights {night_resid:+d}, duplicate keys {dup_keys}",
        "0 / 0 / 0",
        f"{n_fact:,} bookings, {fact_nights:,} room-nights, (BookingId, StayNight) unique")

    # 3. cancellation consistency: the source identity IsCanceled = status in
    #    {Canceled, No-Show} holds in the source and survives into the fact
    src_mismatch = int((clean_df["IsCanceled"] !=
                        clean_df["ReservationStatus"].isin(["Canceled", "No-Show"]).astype(int)).sum())
    fact_status = con.execute("""
        SELECT COUNT(*) FROM (
          SELECT BookingId, MAX(IsCanceled) AS c,
                 MAX(CASE WHEN BookingStatus IN ('Canceled', 'No-Show') THEN 1 ELSE 0 END) AS s
          FROM fact_room_night GROUP BY 1) WHERE c <> s""").fetchone()[0]
    facts = con.execute("SELECT BookingId, MAX(IsCanceled) AS c FROM fact_room_night "
                        "GROUP BY 1").fetch_df()
    expected = clean_df.set_index("BookingId")["IsCanceled"]
    joined = facts.set_index("BookingId")["c"]
    missing = expected.index.difference(joined.index).size
    value_mismatch = int((expected.reindex(joined.index) != joined).sum())
    add(3, "cancellation consistency",
        src_mismatch == 0 and fact_status == 0 and missing == 0 and value_mismatch == 0,
        f"source {src_mismatch}, fact {fact_status}, missing {missing}, value {value_mismatch}",
        "0 / 0 / 0 / 0",
        "IsCanceled = Canceled + No-Show, per booking")

    # 4. revenue reconciliation: booked - cancelled = realised, per hotel, and
    #    the warehouse total equals the source's ADR x nights for kept stays
    resid = con.execute("""
        SELECT h.HotelCode,
               SUM(f.RevenueBooked)
                 - SUM(CASE WHEN f.IsCanceled = 1 THEN f.RevenueBooked ELSE 0 END)
                 - SUM(f.RevenueRealised) AS residual,
               SUM(f.RevenueRealised) AS realised
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        GROUP BY 1 ORDER BY 1""").fetchall()
    src_rev = (clean_df.assign(nights=clean_df["StaysInWeekendNights"]
                                      + clean_df["StaysInWeekNights"])
               .query("IsCanceled == 0")
               .groupby("HotelCode")
               .apply(lambda g: float((g["ADR"] * g["nights"]).sum()), include_groups=False)
               .to_dict())
    max_resid = max(abs(float(r[1])) for r in resid) if resid else 0.0
    max_src_diff = max(abs(float(r[2]) - src_rev.get(r[0], 0.0)) for r in resid) if resid else 0.0
    add(4, "revenue reconciliation", max_resid < 0.01 and max_src_diff < 0.01,
        f"max residual EUR {max_resid:.6f}, vs source EUR {max_src_diff:.6f}",
        "0.000000",
        "booked - cancelled = realised, and warehouse = source, per hotel")

    # 5. capacity assertion: rooms sold never exceeds the estimate on any night,
    #    and the estimate equals the maximum observed nightly occupancy
    over = con.execute("""
        SELECT COUNT(*) FROM (
          SELECT HotelKey, DateKey, SUM(RoomsSold) AS s, ANY_VALUE(Capacity) AS c
          FROM fact_daily_occupancy GROUP BY 1, 2 HAVING s > c)""").fetchone()[0]
    cap_check = con.execute("""
        SELECT h.HotelCode, MAX(s.rooms) AS observed_max, ANY_VALUE(h.CapacityEstimate) AS estimate
        FROM (SELECT HotelKey, DateKey, SUM(RoomsSold) AS rooms
              FROM fact_daily_occupancy GROUP BY 1, 2) s
        JOIN dim_hotel h USING (HotelKey)
        GROUP BY 1 ORDER BY 1""").fetchall()
    cap_ok = all(int(r[1]) == int(r[2]) for r in cap_check)
    add(5, "capacity assertion", over == 0 and cap_ok,
        f"{over} over-capacity nights; max {[r[1] for r in cap_check]} vs estimate "
        f"{[r[2] for r in cap_check]}", "0 nights; equal",
        "rooms sold <= capacity, and capacity = max observed after warm-up")

    # 6. density check: the grid actually contains a row for every
    #    (hotel, date, room type), including zero-sale nights -- and no duplicates
    actual = con.execute("SELECT COUNT(*) FROM fact_daily_occupancy").fetchone()[0]
    n_days = con.execute("SELECT COUNT(DISTINCT DateKey) FROM fact_daily_occupancy").fetchone()[0]
    types_per_hotel = con.execute("""
        SELECT COUNT(DISTINCT RoomTypeKey) FROM fact_daily_occupancy GROUP BY HotelKey""").fetchall()
    expected_grid = int(n_days * sum(r[0] for r in types_per_hotel))
    dup_grid = con.execute("""
        SELECT COUNT(*) FROM (
          SELECT HotelKey, DateKey, RoomTypeKey FROM fact_daily_occupancy
          GROUP BY 1, 2, 3 HAVING COUNT(*) > 1)""").fetchone()[0]
    zero_rows = con.execute("SELECT COUNT(*) FROM fact_daily_occupancy "
                            "WHERE RoomsSold = 0").fetchone()[0]
    add(6, "density check",
        actual == expected_grid and dup_grid == 0 and zero_rows > 0,
        f"{actual:,} rows (grid {expected_grid:,}), duplicate keys {dup_grid}, "
        f"zero-sale rows {zero_rows:,}", f"{expected_grid:,} rows, 0 duplicates, >0 zero-sale",
        f"{n_days} dates x {sum(r[0] for r in types_per_hotel)} hotel-room-type combinations")

    return gates


# ----------------------------------------------------------------------
# Views, audit tables, schema dump
# ----------------------------------------------------------------------
def create_views(con: duckdb.DuckDBPyConnection) -> None:
    for stmt in [s.strip() for s in VIEW_DDL.split(";") if s.strip()]:
        con.execute(stmt)
    print(f"[views] created {len(VIEWS)} shared analytical views: {', '.join(VIEWS)}")


def write_audit(con: duckdb.DuckDBPyConnection, run_id: int,
                duration: float, gates: list, log: dict,
                raw: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    """Persist the audit tables and return the KPI block of the run."""
    n_nights = con.execute("SELECT COUNT(*) FROM fact_room_night").fetchone()[0]
    n_snapshot = con.execute("SELECT COUNT(*) FROM fact_daily_occupancy").fetchone()[0]
    passed = sum(g["passed"] for g in gates)

    con.execute("""
        CREATE OR REPLACE TABLE etl_run (
            run_id BIGINT, run_at TIMESTAMP, source VARCHAR,
            rows_raw BIGINT, rows_clean BIGINT,
            booking_nights BIGINT, snapshot_rows BIGINT,
            gates_passed INTEGER, gates_total INTEGER,
            duration_s DOUBLE, status VARCHAR)""")
    con.execute("INSERT INTO etl_run VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [run_id, datetime.now(timezone.utc), "H1.csv + H2.csv (Antonio et al. 2019)",
                 len(raw), len(clean_df), n_nights, n_snapshot,
                 passed, len(gates), round(duration, 2),
                 "PASS" if passed == len(gates) else "FAIL"])

    con.execute("""
        CREATE OR REPLACE TABLE dq_gate_result (
            run_id BIGINT, gate_no INTEGER, gate_name VARCHAR, passed BOOLEAN,
            observed VARCHAR, expected VARCHAR, detail VARCHAR)""")
    for g in gates:
        con.execute("INSERT INTO dq_gate_result VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [run_id, g["gate_no"], g["gate_name"], g["passed"],
                     g["observed"], g["expected"], g["detail"]])

    con.execute("""
        CREATE OR REPLACE TABLE cleaning_rule (
            run_id BIGINT, rule VARCHAR, rows_removed BIGINT, rationale VARCHAR)""")
    for rule, rationale in CLEANING_RULES.items():
        con.execute("INSERT INTO cleaning_rule VALUES (?, ?, ?, ?)",
                    [run_id, rule, int(log.get(rule, 0)), rationale])

    # KPI block: ratio-of-sums from the published views
    bookings = dict(con.execute("""
        SELECT h.HotelCode, COUNT(*)
        FROM v_booking b JOIN dim_hotel h USING (HotelKey)
        GROUP BY 1""").fetchall())
    kpis = con.execute("""
        SELECT h.HotelCode,
               SUM(o.RoomsSold) AS room_nights,
               SUM(o.Capacity) AS room_nights_available,
               SUM(o.Revenue) AS revenue,
               SUM(o.Revenue) / NULLIF(SUM(o.RoomsSold), 0) AS adr,
               SUM(o.RoomsSold)::DOUBLE / NULLIF(SUM(o.Capacity), 0) AS occupancy,
               SUM(o.Revenue) / NULLIF(SUM(o.Capacity), 0) AS revpar
        FROM v_daily_hotel o JOIN dim_hotel h USING (HotelKey)
        GROUP BY 1 ORDER BY 1""").fetchall()
    return {r[0]: {"bookings": int(bookings[r[0]]), "room_nights": int(r[1]),
                   "room_nights_available": int(r[2]),
                   "revenue": round(float(r[3]), 2), "adr": round(float(r[4]), 2),
                   "occupancy": round(float(r[5]), 4), "revpar": round(float(r[6]), 2)}
            for r in kpis}


def dump_schema(con: duckdb.DuckDBPyConnection, path: Path) -> None:
    """Export the DDL of the complete published warehouse (tables + views)."""
    tables = [r[0] for r in con.execute("""
        SELECT table_name FROM duckdb_tables()
        WHERE database_name = current_database() AND schema_name = 'main'""").fetchall()]
    order = {name: i for i, name in enumerate(
        TABLES + ["etl_run", "dq_gate_result", "cleaning_rule",
                  "model_catalog", "fact_scenario_run"])}
    tables.sort(key=lambda t: order.get(t, len(order)))
    views = [r[0] for r in con.execute("""
        SELECT view_name FROM duckdb_views()
        WHERE database_name = current_database() AND schema_name = 'main'""").fetchall()]
    lines = ["-- Hotel RM DSS warehouse schema",
             "-- generated by etl.py -- do not edit by hand", ""]
    for t in tables:
        cols = con.execute(f"DESCRIBE {t}").fetchall()
        body = ",\n".join(f"    {c[0]:<28} {c[1]}" for c in cols)
        lines.append(f"CREATE TABLE {t} (\n{body}\n);\n")
    for v in sorted(views):
        row = con.execute("SELECT sql FROM duckdb_views() WHERE view_name = ?",
                          [v]).fetchone()
        if row and row[0]:
            lines.append(row[0].strip().rstrip(";") + ";\n")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[schema] {path} ({len(tables)} tables, {len(views)} views)")


# ----------------------------------------------------------------------
# MBMS preservation (a warehouse refresh must not erase the run history)
# ----------------------------------------------------------------------
def _preserve_mbms(db_path: Path) -> Path | None:
    if not db_path.exists():
        return None
    prev = db_path.with_name(db_path.stem + ".prev.duckdb")
    if prev.exists():
        prev.unlink()
    shutil.copy2(db_path, prev)
    return prev


def _restore_mbms(con: duckdb.DuckDBPyConnection, prev: Path | None) -> None:
    import mbms  # the MBMS owns its table definitions

    mbms.init_mbms(con)
    if prev is None:
        print("[mbms] catalog initialised (fresh warehouse)")
        return
    try:
        con.execute(f"ATTACH '{prev.as_posix()}' AS prevdb (READ_ONLY)")
        has_runs = con.execute("""
            SELECT COUNT(*) FROM duckdb_tables()
            WHERE database_name = 'prevdb' AND table_name = 'fact_scenario_run'""").fetchone()[0]
        n = 0
        if has_runs:
            con.execute("""
                INSERT INTO fact_scenario_run
                (run_id, model_id, scenario_name, params, result, headline_kpi, run_at)
                SELECT run_id, model_id, scenario_name, params, result, headline_kpi, run_at
                FROM prevdb.fact_scenario_run""")
            n = con.execute("SELECT COUNT(*) FROM fact_scenario_run").fetchone()[0]
        has_cat = con.execute("""
            SELECT COUNT(*) FROM duckdb_tables()
            WHERE database_name = 'prevdb' AND table_name = 'model_catalog'""").fetchone()[0]
        if has_cat:
            con.execute("""
                UPDATE model_catalog
                SET metrics = p.metrics
                FROM prevdb.model_catalog p
                WHERE model_catalog.model_id = p.model_id AND p.metrics IS NOT NULL""")
        con.execute("DETACH prevdb")
        # rows copied from an older schema may carry NULL run ids
        mbms.backfill_run_ids(con)
        print(f"[mbms] preserved {n} prior scenario runs and the stored model metrics")
    except Exception as e:      # never let a stale MBMS block a data refresh
        print(f"[mbms] WARNING: could not restore prior runs ({e}); "
              f"previous file kept at {prev}")


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------
def run(data_dir: Path, db_path: Path) -> bool:
    t0 = time.time()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log: dict = {}
    raw = extract(data_dir)
    profile = profile_source(raw)
    clean_df = clean(raw.copy(), log)
    clean_df = transform_dates(clean_df)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    build_path = db_path.with_name(db_path.stem + ".building.duckdb")
    if build_path.exists():
        build_path.unlink()
    prev = _preserve_mbms(db_path)

    con = duckdb.connect(str(build_path))
    con.execute("SET TimeZone = 'UTC'")

    fn = explode_stays(clean_df)
    hotels = estimate_capacity(fn)
    build_dims(con, fn, hotels)
    build_facts(con, fn, hotels)

    # materialise registered frames as tables (ETL is replace-load, into a new file)
    for t in TABLES:
        con.execute(f"CREATE OR REPLACE TABLE {t} AS SELECT * FROM {t}")
    # the registered frames live in the temp schema and would shadow the tables
    # in later queries -- drop them so the gates and views read the published
    # tables, not the in-memory copies
    for t in TABLES:
        con.unregister(t)
    create_views(con)

    gates = quality_gates(con, clean_df)
    ok = all(g["passed"] for g in gates)

    run_id = 1
    summary_extra = {}
    if ok:
        run_id = int(time.time())
        summary_extra["kpis"] = write_audit(con, run_id, time.time() - t0,
                                            gates, log, raw, clean_df)
    con.close()

    if not ok:
        build_path.unlink(missing_ok=True)
        if prev is not None and prev.exists():
            prev.unlink()
        print("[abort] a quality gate failed: the published warehouse was left untouched "
              "and no partial warehouse was written")
        return False

    # atomic publish: the previous file is only replaced after all gates passed
    try:
        if db_path.exists():
            db_path.unlink()
        build_path.replace(db_path)
    except PermissionError as e:
        print(f"[publish] cannot replace {db_path} ({e}); close the app/notebook "
              f"reading it and re-run, or use --db to publish elsewhere")
        build_path.unlink(missing_ok=True)
        return False

    # audit files beside the warehouse
    log_path = db_path.parent / "cleaning_log.json"
    log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")

    con2 = duckdb.connect(str(db_path), read_only=True)
    snapshot_rows = con2.execute("SELECT COUNT(*) FROM fact_daily_occupancy").fetchone()[0]
    booking_nights = con2.execute("SELECT COUNT(*) FROM fact_room_night").fetchone()[0]
    con2.close()

    kpis = summary_extra["kpis"]
    summary = {
        "run_id": run_id,
        "started_at": started_at,
        "duration_s": round(time.time() - t0, 2),
        "source": {"files": ["H1.csv", "H2.csv"], "profile": profile,
                   "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                              for f in (data_dir / "H1.csv", data_dir / "H2.csv")}},
        "cleaning": log,
        "warehouse": {
            "bookings": sum(v["bookings"] for v in kpis.values()),
            "booking_nights": booking_nights,
            "snapshot_rows": int(snapshot_rows),
            "capacity": {"H1": int(hotels.loc[hotels.HotelCode == "H1", "CapacityEstimate"].iloc[0]),
                         "H2": int(hotels.loc[hotels.HotelCode == "H2", "CapacityEstimate"].iloc[0])},
        },
        "gates": gates,
        "kpis": kpis,
        "views": VIEWS,
        "files": {"warehouse": str(db_path), "cleaning_log": str(log_path),
                  "schema": str(db_path.parent / "schema.sql")},
    }
    summary_path = db_path.parent / "etl_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # restore the MBMS tables into the published file, then export the complete
    # schema (star schema + audit + MBMS + views)
    con3 = duckdb.connect(str(db_path))
    _restore_mbms(con3, prev)
    dump_schema(con3, db_path.parent / "schema.sql")
    con3.close()
    if prev is not None and prev.exists():
        prev.unlink()

    print(f"[load] warehouse at {db_path}; cleaning log at {log_path}; "
          f"summary at {summary_path}")
    for code, k in summary_extra["kpis"].items():
        print(f"  {code}: {k['bookings']:,} bookings, {k['room_nights']:,} room-nights, "
              f"EUR {k['revenue']:,.0f} revenue, ADR EUR {k['adr']:.2f}, "
              f"occupancy {100 * k['occupancy']:.1f}%, RevPAR EUR {k['revpar']:.2f}")
    print(f"[done] {len(gates)} gates PASS in {time.time() - t0:.1f}s")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--db", default="warehouse/hotel_rm.duckdb")
    args = ap.parse_args()
    success = run(Path(args.data_dir), Path(args.db))
    sys.exit(0 if success else 1)
