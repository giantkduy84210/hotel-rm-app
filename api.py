"""
Hotel RM DSS -- FastAPI backend.

Wraps the existing model registry (mbms.run_model) and warehouse queries
into REST endpoints for the Next.js frontend. Zero model logic here --
every computation delegates to the same modules the Streamlit app uses.
"""

import calendar
import json
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import mbms
import models.m1_forecast as m1
import models.m2_littlewood as m2
import models.m3_allocation as m3
import models.m4_overbooking as m4


# DuckDB allows one read-write connection at a time; a model run while the
# dashboard is fetching would otherwise 500. Serialise every request that
# touches the database (queries are milliseconds; a model run is sub-second).
_DB_LOCK = threading.Lock()


def db_guard():
    with _DB_LOCK:
        yield


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialise the MBMS tables at startup (and backfill legacy NULL run
    ids, so the history page shows a stable id for every logged run)."""
    con = get_db_rw()
    try:
        mbms.init_mbms(con)
    finally:
        con.close()
    yield


app = FastAPI(
    title="Hotel RM DSS API",
    version="1.0",
    lifespan=lifespan,
    dependencies=[Depends(db_guard)],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = ROOT / "warehouse" / "hotel_rm.duckdb"
DATA_END = 20170831


def get_db():
    """Read-only connection for dashboard/OLAP queries."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("SET TimeZone = 'UTC'")
    return con


def get_db_rw():
    """Read-write connection for model execution (init_mbms creates tables)."""
    con = duckdb.connect(str(DB_PATH))
    con.execute("SET TimeZone = 'UTC'")
    return con


def require_hotel(con, hotel: str) -> None:
    """404 (not 500) for an unknown hotel code, with a plain message."""
    row = con.execute(
        "SELECT HotelCode FROM dim_hotel WHERE HotelCode = ?", [hotel]).fetchone()
    if row is None:
        con.close()
        raise HTTPException(404, f"Unknown hotel code: {hotel}")


# ─── GET /health ─────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {"status": "ok", "models": 5, "warehouse": str(DB_PATH)}


# ─── GET /api/hotels ─────────────────────────────────────────
@app.get("/api/hotels")
def hotels():
    con = get_db()
    rows = con.execute("""
        SELECT HotelCode, HotelName, City, CapacityEstimate, WarmupEnd
        FROM dim_hotel ORDER BY HotelCode""").fetchall()
    con.close()
    return [
        {"code": r[0], "name": r[1], "city": r[2],
         "capacity": r[3], "warmup_end": str(r[4])}
        for r in rows]


# ─── GET /api/dashboard/{hotel} ──────────────────────────────
@app.get("/api/dashboard/{hotel}")
def dashboard(hotel: str, window: Optional[str] = None):
    """KPIs over the canonical window (default) or a manager's period cut:
    window='ytd' = the data's current year to date (Jan-Aug 2017),
    window='month' = the data's last complete month (Aug 2017)."""
    con = get_db()
    require_hotel(con, hotel)
    start = {"ytd": 20170101, "month": 20170801}.get(window or "", 0)
    kpis = con.execute("""
        SELECT SUM(f.RevenueRealised)::DOUBLE,
               SUM(CASE WHEN f.IsCanceled = 0 THEN f.ADR ELSE 0 END)
                 / NULLIF(SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END), 0),
               SUM(f.IsCanceled = 0)::DOUBLE,
               AVG(CASE WHEN f.IsCanceled = 1 THEN 1.0 ELSE 0.0 END)
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        WHERE h.HotelCode = ? AND f.DateKey <= ? AND f.DateKey >= ?""",
        [hotel, DATA_END, start]).fetchone()
    cap = con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                      [hotel]).fetchone()[0]
    nights = con.execute("""
        SELECT COUNT(DISTINCT o.DateKey) FROM fact_daily_occupancy o
        JOIN dim_hotel h USING (HotelKey)
        WHERE h.HotelCode = ? AND o.DateKey <= ? AND o.DateKey >= ?""",
        [hotel, DATA_END, start]).fetchone()[0]

    monthly = con.execute("""
        SELECT strftime(d.Date, '%Y-%m') AS month,
               SUM(f.RevenueRealised) AS revenue,
               SUM(f.RevenueRealised) / NULLIF(SUM(f.IsCanceled = 0), 0) AS adr
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ? AND d.DateKey >= ?
        GROUP BY 1 ORDER BY 1""", [hotel, DATA_END, start]).fetch_df()

    segments = con.execute("""
        SELECT s.MarketSegment AS segment, SUM(f.RevenueRealised) AS revenue
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND f.DateKey <= ? AND f.DateKey >= ?
        GROUP BY 1 ORDER BY 2 DESC""", [hotel, DATA_END, start]).fetch_df()

    occupancy = con.execute("""
        SELECT d.Date,
               SUM(o.RoomsSold) AS rooms, ANY_VALUE(o.Capacity) AS capacity
        FROM fact_daily_occupancy o
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ? AND d.DateKey >= ?
        GROUP BY d.Date ORDER BY d.Date""", [hotel, DATA_END, start]).fetch_df()

    con.close()
    return {
        "kpis": {
            "revenue": round(kpis[0] or 0, 0),
            "adr": round(kpis[1] or 0, 2),
            "occupancy_pct": round(100 * (kpis[2] or 0) / (cap * nights), 1),
            "cancellation_pct": round(100 * (kpis[3] or 0), 1),
            "capacity": cap, "nights": nights,
        },
        "monthly": monthly.to_dict(orient="records"),
        "segments": segments.to_dict(orient="records"),
        "occupancy": [
            {"date": str(r.Date), "rooms": int(r.rooms), "capacity": int(r.capacity)}
            for r in occupancy.itertuples()],
    }


# ─── OLAP Explorer endpoints (star-schema operations) ────────
# NOTE: /api/olap/cube must be declared BEFORE /api/olap/{hotel},
# otherwise FastAPI would route it into the {hotel} path parameter.

@app.get("/api/olap/cube")
def olap_cube():
    """Dice sub-cube across all hotels: hotel × month-of-year × year,
    room-nights and revenue. Small by construction (2 × 12 × 3 rows), so the
    frontend filters the multiselects client-side exactly like the old
    Streamlit tab."""
    con = get_db()
    rows = con.execute("""
        SELECT h.HotelCode AS hotel, d.Month AS month, d.Year AS year,
               SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END) AS room_nights,
               ROUND(SUM(f.RevenueRealised), 0) AS revenue
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        WHERE d.DateKey <= ?
        GROUP BY 1, 2, 3 ORDER BY 1, 2, 3""", [DATA_END]).fetchall()
    con.close()
    return {"rows": [
        {"hotel": r[0], "month": int(r[1]), "year": int(r[2]),
         "room_nights": int(r[3] or 0), "revenue": round(r[4] or 0, 0)}
        for r in rows]}


@app.get("/api/olap/{hotel}/rollup")
def olap_rollup(
    hotel: str,
    level: str = "month",
    measure: str = "revenue",
    segments: Optional[str] = None,
    room_types: Optional[str] = None,
):
    """Roll-up: the booking-night fact aggregated along the time hierarchy
    (day → month → quarter → year) for one of the three measures, optionally
    filtered by market segment and room type. `segments`/`room_types` are
    comma-separated lists; omitted = all, present-but-empty = none. The
    response carries the available values so the UI can build the chips."""
    period_expr = {
        "day": "strftime(d.Date, '%Y-%m-%d')",
        "month": "strftime(d.Date, '%Y-%m')",
        "quarter": "d.Year::VARCHAR || '-Q' || CAST((d.Month - 1) // 3 + 1 AS VARCHAR)",
        "year": "d.Year::VARCHAR",
    }
    measure_expr = {
        "revenue": "SUM(f.RevenueRealised)",
        "nights": "SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END)::BIGINT",
        "adr": "ROUND(SUM(f.RevenueRealised) / NULLIF(SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END), 0), 2)",
        # revenue per available room: the revenue worked out below, divided by the rooms of the hotel
        "revpar": "SUM(f.RevenueRealised)",
    }
    if level not in period_expr:
        raise HTTPException(400, "level must be day|month|quarter|year")
    if measure not in measure_expr:
        raise HTTPException(400, "measure must be revenue|nights|adr|revpar")

    def csv_list(value: Optional[str]) -> Optional[list[str]]:
        return None if value is None else [v for v in value.split(",") if v]

    seg_list = csv_list(segments)
    type_list = csv_list(room_types)

    con = get_db()
    require_hotel(con, hotel)
    where = ["h.HotelCode = ?", "d.DateKey <= ?"]
    params: list = [hotel, DATA_END]
    empty = False
    for values, column in ((seg_list, "s.MarketSegment"),
                           (type_list, "r.ReservedRoomType")):
        if values is None:
            continue
        if not values:
            empty = True
            break
        where.append(f"{column} IN ({','.join('?' * len(values))})")
        params.extend(values)

    rows = [] if empty else con.execute(f"""
        SELECT {period_expr[level]} AS period, {measure_expr[measure]} AS value
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        JOIN dim_room_type r ON r.RoomTypeKey = f.ReservedRoomTypeKey
        WHERE {' AND '.join(where)}
        GROUP BY 1 ORDER BY 1""", params).fetchall()

    if measure == "revpar" and rows:
        cap = float(con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?", [hotel]).fetchone()[0])
        days = dict(con.execute(f"""
            SELECT {period_expr[level]} AS period, COUNT(DISTINCT d.Date)
            FROM fact_room_night f
            JOIN dim_hotel h USING (HotelKey)
            JOIN dim_date d USING (DateKey)
            WHERE h.HotelCode = ? AND d.DateKey <= ?
            GROUP BY 1""", [hotel, DATA_END]).fetchall())
        rows = [(p, round(v / (cap * days[p]), 2) if v is not None and days.get(p) else None) for p, v in rows]

    available_segments = [r[0] for r in con.execute("""
        SELECT DISTINCT s.MarketSegment
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ? ORDER BY 1""", [hotel, DATA_END]).fetchall()]
    available_room_types = [r[0] for r in con.execute("""
        SELECT DISTINCT r.ReservedRoomType
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_room_type r ON r.RoomTypeKey = f.ReservedRoomTypeKey
        JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ? ORDER BY 1""", [hotel, DATA_END]).fetchall()]
    con.close()
    return {
        "hotel": hotel, "level": level, "measure": measure,
        "segments": seg_list, "room_types": type_list,
        "available_segments": available_segments,
        "available_room_types": available_room_types,
        "rows": [{"period": r[0], "value": r[1]} for r in rows],
    }


@app.get("/api/olap/{hotel}/drilldown")
def olap_drilldown(hotel: str, month: Optional[str] = None):
    """Drill-down: one month's total decomposed into its market segments.
    Without a month, the latest month with data is used (Streamlit default)."""
    con = get_db()
    require_hotel(con, hotel)
    months = [r[0] for r in con.execute("""
        SELECT DISTINCT strftime(d.Date, '%Y-%m') AS m
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ?
        ORDER BY 1 DESC""", [hotel, DATA_END]).fetchall()]
    if not months:
        con.close()
        return {"hotel": hotel, "month": None, "months": [], "rows": []}
    if month is None:
        month = months[0]
    if month not in months:
        con.close()
        raise HTTPException(404, f"No data for month {month} at this hotel")
    rows = con.execute("""
        SELECT s.MarketSegment AS segment,
               SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END) AS room_nights,
               ROUND(SUM(f.RevenueRealised), 0) AS revenue,
               ROUND(SUM(f.RevenueRealised) / NULLIF(SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END), 0), 2) AS adr
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND strftime(d.Date, '%Y-%m') = ? AND d.DateKey <= ?
        GROUP BY 1 ORDER BY revenue DESC""", [hotel, month, DATA_END]).fetchall()
    con.close()
    return {
        "hotel": hotel, "month": month, "months": months,
        "rows": [{"segment": r[0], "room_nights": int(r[1] or 0),
                   "revenue": round(r[2] or 0, 0), "adr": r[3]} for r in rows],
    }


@app.get("/api/olap/{hotel}/slice")
def olap_slice(hotel: str, segment: Optional[str] = None, measure: str = "revenue"):
    """Slice: the fact restricted to a single market segment across the whole
    calendar, with the property totals needed for the share KPI. Without a
    segment, Direct is used (Streamlit default)."""
    if measure not in ("revenue", "nights", "adr"):
        raise HTTPException(400, "measure must be revenue|nights|adr")
    con = get_db()
    require_hotel(con, hotel)
    segs = [r[0] for r in con.execute("""
        SELECT DISTINCT s.MarketSegment FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.DateKey <= ? ORDER BY 1""", [hotel, DATA_END]).fetchall()]
    if not segs:
        con.close()
        return {"hotel": hotel, "segment": None, "available_segments": [],
                "measure": measure, "rows": [], "slice_total_nights": 0,
                "slice_total_revenue": 0, "property_total_nights": 0}
    if segment is None:
        segment = "Direct" if "Direct" in segs else segs[0]
    if segment not in segs:
        con.close()
        raise HTTPException(404, f"Unknown market segment: {segment}")
    rows = con.execute("""
        SELECT strftime(d.Date, '%Y-%m') AS month,
               SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END) AS room_nights,
               ROUND(SUM(f.RevenueRealised), 0) AS revenue,
               ROUND(SUM(f.RevenueRealised) / NULLIF(SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END), 0), 2) AS adr
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND s.MarketSegment = ? AND d.DateKey <= ?
        GROUP BY 1 ORDER BY 1""", [hotel, segment, DATA_END]).fetchall()
    total_nights = con.execute("""
        SELECT SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END)
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        WHERE h.HotelCode = ? AND f.DateKey <= ?""", [hotel, DATA_END]).fetchone()[0]
    con.close()
    return {
        "hotel": hotel, "segment": segment, "available_segments": segs,
        "measure": measure,
        "rows": [{"month": r[0], "room_nights": int(r[1] or 0),
                   "revenue": round(r[2] or 0, 0), "adr": r[3]} for r in rows],
        "slice_total_nights": int(sum(r[1] or 0 for r in rows)),
        "slice_total_revenue": round(sum(r[2] or 0 for r in rows), 0),
        "property_total_nights": int(total_nights or 0),
    }


@app.get("/api/olap/{hotel}/dice")
def olap_dice(hotel: str, year: Optional[int] = None):
    """Dice: a room-type × month-of-year revenue grid for one hotel × year,
    returned as a cross-tab plus totals for the heat-map view. The month axis
    is the demand period (1-12), pooled over that year's nights."""
    con = get_db()
    require_hotel(con, hotel)
    years = [int(r[0]) for r in con.execute("""
        SELECT DISTINCT d.Year FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ?
        ORDER BY 1""", [hotel, DATA_END]).fetchall()]
    months = list(range(1, 13))
    if not years:
        con.close()
        return {"hotel": hotel, "year": None, "available_years": years,
                "months": months, "room_types": [], "cells": [],
                "row_totals": {}, "col_totals": {}, "grand_total": 0}
    if year is None:
        year = years[-1]
    if year not in years:
        con.close()
        raise HTTPException(404, f"Year {year} has no data at this hotel")
    rows = con.execute("""
        SELECT r.ReservedRoomType AS room_type,
               d.Month AS month,
               ROUND(SUM(f.RevenueRealised), 0) AS revenue,
               SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END) AS room_nights
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_room_type r ON r.RoomTypeKey = f.ReservedRoomTypeKey
        WHERE h.HotelCode = ? AND d.Year = ? AND d.DateKey <= ?
        GROUP BY 1, 2 ORDER BY 1, 2""", [hotel, year, DATA_END]).fetchall()
    con.close()

    cells = [{"room_type": r[0], "month": int(r[1]),
              "revenue": round(r[2] or 0, 0), "room_nights": int(r[3] or 0)}
             for r in rows]
    room_types = sorted({c["room_type"] for c in cells})
    row_totals = {rt: sum(c["revenue"] for c in cells if c["room_type"] == rt)
                  for rt in room_types}
    col_totals = {m: sum(c["revenue"] for c in cells if c["month"] == m)
                  for m in months}
    return {
        "hotel": hotel, "year": year, "available_years": years,
        "months": months, "room_types": room_types, "cells": cells,
        "row_totals": row_totals, "col_totals": col_totals,
        "grand_total": round(sum(row_totals.values()), 0),
    }


# ─── GET /api/olap/{hotel} ───────────────────────────────────
@app.get("/api/olap/{hotel}")
def olap(hotel: str, level: str = "month", segment: Optional[str] = None):
    con = get_db()
    require_hotel(con, hotel)
    if level == "year":
        grp = "d.Year"
    elif level == "month":
        grp = "strftime(d.Date, '%Y-%m')"
    elif level == "month_of_year":
        grp = "CAST(d.Month AS VARCHAR)"
    else:
        raise HTTPException(400, "level must be year|month|month_of_year")

    seg_filter = "AND s.MarketSegment = ?" if segment else ""
    params = [hotel, DATA_END] + ([segment] if segment else [])
    rows = con.execute(f"""
        SELECT {grp} AS period,
               SUM(f.RevenueRealised) AS revenue,
               SUM(f.IsCanceled = 0) AS kept_nights,
               SUM(f.RevenueRealised) / NULLIF(SUM(f.IsCanceled = 0), 0) AS adr
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND d.DateKey <= ? {seg_filter}
        GROUP BY 1 ORDER BY 1""", params).fetchall()

    segs = con.execute("""
        SELECT DISTINCT s.MarketSegment FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.DateKey <= ? ORDER BY 1""", [hotel, DATA_END]).fetchall()
    con.close()
    return {
        "rows": [{"period": r[0], "revenue": round(r[1] or 0, 0),
                   "kept_nights": r[2], "adr": round(r[3] or 0, 2)} for r in rows],
        "available_segments": [s[0] for s in segs],
    }


# ─── GET /api/dashboard/{hotel}/day-of-week ──────────────────
@app.get("/api/dashboard/{hotel}/day-of-week")
def day_of_week(hotel: str, year: Optional[int] = None):
    """Average rooms sold by day of week (report Section 4.1, Q7).

    Optional `year` restricts the average to that calendar year, so the
    dashboard's year switcher can show the weekday pattern year by year.
    """
    con = get_db()
    require_hotel(con, hotel)
    year_filter = "AND d.Year = ?" if year is not None else ""
    params = [DATA_END, hotel] + ([year] if year is not None else [])
    rows = con.execute(f"""
        SELECT d.DayName, AVG(o.rooms)::DOUBLE AS avg_rooms
        FROM (SELECT HotelKey, DateKey, SUM(RoomsSold) AS rooms
              FROM fact_daily_occupancy WHERE DateKey <= ? GROUP BY 1, 2) o
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? {year_filter}
        GROUP BY 1, d.DayOfWeek ORDER BY d.DayOfWeek""", params).fetchall()
    con.close()
    return {"year": year,
            "rows": [{"day": r[0], "avg_rooms": round(r[1], 1)} for r in rows]}


# ─── GET /api/dashboard/{hotel}/group-vs-transient ──────────
@app.get("/api/dashboard/{hotel}/group-vs-transient")
def group_vs_transient(hotel: str):
    """Group vs transient revenue share by month-of-year (report Q6)."""
    con = get_db()
    require_hotel(con, hotel)
    rows = con.execute("""
        SELECT d.Month,
               SUM(CASE WHEN s.MarketSegment = 'Groups' THEN f.RevenueRealised ELSE 0 END) AS group_rev,
               SUM(f.RevenueRealised) AS total_rev
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND d.DateKey <= ?
        GROUP BY 1 ORDER BY 1""", [hotel, DATA_END]).fetchall()
    con.close()
    out = []
    for month, group_rev, total_rev in rows:
        group_rev = group_rev or 0
        total_rev = total_rev or 0
        share = 100.0 * group_rev / total_rev if total_rev else None
        out.append({
            "month": int(month),
            "month_name": calendar.month_name[int(month)],
            "group_revenue": round(group_rev, 0),
            "transient_revenue": round(total_rev - group_rev, 0),
            "total_revenue": round(total_rev, 0),
            "group_pct": round(share, 1) if share is not None else None,
            "transient_pct": round(100.0 - share, 1) if share is not None else None,
        })
    return {"rows": out}


# ─── GET /api/dashboard/{hotel}/lead-times ───────────────────
@app.get("/api/dashboard/{hotel}/lead-times")
def lead_times(hotel: str):
    """Median booking lead time by market segment (report Section 4.1, Q8)."""
    con = get_db()
    require_hotel(con, hotel)
    rows = con.execute("""
        SELECT s.MarketSegment, median(f.LeadTime) AS med_lead, COUNT(*) AS n_bookings
        FROM (SELECT BookingId, ANY_VALUE(LeadTime) AS LeadTime,
                     ANY_VALUE(MarketSegmentKey) AS MarketSegmentKey, ANY_VALUE(HotelKey) AS HotelKey
              FROM fact_room_night WHERE DateKey <= ? GROUP BY 1) f
        JOIN dim_hotel h USING (HotelKey) JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ?
        GROUP BY 1 ORDER BY 2 DESC""", [DATA_END, hotel]).fetchall()
    con.close()
    return {"rows": [
        {"segment": r[0], "median_lead_days": int(r[1]), "bookings": int(r[2])}
        for r in rows]}


# ─── GET /api/dashboard/{hotel}/showup-rates ─────────────────
@app.get("/api/dashboard/{hotel}/showup-rates")
def showup_rates(hotel: str, cutoff: int = 7):
    """Show-up probability by month-of-year at cut-off h days before arrival.

    Delegates to the exact M4 estimator (models/m4_overbooking.showup_probability)
    so the dashboard always agrees with the overbooking model. One row for
    every month 1-12; months with no on-the-books bookings at this cut-off
    carry a null rate and n = 0.
    """
    con = get_db()
    require_hotel(con, hotel)
    rows = []
    for month in range(1, 13):
        try:
            est = m4.showup_probability(con, hotel, month, cutoff)
        except ValueError:
            rows.append({
                "month": month,
                "month_name": calendar.month_name[month],
                "showup_rate": None,
                "n": 0,
            })
            continue
        rows.append({
            "month": month,
            "month_name": calendar.month_name[month],
            "showup_rate": round(est["p"], 4),
            "n": est["on_books"],
        })
    con.close()
    return {"cutoff_days": cutoff, "rows": rows}


# ─── GET /api/dashboard/{hotel}/monthly-summary ─────────────
@app.get("/api/dashboard/{hotel}/monthly-summary")
def monthly_summary(hotel: str):
    """Occupancy and ADR per month-of-year (1-12), pooled over the canonical
    window's years. Always twelve rows: the month is the demand period."""
    con = get_db()
    require_hotel(con, hotel)
    rows = con.execute("""
        SELECT MonthNo, Occupancy, ADR, RevPAR
        FROM v_kpi_month_of_year
        WHERE HotelCode = ? ORDER BY MonthNo""", [hotel]).fetchall()
    non_group = dict(con.execute("""
        SELECT d.Month, ROUND(AVG(f.ADR), 2)
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND d.DateKey <= 20170831
          AND s.MarketSegment <> 'Groups'
        GROUP BY 1""", [hotel]).fetchall())
    con.close()
    by_month = {int(r[0]): r for r in rows}
    out = []
    for month in range(1, 13):
        r = by_month.get(month)
        out.append({
            "month": month,
            "month_name": calendar.month_name[month],
            "avg_occ_pct": round(100.0 * r[1], 1) if r else None,
            "avg_adr": round(r[2], 2) if r else None,
            "revpar": round(r[3], 2) if r else None,
            "non_group_adr": non_group.get(month),
        })
    return {"rows": out}


# ─── GET /api/nights/{hotel} ─────────────────────────────────
@app.get("/api/nights/{hotel}")
def coming_nights(hotel: str, days: int = 14, walk_cost_multiple: float = 1.5):
    """The front office's list: for each of the next `days` nights, the rooms
    expected and the most bookings to hold (same calculation as M4, decided
    today, so the days ahead differ per night). Not logged as runs."""
    if hotel not in ("H1", "H2"):
        raise HTTPException(404, f"unknown hotel {hotel}")
    days = max(1, min(int(days), 31))
    con = get_db()
    try:
        C = int(con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                            [hotel]).fetchone()[0])
        fc = m1.winning_forecaster(con, hotel)
        series = m1.read_series(con, hotel)
        expected = np.asarray(fc["forecast"](series, days))
        rows, cache = [], {}
        for i in range(days):
            d = m2.SIM_TODAY + pd.Timedelta(days=i + 1)
            ahead = i + 1
            key = (d.month, ahead)
            if key not in cache:
                p = m4.showup_probability(con, hotel, d.month, ahead)["p"]
                adr = m4.month_adr(con, hotel, d.month)
                B, _ = m4.optimal_booking_limit(C, p, adr, walk_cost_multiple * adr)
                cache[key] = B
            rooms = float(max(0.0, min(expected[i], C)))
            busy = "busy" if rooms >= 0.95 * C else "quiet" if rooms < 0.7 * C else "normal"
            rows.append({"date": d.strftime("%Y-%m-%d"), "days_ahead": ahead,
                         "rooms_expected": round(rooms), "limit": int(cache[key]),
                         "over": int(cache[key]) - C, "level": busy})
        return {"hotel": hotel, "capacity": C, "today": m2.SIM_TODAY.strftime("%Y-%m-%d"),
                "nights": rows}
    finally:
        con.close()


def _arrival_share(con, hotel: str, first: str, last: str, cutoff: int = 7):
    """Of the bookings still on the books `cutoff` days before arrival, the
    share that arrived -- for arrivals between first and last (inclusive)."""
    row = con.execute("""
        SELECT COUNT(*), SUM(CASE WHEN b.IsCanceled = 0 THEN 1 ELSE 0 END)
        FROM v_booking b
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date ad ON ad.DateKey = b.ArrivalDateKey
        WHERE h.HotelCode = ? AND ad.Date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
          AND b.LeadTime >= ?
          AND (b.IsCanceled = 0 OR date_diff('day', b.CancelDate, ad.Date) < ?)""",
        [hotel, first, last, cutoff, cutoff]).fetchone()
    return (row[1] / row[0]) if row and row[0] else None


# ─── GET /api/overview/{hotel} ───────────────────────────────
@app.get("/api/overview/{hotel}")
def overview(hotel: str, full_from: float = 95):
    """The revenue manager's morning view, three questions only:
    1. last month against the same month a year earlier;
    2. the coming four weeks: how many nights will be full or busy;
    3. the coming months as they went last year: revenue per room, the share
       of revenue from groups, how many of 100 bookings held a week ahead
       arrive, and how many nights were full -- the inputs of Rate for a
       month, Group quote and Booking limits."""
    if hotel not in ("H1", "H2"):
        raise HTTPException(404, f"unknown hotel {hotel}")
    today = m2.SIM_TODAY
    _cn = coming_nights(hotel, days=28)
    nights, coming_cap = _cn["nights"], _cn["capacity"]
    con = get_db()
    try:
        def month_kpi(y, mth):
            r = con.execute("""SELECT Revenue, ADR, Occupancy, RevPAR FROM v_kpi_monthly
                               WHERE HotelCode = ? AND Year = ? AND MonthNo = ?""",
                            [hotel, y, mth]).fetchone()
            return None if r is None else {"revenue": round(r[0], 0), "adr": round(r[1], 2),
                                           "occupancy_pct": round(100 * r[2], 1),
                                           "revpar": round(r[3], 2)}
        ly, lm = today.year, today.month
        last = {"month": f"{ly:04d}-{lm:02d}", "now": month_kpi(ly, lm),
                "year_before": month_kpi(ly - 1, lm)}
        ahead = []
        for k in range(1, 5):
            d = (today + pd.offsets.MonthBegin(k))
            y0, mth = d.year - 1, d.month
            kpi = month_kpi(y0, mth)
            g = con.execute("""
                SELECT SUM(CASE WHEN s.MarketSegment = 'Groups' THEN f.RevenueRealised ELSE 0 END),
                       SUM(f.RevenueRealised)
                FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
                JOIN dim_date dd USING (DateKey)
                JOIN dim_market_segment s USING (MarketSegmentKey)
                WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND dd.Year = ? AND dd.Month = ?""",
                [hotel, y0, mth]).fetchone()
            full = con.execute("""
                SELECT COUNT(*) FROM v_daily_hotel v JOIN dim_hotel h USING (HotelKey)
                JOIN dim_date dd USING (DateKey)
                WHERE h.HotelCode = ? AND dd.Year = ? AND dd.Month = ? AND v.Occupancy >= ?""",
                [hotel, y0, mth, full_from / 100.0 - 1e-9]).fetchone()[0]
            p = m4.showup_probability(con, hotel, mth, 7)["p"]
            ahead.append({"month": f"{d.year:04d}-{mth:02d}", "last_year": kpi,
                          "group_pct": round(100 * g[0] / g[1], 1) if g and g[1] else None,
                          "arrive_per_100": round(100 * p),
                          "full_nights_last_year": int(full),
                          "days": int(d.days_in_month)})
        by_month = [{"month": int(r[0]), "this_year": None if r[1] is None else round(r[1], 2),
                     "last_year": None if r[2] is None else round(r[2], 2)}
                    for r in con.execute("""
            SELECT MonthNo, MAX(CASE WHEN Year = ? THEN RevPAR END),
                   MAX(CASE WHEN Year = ? THEN RevPAR END)
            FROM v_kpi_monthly WHERE HotelCode = ? GROUP BY 1 ORDER BY 1""",
            [today.year, today.year - 1, hotel]).fetchall()]
    finally:
        con.close()
    return {"hotel": hotel, "today": today.strftime("%Y-%m-%d"), "last_month": last,
            "by_month": by_month,
            "coming": {"nights": len(nights),
                       "full": sum(n["level"] == "busy" for n in nights),
                       "busy": sum(n["level"] == "normal" for n in nights),
                       "quiet": sum(n["level"] == "quiet" for n in nights),
                       "first_full": next((n["date"] for n in nights if n["level"] == "busy"), None),
                       "strip": [{"date": n["date"], "level": n["level"], "rooms": n["rooms_expected"]}
                                 for n in nights],
                       "capacity": int(coming_cap)},
            "months_ahead": ahead}


# ─── GET /api/arrivals-check/{hotel} ─────────────────────────
@app.get("/api/arrivals-check/{hotel}")
def arrivals_check(hotel: str, month: int, walk_cost_multiple: float = 1.5):
    """Is the booking limit for `month` set on an arrival share that still
    holds? Compares the last three months of arrivals with the same three
    months a year earlier. When guests now arrive more often (2 in 100 or
    more), returns the lower limit the recent share gives."""
    if hotel not in ("H1", "H2"):
        raise HTTPException(404, f"unknown hotel {hotel}")
    today = m2.SIM_TODAY
    first = (today - pd.offsets.MonthBegin(3)).normalize()
    if first.day != 1:
        first = first.replace(day=1)
    con = get_db()
    try:
        recent = _arrival_share(con, hotel, first.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))
        before = _arrival_share(con, hotel, (first - pd.DateOffset(years=1)).strftime("%Y-%m-%d"),
                                (today - pd.DateOffset(years=1)).strftime("%Y-%m-%d"))
        C = int(con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                            [hotel]).fetchone()[0])
        p = m4.showup_probability(con, hotel, int(month), 7)["p"]
        adr = m4.month_adr(con, hotel, int(month))
        B, _ = m4.optimal_booking_limit(C, p, adr, walk_cost_multiple * adr)
        out = {"from": first.strftime("%Y-%m-%d"), "to": today.strftime("%Y-%m-%d"),
               "recent_per_100": round(100 * recent) if recent else None,
               "year_before_per_100": round(100 * before) if before else None,
               "used_per_100": round(100 * p), "limit": int(B),
               "shifted": False, "limit_if_shift_holds": int(B)}
        if recent and before and recent - before >= 0.02:
            p2 = min(0.999, p + (recent - before))
            B2, _ = m4.optimal_booking_limit(C, p2, adr, walk_cost_multiple * adr)
            out.update({"shifted": True, "limit_if_shift_holds": int(B2)})
        return out
    finally:
        con.close()


# ─── GET /api/today ──────────────────────────────────────────
@app.get("/api/today")
def today():
    """'Today' in the app: the last night in the records. Decisions plan
    from the day after it."""
    return {"today": m2.SIM_TODAY.strftime("%Y-%m-%d"),
            "first_plan_day": (m2.SIM_TODAY + pd.Timedelta(days=1)).strftime("%Y-%m-%d")}


# ─── GET /api/m2/defaults/{hotel} ────────────────────────────
@app.get("/api/m2/defaults/{hotel}")
def m2_defaults(hotel: str, date: str):
    """The demand inputs M2 will use for an arrival date, before a run.

    Delegates to M2's own transient_inputs(), so the values the form shows
    are exactly the defaults the model would compute (p_H from the kept
    non-group ADR of the stay month, mu from M1's forecast -- one step inside
    the data, h steps ahead for a future date -- scaled by the non-group
    share, sigma from the stored M1 backtest)."""
    con = get_db()
    require_hotel(con, hotel)
    try:
        d = m2.transient_inputs(con, hotel, date)
    except (ValueError, IndexError) as e:
        raise HTTPException(422, str(e))
    finally:
        con.close()
    max_arrival = (
        pd.Timestamp(str(m1.DATA_END)) + pd.Timedelta(days=120)
    ).strftime("%Y-%m-%d")
    return {
        "hotel": hotel,
        "arrival_date": date,
        "p_H": round(d["p_H"], 2),
        "mu": round(d["mu"], 1),
        "sigma": round(d["sigma"], 1),
        "sigma_source": d["sigma_source"],
        "forecast_method": d["forecast_method"],
        "transient_share": round(d["transient_share"], 3),
        "month": d["month"],
        "month_name": d["month_name"],
        "min_arrival_date": (m2.SIM_TODAY + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        "max_arrival_date": max_arrival,
    }


# ─── GET /api/m2/curve/{hotel} ───────────────────────────────
@app.get("/api/m2/curve/{hotel}")
def m2_curve(hotel: str, date: str, p_H: Optional[float] = None, nights: int = 1):
    """Quote floor by group size for an arrival date (read-only, not logged).
    Delegates to M2's own breakeven_curve(), so every point is the floor the
    model itself would quote for that size (same nights, same pickup)."""
    con = get_db()
    require_hotel(con, hotel)
    try:
        return m2.breakeven_curve(con, hotel, date, p_H=p_H, nights=nights)
    except (ValueError, IndexError) as e:
        raise HTTPException(422, str(e))
    finally:
        con.close()


# ─── GET /api/m3/context/{hotel} ─────────────────────────────
@app.get("/api/m3/context/{hotel}")
def m3_context(hotel: str, start: str, end: str):
    """The inputs M3 will use for a week, before a run: capacity, each room
    type's cap, and for every night the expected individual rooms and the
    individual rate (the same per-night inputs as the group quote)."""
    con = get_db()
    require_hotel(con, hotel)
    try:
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        if start_ts > end_ts:
            raise ValueError("The window end must be on or after its start.")
        K = m3._per_type_capacity(con, hotel)
        si = m2.stay_inputs(con, hotel, start, (end_ts - start_ts).days + 1)
    except (ValueError, IndexError, KeyError) as e:
        raise HTTPException(422, str(e))
    finally:
        con.close()
    return {
        "hotel": hotel,
        "start_date": start,
        "end_date": end,
        "capacity": si["capacity"],
        "room_types": [{"type": t, "capacity": int(K[t])}
                       for t in sorted(K) if K[t] and float(K[t]) > 0],
        "nights": [{"date": n["date"], "forecast_rooms": round(n["mu"], 1),
                    "individual_rate": round(n["p_H"], 2)} for n in si["nights"]],
    }


# ─── POST /api/run/{model_id} ────────────────────────────────
# ─── Saved work: group requests and decisions ────────────────
# Kept in their own small file beside the warehouse, so a data refresh
# (which rebuilds hotel_rm.duckdb) never erases what staff decided.
STATE_PATH = ROOT / "warehouse" / "saved_work.json"
_state_lock = threading.Lock()


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return {"next_id": 1, "requests": [], "decisions": []}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    tmp.replace(STATE_PATH)


class GroupRequestIn(BaseModel):
    hotel: str
    name: str
    arrival: str
    nights: int
    rooms: int
    rate: float
    room_type: str = "A"
    saved_by: Optional[str] = None
    note: Optional[str] = None


class DecisionIn(BaseModel):
    hotel: str
    screen: str
    summary: str
    details: dict = {}
    saved_by: Optional[str] = None


def _new_id(state: dict) -> int:
    i = int(state.get("next_id", 1))
    state["next_id"] = i + 1
    return i


@app.get("/api/requests/{hotel}")
def list_requests(hotel: str):
    """Group requests still open, soonest arrival first (past ones drop off)."""
    today = m2.SIM_TODAY.strftime("%Y-%m-%d")
    with _state_lock:
        rows = [r for r in _load_state()["requests"]
                if r["hotel"] == hotel and r["arrival"] > today]
    return {"requests": sorted(rows, key=lambda r: (r["arrival"], r["id"]))}


@app.post("/api/requests")
def add_request(req: GroupRequestIn):
    if req.hotel not in ("H1", "H2"):
        raise HTTPException(404, f"unknown hotel {req.hotel}")
    if req.nights < 1 or req.rooms < 1 or req.rate <= 0 or not req.name.strip():
        raise HTTPException(422, "Give the group a name, at least one room and night, and a rate.")
    with _state_lock:
        state = _load_state()
        row = {"id": _new_id(state), **req.model_dump(), "name": req.name.strip(),
               "saved_at": pd.Timestamp.now().isoformat(timespec="seconds")}
        state["requests"].append(row)
        _save_state(state)
    return row


@app.delete("/api/requests/{request_id}")
def delete_request(request_id: int):
    with _state_lock:
        state = _load_state()
        before = len(state["requests"])
        state["requests"] = [r for r in state["requests"] if r["id"] != request_id]
        if len(state["requests"]) == before:
            raise HTTPException(404, "No such request.")
        # the decision written when the request was kept goes with it
        state["decisions"] = [d for d in state["decisions"]
                              if (d.get("details") or {}).get("request_id") != request_id]
        _save_state(state)
    return {"deleted": request_id}


@app.get("/api/decisions/{hotel}")
def list_decisions(hotel: str, limit: int = 20):
    """Decisions staff saved, newest first."""
    with _state_lock:
        rows = [d for d in _load_state()["decisions"] if d["hotel"] == hotel]
    return {"decisions": sorted(rows, key=lambda d: d["id"], reverse=True)[:max(1, min(limit, 200))]}


@app.post("/api/decisions")
def add_decision(req: DecisionIn):
    if req.hotel not in ("H1", "H2"):
        raise HTTPException(404, f"unknown hotel {req.hotel}")
    if not req.summary.strip():
        raise HTTPException(422, "Nothing to save.")
    with _state_lock:
        state = _load_state()
        # saving the same answer twice keeps one entry
        for d in state["decisions"]:
            if d["hotel"] == req.hotel and d["screen"] == req.screen and d["summary"] == req.summary:
                return d
        row = {"id": _new_id(state), **req.model_dump(),
               "saved_at": pd.Timestamp.now().isoformat(timespec="seconds")}
        state["decisions"].append(row)
        _save_state(state)
    return row


@app.delete("/api/decisions/{decision_id}")
def delete_decision(decision_id: int):
    with _state_lock:
        state = _load_state()
        kept = [d for d in state["decisions"] if d["id"] != decision_id]
        if len(kept) == len(state["decisions"]):
            raise HTTPException(404, "No such decision.")
        state["decisions"] = kept
        _save_state(state)
    return {"deleted": decision_id}


class RunRequest(BaseModel):
    params: dict


@app.post("/api/run/{model_id}")
def run_model_endpoint(model_id: str, req: RunRequest):
    if model_id not in ("M1", "M2", "M3", "M4", "M5"):
        raise HTTPException(404, f"Unknown model: {model_id}")
    con = get_db_rw()
    try:
        mbms.init_mbms(con)
        result = mbms.run_model(con, model_id, req.params)
        return result
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Model execution error: {e}")
    finally:
        con.close()


# ─── POST /api/mbms/trace/{model_id} ─────────────────────────
@app.post("/api/mbms/trace/{model_id}")
def mbms_trace(model_id: str, req: RunRequest):
    """Run one model through the MBMS and return what each stage did. A
    rejected request is a normal answer here (steps + error), not an HTTP error."""
    con = get_db_rw()
    steps: list = []
    try:
        mbms.init_mbms(con)
        result = mbms.run_model(con, model_id, req.params,
                                scenario_name="MBMS trace", trace=steps)
        return {"ok": True, "steps": steps, "headline_kpi": result.get("headline_kpi"),
                "error": None}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "steps": steps, "headline_kpi": None, "error": str(e)}
    finally:
        con.close()


# ─── GET /api/backtest/{hotel} ───────────────────────────────
@app.get("/api/backtest/{hotel}")
def backtest(hotel: str):
    con = get_db()
    try:
        raw = con.execute(
            "SELECT metrics FROM model_catalog WHERE model_id = 'M1'").fetchone()[0]
        if not raw:
            raise HTTPException(404, "No stored backtest; run experiments/backtest_m1.py")
        m = json.loads(raw)
        return m.get(hotel, {})
    finally:
        con.close()


# ─── GET /api/runs ───────────────────────────────────────────
_PROBE = "(r.scenario_name ILIKE '%probe%' OR r.scenario_name = 'MBMS trace')"
_SORTS = {
    "newest": "r.run_id DESC",
    "oldest": "r.run_id ASC",
    "kpi_desc": "r.headline_kpi DESC NULLS LAST, r.run_id DESC",
    "kpi_asc": "r.headline_kpi ASC NULLS LAST, r.run_id DESC",
}


def _runs_where(model_id, include_tests, source, q):
    conds, args = [], []
    if model_id:
        conds.append("r.model_id = ?")
        args.append(model_id)
    if not include_tests:
        conds.append("(r.scenario_name IS NULL OR r.scenario_name NOT IN "
                     "('test', 'contract', 'golden'))")
    if source == "mine":          # run from a screen: no scenario name
        conds.append("r.scenario_name IS NULL")
    elif source == "scenarios":   # named experiment runs, without probes/traces
        conds.append(f"r.scenario_name IS NOT NULL AND NOT {_PROBE}")
    elif source == "probes":      # internal probes and MBMS traces
        conds.append(_PROBE)
    if q:
        conds.append("r.scenario_name ILIKE ?")
        args.append(f"%{q}%")
    return (" WHERE " + " AND ".join(conds)) if conds else "", args


@app.get("/api/runs")
def list_runs(model_id: Optional[str] = None, limit: int = 50, offset: int = 0,
              include_tests: bool = False, source: str = "all",
              sort: str = "newest", q: Optional[str] = None):
    """Scenario runs. Test-suite artifacts are excluded by default; `source`
    narrows to runs from the screens, named scenarios, or probes/traces."""
    con = get_db()
    where, args = _runs_where(model_id, include_tests, source, q)
    order = _SORTS.get(sort, _SORTS["newest"])
    rows = con.execute(
        f"""SELECT r.run_id, r.model_id, r.scenario_name, r.run_at,
                   r.params, r.result, r.headline_kpi, r.model_version
            FROM fact_scenario_run r{where} ORDER BY {order} LIMIT ? OFFSET ?""",
        args + [max(1, limit), max(0, offset)]).fetchall()
    con.close()
    out = []
    for r in rows:
        try:
            params = json.loads(r[4]) if r[4] else {}
        except Exception:
            params = {}
        try:
            result = json.loads(r[5]) if r[5] else {}
        except Exception:
            result = {}
        out.append({
            "run_id": r[0], "model_id": r[1], "scenario_name": r[2],
            "run_at": str(r[3]), "params": params,
            "headline_kpi": r[6], "result_keys": list(result.keys()) if result else [],
            "model_version": r[7],
        })
    return out


@app.get("/api/runs/count")
def count_runs(model_id: Optional[str] = None, include_tests: bool = False,
               source: str = "all", q: Optional[str] = None):
    con = get_db()
    where, args = _runs_where(model_id, include_tests, source, q)
    n = con.execute(f"SELECT COUNT(*) FROM fact_scenario_run r{where}", args).fetchone()[0]
    con.close()
    return {"total": n}


# ─── GET /api/models ─────────────────────────────────────────
@app.get("/api/models/history")
def model_version_history():
    """Every released model version and what changed (real releases only)."""
    con = get_db()
    try:
        rows = con.execute("""
            SELECT model_id, version, CAST(released AS VARCHAR), change
            FROM model_version_history ORDER BY model_id, version""").fetchall()
    finally:
        con.close()
    return {"rows": [{"model_id": r[0], "version": r[1], "released": r[2],
                      "change": r[3]} for r in rows]}


@app.get("/api/models")
def model_catalog():
    con = get_db()
    rows = con.execute("""
        SELECT c.model_id, c.name, c.purpose, c.model_group, c.classification,
               c.assumptions, c.limitations, c.method, c.version,
               COUNT(r.run_id), MAX(r.run_at),
               c.how_it_works, c.plain_assumptions, c.plain_limits
        FROM model_catalog c LEFT JOIN fact_scenario_run r USING (model_id)
        GROUP BY ALL ORDER BY c.model_id""").fetchall()
    con.close()
    return [
        {"model_id": r[0], "name": r[1], "purpose": r[2],
         "model_group": r[3], "classification": r[4],
         "assumptions": r[5], "limitations": r[6],
         "method": r[7], "version": r[8],
         "runs": r[9], "last_run": r[10].isoformat() if r[10] else None,
         "how_it_works": json.loads(r[11]) if r[11] else [],
         "plain_assumptions": json.loads(r[12]) if r[12] else [],
         "plain_limits": r[13] or ""}
        for r in rows]


# ─── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
