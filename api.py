"""
Hotel RM DSS -- FastAPI backend.

Wraps the existing model registry (mbms.run_model) and warehouse queries
into REST endpoints for the Next.js frontend. Zero model logic here --
every computation delegates to the same modules the Streamlit app uses.
"""

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import duckdb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import mbms
import models.m1_forecast as m1
import models.m4_overbooking as m4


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


app = FastAPI(title="Hotel RM DSS API", version="1.0", lifespan=lifespan)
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
        SELECT d.Date, SUM(o.RoomsSold) AS rooms, ANY_VALUE(o.Capacity) AS capacity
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
    """Dice sub-cube across all hotels: hotel × season × year, room-nights
    and revenue. Small by construction (2 × 3 × 3 rows), so the frontend
    filters the multiselects client-side exactly like the old Streamlit tab."""
    con = get_db()
    rows = con.execute("""
        SELECT h.HotelCode AS hotel, d.Season AS season, d.Year AS year,
               SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END) AS room_nights,
               ROUND(SUM(f.RevenueRealised), 0) AS revenue
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        WHERE d.DateKey <= ?
        GROUP BY 1, 2, 3 ORDER BY 1, 2, 3""", [DATA_END]).fetchall()
    con.close()
    return {"rows": [
        {"hotel": r[0], "season": r[1], "year": int(r[2]),
         "room_nights": int(r[3] or 0), "revenue": round(r[4] or 0, 0)}
        for r in rows]}


@app.get("/api/olap/{hotel}/rollup")
def olap_rollup(hotel: str, level: str = "month", measure: str = "revenue"):
    """Roll-up: the booking-night fact aggregated along the time hierarchy
    (month → quarter → year) for one of the three measures."""
    period_expr = {
        "month": "strftime(d.Date, '%Y-%m')",
        "quarter": "d.Year::VARCHAR || '-Q' || CAST((d.Month - 1) // 3 + 1 AS VARCHAR)",
        "year": "d.Year::VARCHAR",
    }
    measure_expr = {
        "revenue": "ROUND(SUM(f.RevenueRealised), 0)",
        "nights": "SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END)::BIGINT",
        "adr": "ROUND(SUM(f.RevenueRealised) / NULLIF(SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END), 0), 2)",
    }
    if level not in period_expr:
        raise HTTPException(400, "level must be month|quarter|year")
    if measure not in measure_expr:
        raise HTTPException(400, "measure must be revenue|nights|adr")
    con = get_db()
    require_hotel(con, hotel)
    rows = con.execute(f"""
        SELECT {period_expr[level]} AS period, {measure_expr[measure]} AS value
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ?
        GROUP BY 1 ORDER BY 1""", [hotel, DATA_END]).fetchall()
    con.close()
    return {
        "hotel": hotel, "level": level, "measure": measure,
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
def olap_dice(hotel: str, season: Optional[str] = None, year: Optional[int] = None):
    """Dice: a room-type × month revenue grid for one hotel × season × year,
    returned as a cross-tab plus totals for the heat-map view."""
    con = get_db()
    require_hotel(con, hotel)
    dims = con.execute("""
        SELECT DISTINCT d.Season, d.Year FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ?""", [hotel, DATA_END]).fetchall()
    seasons = sorted({r[0] for r in dims})
    years = sorted({int(r[1]) for r in dims})
    if not seasons or not years:
        con.close()
        return {"hotel": hotel, "season": None, "year": None,
                "available_seasons": seasons, "available_years": years,
                "months": [], "room_types": [], "cells": [],
                "row_totals": {}, "col_totals": {}, "grand_total": 0}
    if season is None:
        season = "High" if "High" in seasons else seasons[0]
    if year is None:
        year = years[-1]
    if season not in seasons:
        con.close()
        raise HTTPException(404, f"Season {season} has no data at this hotel")
    if year not in years:
        con.close()
        raise HTTPException(404, f"Year {year} has no data at this hotel")
    rows = con.execute("""
        SELECT r.ReservedRoomType AS room_type,
               strftime(d.Date, '%Y-%m') AS month,
               ROUND(SUM(f.RevenueRealised), 0) AS revenue,
               SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END) AS room_nights
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_room_type r ON r.RoomTypeKey = f.ReservedRoomTypeKey
        WHERE h.HotelCode = ? AND d.Season = ? AND d.Year = ? AND d.DateKey <= ?
        GROUP BY 1, 2 ORDER BY 1, 2""", [hotel, season, year, DATA_END]).fetchall()
    con.close()

    cells = [{"room_type": r[0], "month": r[1],
              "revenue": round(r[2] or 0, 0), "room_nights": int(r[3] or 0)}
             for r in rows]
    months = sorted({c["month"] for c in cells})
    room_types = sorted({c["room_type"] for c in cells})
    row_totals = {rt: sum(c["revenue"] for c in cells if c["room_type"] == rt)
                  for rt in room_types}
    col_totals = {m: sum(c["revenue"] for c in cells if c["month"] == m)
                  for m in months}
    return {
        "hotel": hotel, "season": season, "year": year,
        "available_seasons": seasons, "available_years": years,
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
    elif level == "season":
        grp = "d.Season"
    else:
        raise HTTPException(400, "level must be year|month|season")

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
def day_of_week(hotel: str):
    """Average rooms sold by day of week (report Section 4.1, Q7)."""
    con = get_db()
    require_hotel(con, hotel)
    rows = con.execute("""
        SELECT d.DayName, AVG(o.rooms)::DOUBLE AS avg_rooms
        FROM (SELECT HotelKey, DateKey, SUM(RoomsSold) AS rooms
              FROM fact_daily_occupancy WHERE DateKey <= ? GROUP BY 1, 2) o
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ?
        GROUP BY 1, d.DayOfWeek ORDER BY d.DayOfWeek""", [DATA_END, hotel]).fetchall()
    con.close()
    return {"rows": [{"day": r[0], "avg_rooms": round(r[1], 1)} for r in rows]}


# ─── GET /api/dashboard/{hotel}/group-vs-transient ──────────
@app.get("/api/dashboard/{hotel}/group-vs-transient")
def group_vs_transient(hotel: str):
    """Group vs transient revenue share by season (report Section 4.1, Q6)."""
    con = get_db()
    require_hotel(con, hotel)
    rows = con.execute("""
        SELECT d.Season,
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
    for season, group_rev, total_rev in rows:
        group_rev = group_rev or 0
        total_rev = total_rev or 0
        share = 100.0 * group_rev / total_rev if total_rev else None
        out.append({
            "season": season,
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
    """Show-up probability by season at cut-off h days before arrival.

    Delegates to the exact M4 estimator (models/m4_overbooking.showup_probability)
    so the dashboard always agrees with the overbooking model.
    """
    con = get_db()
    require_hotel(con, hotel)
    rows = []
    for season in ("High", "Shoulder", "Low"):
        try:
            est = m4.showup_probability(con, hotel, season, cutoff)
        except ValueError:
            continue  # no on-the-books bookings for this season at this cut-off
        rows.append({
            "season": season,
            "n_onbooks": est["on_books"],
            "n_showed": est["kept"],
            "showup_pct": round(100.0 * est["p"], 1),
        })
    con.close()
    return {"cutoff_days": cutoff, "rows": rows}


# ─── GET /api/dashboard/{hotel}/seasonal-summary ────────────
@app.get("/api/dashboard/{hotel}/seasonal-summary")
def seasonal_summary(hotel: str):
    """Compact occupancy summary per season: average, peak and trough month."""
    con = get_db()
    require_hotel(con, hotel)
    rows = con.execute("""
        WITH daily AS (
            SELECT o.DateKey, d.Season, strftime(d.Date, '%Y-%m') AS month,
                   SUM(o.RoomsSold) AS rooms, ANY_VALUE(o.Capacity) AS capacity
            FROM fact_daily_occupancy o
            JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
            WHERE h.HotelCode = ? AND d.DateKey <= ?
            GROUP BY o.DateKey, d.Season, strftime(d.Date, '%Y-%m')
        ),
        monthly AS (
            SELECT Season, month,
                   SUM(rooms) AS rooms, SUM(capacity) AS available,
                   SUM(rooms)::DOUBLE / NULLIF(SUM(capacity), 0) AS occ
            FROM daily GROUP BY 1, 2
        )
        SELECT Season,
               ROUND(100.0 * SUM(rooms) / NULLIF(SUM(available), 0), 1) AS avg_occ,
               arg_max(month, occ) AS peak_month,
               ROUND(100.0 * MAX(occ), 1) AS peak_occ,
               arg_min(month, occ) AS trough_month,
               ROUND(100.0 * MIN(occ), 1) AS trough_occ
        FROM monthly GROUP BY 1 ORDER BY 1""", [hotel, DATA_END]).fetchall()
    con.close()
    return {"rows": [
        {"season": r[0], "avg_occ_pct": r[1], "peak_month": r[2], "peak_occ_pct": r[3],
         "trough_month": r[4], "trough_occ_pct": r[5]}
        for r in rows]}


# ─── POST /api/run/{model_id} ────────────────────────────────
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
@app.get("/api/runs")
def list_runs(model_id: Optional[str] = None, limit: int = 20,
              include_tests: bool = False):
    """Scenario runs, newest first. Test-suite artifacts (scenario_name in
    test / contract / golden) are excluded by default -- the manager's
    history screen shows decision runs, not the test log."""
    con = get_db()
    q = """
        SELECT r.run_id, r.model_id, r.scenario_name, r.run_at,
               r.params, r.result, r.headline_kpi
        FROM fact_scenario_run r"""
    conds, args = [], []
    if model_id:
        conds.append("r.model_id = ?")
        args.append(model_id)
    if not include_tests:
        conds.append("(r.scenario_name IS NULL OR r.scenario_name NOT IN "
                     "('test', 'contract', 'golden'))")
    if conds:
        q += " WHERE " + " AND ".join(conds)
    rows = con.execute(q + " ORDER BY r.run_at DESC LIMIT ?",
                       args + [limit]).fetchall()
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
        })
    return out


# ─── GET /api/models ─────────────────────────────────────────
@app.get("/api/models")
def model_catalog():
    con = get_db()
    rows = con.execute("""
        SELECT model_id, name, purpose, model_group, classification,
               assumptions, limitations, method, version
        FROM model_catalog ORDER BY model_id""").fetchall()
    con.close()
    return [
        {"model_id": r[0], "name": r[1], "purpose": r[2],
         "model_group": r[3], "classification": r[4],
         "assumptions": r[5], "limitations": r[6],
         "method": r[7], "version": r[8]}
        for r in rows]


# ─── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
