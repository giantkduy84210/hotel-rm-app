"""
Hotel RM DSS -- FastAPI backend.

Wraps the existing model registry (mbms.run_model) and warehouse queries
into REST endpoints for the Next.js frontend. Zero model logic here --
every computation delegates to the same modules the Streamlit app uses.
"""

import json
import sys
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

app = FastAPI(title="Hotel RM DSS API", version="1.0")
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
def dashboard(hotel: str):
    con = get_db()
    kpis = con.execute("""
        SELECT SUM(f.RevenueRealised)::DOUBLE,
               SUM(CASE WHEN f.IsCanceled = 0 THEN f.ADR ELSE 0 END)
                 / NULLIF(SUM(CASE WHEN f.IsCanceled = 0 THEN 1 ELSE 0 END), 0),
               SUM(f.IsCanceled = 0)::DOUBLE,
               AVG(CASE WHEN f.IsCanceled = 1 THEN 1.0 ELSE 0.0 END)
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        WHERE h.HotelCode = ?""", [hotel]).fetchone()
    cap = con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                      [hotel]).fetchone()[0]
    nights = con.execute("""
        SELECT COUNT(DISTINCT o.DateKey) FROM fact_daily_occupancy o
        JOIN dim_hotel h USING (HotelKey) WHERE h.HotelCode = ?""", [hotel]).fetchone()[0]

    monthly = con.execute("""
        SELECT strftime(d.Date, '%Y-%m') AS month,
               SUM(f.RevenueRealised) AS revenue,
               SUM(f.RevenueRealised) / NULLIF(SUM(f.IsCanceled = 0), 0) AS adr
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ?
        GROUP BY 1 ORDER BY 1""", [hotel]).fetch_df()

    segments = con.execute("""
        SELECT s.MarketSegment AS segment, SUM(f.RevenueRealised) AS revenue
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0
        GROUP BY 1 ORDER BY 2 DESC""", [hotel]).fetch_df()

    occupancy = con.execute("""
        SELECT d.Date, SUM(o.RoomsSold) AS rooms, ANY_VALUE(o.Capacity) AS capacity
        FROM fact_daily_occupancy o
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND d.DateKey <= ?
        GROUP BY d.Date ORDER BY d.Date""", [hotel, DATA_END]).fetch_df()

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


# ─── GET /api/olap/{hotel} ───────────────────────────────────
@app.get("/api/olap/{hotel}")
def olap(hotel: str, level: str = "month", segment: Optional[str] = None):
    con = get_db()
    if level == "year":
        grp = "d.Year"
    elif level == "month":
        grp = "strftime(d.Date, '%Y-%m')"
    elif level == "season":
        grp = "d.Season"
    else:
        raise HTTPException(400, "level must be year|month|season")

    seg_filter = "AND s.MarketSegment = ?" if segment else ""
    params = [hotel] + ([segment] if segment else [])
    rows = con.execute(f"""
        SELECT {grp} AS period,
               SUM(f.RevenueRealised) AS revenue,
               SUM(f.IsCanceled = 0) AS kept_nights,
               SUM(f.RevenueRealised) / NULLIF(SUM(f.IsCanceled = 0), 0) AS adr
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 {seg_filter}
        GROUP BY 1 ORDER BY 1""", params).fetchall()

    segs = con.execute("""
        SELECT DISTINCT s.MarketSegment FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? ORDER BY 1""", [hotel]).fetchall()
    con.close()
    return {
        "rows": [{"period": r[0], "revenue": round(r[1] or 0, 0),
                   "kept_nights": r[2], "adr": round(r[3] or 0, 2)} for r in rows],
        "available_segments": [s[0] for s in segs],
    }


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
def list_runs(model_id: Optional[str] = None, limit: int = 20):
    con = get_db()
    q = """
        SELECT r.run_id, r.model_id, r.scenario_name, r.run_at,
               r.params, r.result, r.headline_kpi
        FROM fact_scenario_run r"""
    if model_id:
        q += " WHERE r.model_id = ?"
        rows = con.execute(q + " ORDER BY r.run_at DESC LIMIT ?", [model_id, limit]).fetchall()
    else:
        rows = con.execute(q + " ORDER BY r.run_at DESC LIMIT ?", [limit]).fetchall()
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
