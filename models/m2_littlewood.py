"""
M2 -- Littlewood group decision (static, risk; optimisation via analytic formula).

The classical two-class rule: protect y* rooms for full-rate (transient) demand
where  P(D_H > y*) = p_L / p_H,  with D_H ~ N(mu, sigma^2) the transient demand
for the requested nights. For a fixed-size, take-it-or-leave-it group the operating
rule is the exact expected-revenue comparison: accept iff
  Delta = n * [p_L*G + p_H*E[min(D_H, C-G)] - p_H*E[min(D_H, C)]] >= 0,
with the expectations through the normal-loss function
E[min(D, x)] = mu - sigma * [phi(z) - z * (1 - Phi(z))],  z = (x-mu)/sigma.
The Littlewood protection level y* is retained as class-level context (it prices
the marginal room, not the block, so the two can disagree for large blocks).
"""

import numpy as np
import pandas as pd
from scipy import stats

import models.m1_forecast as m1

HOTEL_KEY = {"H1": 1, "H2": 2}


def _season_of(con, date) -> str:
    key = int(np.datetime64(date).astype("datetime64[D]").astype(str).replace("-", ""))
    row = con.execute("SELECT Season FROM dim_date WHERE DateKey = ?", [key]).fetchone()
    return row[0] if row else "Shoulder"


_SIGMA_CACHE: dict = {}   # hotel -> {"sigma": float, "source": "backtest" | "fallback"}


def transient_inputs(con, hotel: str, date: str) -> dict:
    """Default p_H (transient rate) and per-night mu, sigma from M1.

    mu  = M1's forecast for the night (hotel-level) x transient room share
    sigma = the pooled std of M1's forecast errors (rolling backtest),
            scaled by transient share, cached per hotel.
    """
    season = _season_of(con, date)
    row = con.execute("""
        SELECT AVG(f.ADR),            -- transient rate p_H (season mean)
               SUM(CASE WHEN s.MarketSegment <> 'Groups' THEN 1 ELSE 0 END)::DOUBLE
                 / COUNT(*)            -- transient booking share
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND d.Season = ?
          AND d.DateKey <= 20170831""",
        [hotel, season]).fetchone()
    p_H, transient_share = row[0], row[1]

    series = m1.read_series(con, hotel)
    cutoff = pd_cutoff = series.index[series.index < np.datetime64(date)][-1]
    horizon = 1
    mu = float(m1.forecast_hw(series[:pd_cutoff], horizon)[0]) * transient_share

    # cached: reuse sigma from the stored backtest (model_catalog.metrics)
    # instead of re-running a full backtest on every M2 call.
    if hotel not in _SIGMA_CACHE:
        try:
            import json as _json
            raw = con.execute(
                "SELECT metrics FROM model_catalog WHERE model_id = 'M1'").fetchone()[0]
            if raw:
                m = _json.loads(raw)
                hw_row = next((r for r in m.get(hotel, {}).get("metrics", [])
                               if r["method"] == "holt_winters"), None)
                if hw_row:
                    _SIGMA_CACHE[hotel] = {"sigma": hw_row["sigma_pooled"],
                                           "source": "backtest"}
                else:
                    _SIGMA_CACHE[hotel] = {"sigma": 26.0, "source": "fallback"}
            else:
                _SIGMA_CACHE[hotel] = {"sigma": 26.0, "source": "fallback"}
        except Exception:
            _SIGMA_CACHE[hotel] = {"sigma": 26.0, "source": "fallback"}
    sigma = _SIGMA_CACHE[hotel]
    return {"p_H": float(p_H), "mu": mu, "sigma": float(sigma["sigma"]),
            "sigma_source": sigma["source"], "season": season,
            "transient_share": float(transient_share)}


def expected_min_classic(mu: float, sigma: float, x: float) -> float:
    """E[min(D, x)] for D ~ N(mu, sigma^2), via the normal-loss function:
    E[min(D,x)] = mu - sigma * [phi(z) - z * (1 - Phi(z))],  z = (x - mu)/sigma."""
    z = (x - mu) / sigma
    return mu - sigma * (stats.norm.pdf(z) - z * stats.norm.sf(z))


def run(con, params: dict) -> dict:
    hotel = params["hotel"]
    arrival = params["arrival_date"]
    nights = int(params["nights"])
    G = int(params["rooms"])
    p_L = float(params["rate"])

    # the arrival night must have history behind it for M1's one-step forecast
    window = con.execute("""
        SELECT MIN(o.DateKey), MAX(o.DateKey) FROM fact_daily_occupancy o
        JOIN dim_hotel h USING (HotelKey) WHERE h.HotelCode = ?""",
        [hotel]).fetchone()
    first_night, last_night = window[0], window[1]
    arrival_key = int(pd.Timestamp(arrival).strftime("%Y%m%d"))
    if first_night is None or arrival_key <= int(first_night):
        raise ValueError(
            f"The arrival date must be after the first night in the data "
            f"({str(first_night)[:4]}-{str(first_night)[4:6]}-{str(first_night)[6:8]}); "
            f"pick a later date.")
    if last_night is None or arrival_key > int(last_night):
        raise ValueError(
            f"The arrival date must be on or before the last night in the data "
            f"({str(last_night)[:4]}-{str(last_night)[4:6]}-{str(last_night)[6:8]}); "
            f"the forecast needs a date inside the data window.")

    defaults = transient_inputs(con, hotel, arrival)
    p_H = float(params.get("p_H") or defaults["p_H"])
    mu = float(params.get("mu") or defaults["mu"])
    sigma = float(params.get("sigma") or defaults["sigma"])
    if p_L >= p_H:
        raise ValueError("The group rate must be below the individual-guest rate.")

    C = con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                    [hotel]).fetchone()[0]

    # protection level from the Littlewood ratio (per night, same mu/sigma) --
    # class-level context: it prices the marginal room, not the block
    y_star = mu + sigma * stats.norm.ppf(1 - p_L / p_H)
    unprotected = C - y_star

    # expected-revenue comparison: accept vs reject, per night D_H ~ N(mu, sigma^2)
    e_min_c = expected_min_classic(mu, sigma, C)          # reject: sell to transients up to C
    e_min_cg = expected_min_classic(mu, sigma, C - G)     # accept: transients get C - G
    delta_per_night = p_L * G + p_H * e_min_cg - p_H * e_min_c
    delta_total = delta_per_night * nights

    # the operating rule for a fixed-size, take-it-or-leave-it group:
    # accept iff the exact expected-revenue comparison is non-negative
    accept = delta_total >= 0

    # breakeven group rate: p_L* with delta_total = 0
    p_L_star = p_H * (e_min_c - e_min_cg) / G

    return {
        "model_id": "M2",
        "hotel": hotel,
        "arrival_date": arrival,
        "nights": nights,
        "rooms": G,
        "p_L": p_L,
        "p_H": round(p_H, 2),
        "mu": round(mu, 1),
        "sigma": round(sigma, 1),
        "capacity": C,
        "y_star": round(y_star, 1),
        "unprotected_capacity": round(unprotected, 1),
        "accept": bool(accept),
        "delta_revenue": round(delta_total, 0),
        "breakeven_rate": round(p_L_star, 2),
        "transient_share": round(defaults["transient_share"], 3),
        "season": defaults["season"],
        "headline_kpi": round(delta_total, 0),
        "warnings": [] if defaults["sigma_source"] == "backtest" else [
            "no stored M1 backtest found -- demand uncertainty (sigma) fell "
            f"back to the hard-coded {defaults['sigma']:.1f} rooms instead of "
            "the backtest's pooled error (run experiments/backtest_m1.py)"],
    }
