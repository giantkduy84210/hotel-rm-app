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


_SIGMA_CACHE: dict = {}   # hotel -> {"sigma": float, "source": "backtest" | "fallback"}


def transient_inputs(con, hotel: str, date: str) -> dict:
    """Default p_H (non-group rate) and per-night mu, sigma from M1.

    month is the month-of-year (1-12) of the arrival date; p_H is the mean
    realised ADR of kept NON-GROUP booking-nights whose stay night falls in
    that same month, pooled over the canonical window (the same definition
    the interface shows for the month's non-group rate).
    mu  = M1's forecast for the night (hotel-level) x non-group booking share
    sigma = the pooled std of M1's forecast errors (rolling backtest), used
            unscaled as a conservative hotel-level error -- it is NOT
            multiplied by the non-group share.
    """
    month = int(pd.Timestamp(date).month)
    month_name = pd.Timestamp(date).strftime("%B")
    row = con.execute("""
        WITH nights AS (
            SELECT AVG(f.ADR) AS p_h  -- kept NON-GROUP booking-nights, stay month
            FROM fact_room_night f
            JOIN dim_hotel h USING (HotelKey)
            JOIN dim_date d ON d.DateKey = f.DateKey
            JOIN dim_market_segment s ON s.MarketSegmentKey = f.MarketSegmentKey
            WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND d.Month = ?
              AND d.DateKey <= 20170831 AND s.MarketSegment <> 'Groups'
        ), bookings AS (
            SELECT SUM(CASE WHEN s.MarketSegment <> 'Groups' THEN 1 ELSE 0 END)::DOUBLE
                     / COUNT(*) AS transient_share
            FROM v_booking b
            JOIN dim_hotel h USING (HotelKey)
            JOIN dim_market_segment s USING (MarketSegmentKey)
            JOIN dim_date ad ON ad.DateKey = b.ArrivalDateKey
            WHERE h.HotelCode = ? AND b.IsCanceled = 0 AND ad.Month = ?
              AND ad.DateKey <= 20170831
        )
        SELECT p_h, transient_share FROM nights, bookings""",
        [hotel, month, hotel, month]).fetchone()
    p_H, transient_share = row[0], row[1]
    if p_H is None:
        raise ValueError(f"no kept bookings arriving in month {month} at {hotel}")

    series = m1.read_series(con, hotel)
    arrival_ts = np.datetime64(date)
    last_obs = series.index[-1]
    if arrival_ts > last_obs:
        # Future arrival: the model is a forecast, so step M1 forward to the
        # requested night instead of forcing the date back into the data.
        horizon = int((arrival_ts - last_obs) / np.timedelta64(1, "D"))
        if horizon > 120:
            raise ValueError(
                "The arrival date is more than 120 nights after the last "
                f"recorded night ({str(last_obs)[:10]}), outside M1's forecast "
                "horizon.")
        baseline = float(m1.forecast_hw(series, horizon)[-1])
    else:
        cutoff = series.index[series.index < arrival_ts][-1]
        baseline = float(m1.forecast_hw(series[:cutoff], 1)[0])
    mu = baseline * transient_share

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
            "sigma_source": sigma["source"], "month": month,
            "month_name": month_name, "transient_share": float(transient_share)}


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

    # Inside the data window M1 runs from the night before arrival; a future
    # arrival is forecast from the last recorded night, up to M1's 120-night
    # horizon.
    window = con.execute("""
        SELECT MIN(o.DateKey), MAX(o.DateKey) FROM fact_daily_occupancy o
        JOIN dim_hotel h USING (HotelKey) WHERE h.HotelCode = ?""",
        [hotel]).fetchone()
    first_night = window[0]
    last_night = m1.DATA_END
    arrival_key = int(pd.Timestamp(arrival).strftime("%Y%m%d"))
    if first_night is None or arrival_key <= int(first_night):
        raise ValueError(
            f"The arrival date must be after the first night in the data "
            f"({str(first_night)[:4]}-{str(first_night)[4:6]}-{str(first_night)[6:8]}); "
            f"pick a later date.")
    if last_night is None:
        raise ValueError("No occupancy history is available for this hotel.")
    days_ahead = (pd.Timestamp(arrival) - pd.Timestamp(str(last_night))).days
    if days_ahead > 120:
        raise ValueError(
            f"The arrival date is more than 120 nights after the last recorded "
            f"night ({str(last_night)[:4]}-{str(last_night)[4:6]}-{str(last_night)[6:8]}), "
            f"outside M1's forecast horizon.")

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
    # the block's rooms that refusing would re-sell to transients, per night
    # (x p_H and x nights this is the revenue "if we refuse")
    displaced_rooms = e_min_c - e_min_cg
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
        "displaced_rooms": round(displaced_rooms, 1),
        "breakeven_rate": round(p_L_star, 2),
        "transient_share": round(defaults["transient_share"], 3),
        "month": defaults["month"],
        "month_name": defaults["month_name"],
        "headline_kpi": round(delta_total, 0),
        "warnings": [] if defaults["sigma_source"] == "backtest" else [
            "no stored M1 backtest found -- demand uncertainty (sigma) fell "
            f"back to the hard-coded {defaults['sigma']:.1f} rooms instead of "
            "the backtest's pooled error (run experiments/backtest_m1.py)"],
    }


def breakeven_curve(con, hotel: str, date: str, sizes=None, p_H=None) -> dict:
    """Breakeven group rate for a range of group sizes, same inputs and the
    same formula as run() (p_L* = p_H * (E[min(D,C)] - E[min(D,C-G)]) / G).

    Read-only: nothing is logged to fact_scenario_run. It lets the interface
    show how the minimum acceptable rate moves with the size of the block."""
    d = transient_inputs(con, hotel, date)
    C = con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                    [hotel]).fetchone()[0]
    pH = float(p_H) if p_H else d["p_H"]
    mu, sigma = d["mu"], d["sigma"]
    sizes = sizes or [g for g in range(5, 101, 5)]
    e_c = expected_min_classic(mu, sigma, C)
    points = [{"rooms": int(g),
               "breakeven": round(float(pH * (e_c - expected_min_classic(mu, sigma, C - g)) / g), 2)}
              for g in sizes if 1 <= g < C]
    return {"hotel": hotel, "arrival_date": date, "capacity": int(C),
            "p_H": round(pH, 2), "mu": round(mu, 1), "sigma": round(sigma, 1),
            "points": points}
