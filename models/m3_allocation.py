"""
M3 -- allocation by mixed-integer linear programming (static, certainty).

max  sum_{d,t} r_{d,t} y_{d,t} + sum_g R_g z_g
s.t. y_{d,t} + sum_{g on (d,t)} u_g z_g <= K_t          (per night x type)
     sum_t y_{d,t} + sum_{g on d} u_g z_g <= C           (per night, hotel level)
     0 <= y_{d,t} <= D_hat_d * q_{t,m(d)}                 (non-group demand bound)
     z_g in {0,1}

Bid prices: the MILP is solved first for the accept/reject decision; the
accepted/rejected binaries are then fixed and the LP re-solved, whose capacity
duals are the bid prices (the marginal value of one more room-night).
"""

import numpy as np
import pandas as pd
import pulp

import models.m1_forecast as m1

HOTEL_KEY = {"H1": 1, "H2": 2}


def _per_type_capacity(con, hotel: str) -> dict:
    """K_t: max rooms sold in one night for room type t, after warm-up."""
    rows = con.execute("""
        SELECT r.ReservedRoomType, MAX(o.RoomsSold)
        FROM fact_daily_occupancy o
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_room_type r USING (RoomTypeKey)
        WHERE h.HotelCode = ? AND o.DateKey > 20150930
          AND o.DateKey <= 20170831
        GROUP BY 1""", [hotel]).fetchall()
    return dict(rows)


def _transient_rates(con, hotel: str) -> dict:
    """r_{t,m}: mean realised ADR of transient bookings per
    (room type, month-of-year 1-12)."""
    rows = con.execute("""
        SELECT r.ReservedRoomType, d.Month, AVG(f.ADR)
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_room_type r ON r.RoomTypeKey = f.ReservedRoomTypeKey
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND s.MarketSegment <> 'Groups'
          AND d.DateKey <= 20170831
        GROUP BY 1, 2""", [hotel]).fetchall()
    return {(k, int(m)): float(v) for k, m, v in rows}


def _transient_shares(con, hotel: str) -> dict:
    """q_{t,m}: non-group room-nights of room type t in month-of-year m, as a
    share of ALL room-nights (every segment) in that month.

    M1's forecast D_hat is the hotel's total rooms sold, groups included, while
    the LP's y variables are non-group sales only (groups enter through the
    offers). The non-group demand bound of type t on a night in month m is
    therefore D_hat * q_{t,m}. Summed over types, q_{t,m} is that month's
    non-group share, so the bounds can never exceed the forecast. The same
    model window as M1's series (dim_date.InModelWindow) is used."""
    rows = con.execute("""
        SELECT r.ReservedRoomType, d.Month,
               SUM(CASE WHEN s.MarketSegment <> 'Groups' THEN 1 ELSE 0 END)::DOUBLE
                   / SUM(COUNT(*)) OVER (PARTITION BY d.Month)
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_room_type r ON r.RoomTypeKey = f.ReservedRoomTypeKey
        JOIN dim_date d USING (DateKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND d.InModelWindow = 1
        GROUP BY 1, 2""", [hotel]).fetchall()
    return {(t, int(m)): float(v) for t, m, v in rows}


def _forecast_per_night(con, hotel: str, dates) -> dict:
    """D_hat_d: M1's forecast for each night of the window, with the hotel's
    winning forecasting method (the same one the Forecast screen and M2 use)."""
    method = m1.winning_forecaster(con, hotel)["forecast"]
    series = m1.read_series(con, hotel)
    first = np.datetime64(dates[0])
    if first > series.index[-1]:
        # a future week: forecast forward from the last recorded night
        horizon = int((first - series.index[-1]) / np.timedelta64(1, "D")) + len(dates) - 1
        fc = method(series, horizon)[-len(dates):]
    else:
        cutoff = series.index[series.index < first][-1]
        fc = method(series[:cutoff], len(dates))
    return {d.strftime("%Y-%m-%d"): float(v) for d, v in zip(dates, fc)}


def run(con, params: dict) -> dict:
    hotel = params["hotel"]
    start = pd.Timestamp(params["start_date"])
    end = pd.Timestamp(params["end_date"])
    offers = params["offers"]

    if start > end:
        raise ValueError(
            "The end date must be on or after the start date of the window.")
    if not offers:
        raise ValueError("Add at least one offer before optimising the week.")
    # every offer must fit inside the allocation window: an offer whose stay
    # extends past the window end would be paid for in full while occupying
    # capacity outside the modelled dates, inflating its value.
    for i, o in enumerate(offers):
        arrival = pd.Timestamp(o["arrival"])
        if not (start <= arrival <= end):
            raise ValueError(
                f"Offer {i + 1} arrives on {arrival.strftime('%Y-%m-%d')}, "
                f"outside the window {start.strftime('%Y-%m-%d')} to "
                f"{end.strftime('%Y-%m-%d')}. Move its arrival into the window "
                f"(or widen the window) and run again.")
        checkout = arrival + pd.Timedelta(days=int(o["nights"]) - 1)
        if checkout > end:
            raise ValueError(
                f"Offer {i + 1} checks out on {checkout.strftime('%Y-%m-%d')}, "
                f"after the window ends on {end.strftime('%Y-%m-%d')}. Its "
                f"rooms would occupy capacity outside the modelled dates.")

    dates = pd.date_range(start, end, freq="D")
    K = _per_type_capacity(con, hotel)
    C = con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                    [hotel]).fetchone()[0]
    # an offer for a room type with no capacity history cannot be priced or
    # capacity-constrained -- reject with a plain message instead of crashing
    for i, o in enumerate(offers):
        if o["room_type"] not in K:
            raise ValueError(
                f"Offer {i + 1} asks for room type {o['room_type']!r}, which has "
                f"no capacity history at {hotel} (known types: {', '.join(sorted(K))}).")
    shares = _transient_shares(con, hotel)
    D_hat = _forecast_per_night(con, hotel, dates)

    # rates by month-of-year of each night
    rate_cache: dict = {}
    rates = _transient_rates(con, hotel)
    # fallback = mean of the known transient rates for this hotel+month (or,
    # when the month has no rate at all, the hotel-wide mean)
    _month_rates: dict = {}
    for (t, m), v in rates.items():
        _month_rates.setdefault(m, []).append(v)
    _overall_rate = float(np.mean(list(rates.values()))) if rates else 80.0
    _rate_fallback_used: set = set()   # (room_type, month) pairs priced by the fallback
    types = sorted(t for t, v in K.items() if v and float(v) > 0)

    def rate_for(t: str, d: pd.Timestamp) -> float:
        month = int(d.month)
        if (t, month) not in rate_cache:
            rate = rates.get((t, month))
            if rate is None:
                vals = _month_rates.get(month)
                rate = float(np.mean(vals)) if vals else _overall_rate
                _rate_fallback_used.add((t, month))
            rate_cache[(t, month)] = rate
        return rate_cache[(t, month)]

    prob = pulp.LpProblem("allocation", pulp.LpMaximize)
    y = {(d.strftime("%Y-%m-%d"), t): pulp.LpVariable(f"y_{d.strftime('%Y%m%d')}_{t}", lowBound=0)
         for d in dates for t in types}
    z = {i: pulp.LpVariable(f"z_{i}", cat="Binary") for i in range(len(offers))}

    # objective
    prob += pulp.lpSum(rate_for(t, d) * y[(d.strftime("%Y-%m-%d"), t)]
                       for d in dates for t in types
                       if rate_for(t, d) > 0) \
        + pulp.lpSum(float(o["rooms"]) * int(o["nights"]) * float(o["rate"]) * z[i]
                     for i, o in enumerate(offers))

    # constraints
    cap_type, cap_hotel = {}, {}
    for d in dates:
        ds = d.strftime("%Y-%m-%d")
        cap_hotel[d] = pulp.LpConstraint(
            pulp.lpSum(y[(ds, t)] for t in types)
            + pulp.lpSum(float(o["rooms"]) * z[i] for i, o in enumerate(offers)
                         if (pd.Timestamp(o["arrival"]).date() <= d.date()
                             and d < pd.Timestamp(o["arrival"]) + pd.offsets.Day(int(o["nights"])))),
            sense=pulp.LpConstraintLE, name=f"capH_{d.strftime('%Y%m%d')}", rhs=C)
        prob += cap_hotel[d]
        for t in types:
            cap_type[(ds, t)] = pulp.LpConstraint(
                y[(ds, t)]
                + pulp.lpSum(float(o["rooms"]) * z[i] for i, o in enumerate(offers)
                              if o["room_type"] == t
                              and (pd.Timestamp(o["arrival"]).date() <= d.date()
                                   and d < pd.Timestamp(o["arrival"]) + pd.offsets.Day(int(o["nights"])))),
                sense=pulp.LpConstraintLE, name=f"capT_{d.strftime('%Y%m%d')}_{t}",
                rhs=float(K[t]))
            prob += cap_type[(ds, t)]
            # forecast demand bound
            dh = D_hat[ds] * shares.get((t, d.month), 0.0)
            prob += y[(ds, t)] <= max(dh, 0.0)

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        raise RuntimeError(f"M3 LP status: {status}")

    accepted = [i for i in range(len(offers)) if z[i].value() > 0.5]
    Z_star = pulp.value(prob.objective)

    # ---- second solve: fix z, re-solve as LP -> capacity duals = bid prices ----
    prob2 = pulp.LpProblem("allocation_fixed", pulp.LpMaximize)
    y2 = {(d.strftime("%Y-%m-%d"), t): pulp.LpVariable(f"y2_{d.strftime('%Y%m%d')}_{t}", lowBound=0)
          for d in dates for t in types}
    z2 = {i: (1 if i in accepted else 0) for i in range(len(offers))}

    prob2 += pulp.lpSum(rate_for(t, d) * y2[(d.strftime("%Y-%m-%d"), t)]
                        for d in dates for t in types if rate_for(t, d) > 0) \
        + pulp.lpSum(float(o["rooms"]) * int(o["nights"]) * float(o["rate"]) * z2[i]
                     for i, o in enumerate(offers))
    for d in dates:
        ds = d.strftime("%Y-%m-%d")
        used_h = pulp.lpSum(float(o["rooms"]) * z2[i] for i, o in enumerate(offers)
                            if (pd.Timestamp(o["arrival"]).date() <= d.date()
                                and d < pd.Timestamp(o["arrival"]) + pd.offsets.Day(int(o["nights"]))))
        con_h = pulp.LpConstraint(pulp.lpSum(y2[(ds, t)] for t in types) + used_h,
                                  sense=pulp.LpConstraintLE, name=f"capH_{d.strftime('%Y%m%d')}", rhs=C)
        prob2 += con_h
        for t in types:
            used_t = pulp.lpSum(float(o["rooms"]) * z2[i] for i, o in enumerate(offers)
                                 if o["room_type"] == t
                                 and (pd.Timestamp(o["arrival"]).date() <= d.date()
                                      and d < pd.Timestamp(o["arrival"]) + pd.offsets.Day(int(o["nights"]))))
            con_t = pulp.LpConstraint(y2[(ds, t)] + used_t, sense=pulp.LpConstraintLE,
                                      name=f"capT_{d.strftime('%Y%m%d')}_{t}", rhs=float(K[t]))
            prob2 += con_t
            dh = D_hat[ds] * shares.get((t, d.month), 0.0)
            prob2 += y2[(ds, t)] <= max(dh, 0.0)
    prob2.solve(pulp.PULP_CBC_CMD(msg=0))

    bid_prices = []
    for d in dates:
        ds = d.strftime("%Y-%m-%d")
        # The opportunity cost of a room-night is the sum of the capacity
        # duals it consumes: the hotel-level night capacity and the room-type
        # capacity (Talluri & van Ryzin's bid price).
        c_h = prob2.constraints.get(f"capH_{d.strftime('%Y%m%d')}")
        pi_hotel = c_h.pi if c_h is not None and c_h.pi is not None else 0.0
        for t in types:
            # PuLP's constraints are a name -> constraint dict; older releases
            # also offered get_constraint_by_name(), newer ones do not
            c = prob2.constraints.get(f"capT_{d.strftime('%Y%m%d')}_{t}")
            pi_type = c.pi if c is not None and c.pi is not None else 0.0
            pi = float(pi_type) + float(pi_hotel)
            if pi > 1e-6:
                bid_prices.append({"date": ds, "room_type": t,
                                   "bid_price": round(pi, 2)})

    offer_results = [
        {"offer": o, "accepted": i in accepted,
         "revenue": float(o["rooms"]) * int(o["nights"]) * float(o["rate"])}
        for i, o in enumerate(offers)]

    # Lowest rate per offer: the rate at which the whole block just becomes
    # worth taking, others unchanged (bisection on this offer's rate; the
    # decision is monotone in it). None = the block cannot be taken at any rate.
    if not params.get("_inner"):
        def _takes(i: int, rate: float) -> bool:
            trial = [dict(o) for o in offers]
            trial[i]["rate"] = rate
            res = run(con, {**params, "offers": trial, "_inner": True})
            return i in res["accepted_ids"]
        for i, row in enumerate(offer_results):
            hi = max(400.0, 3.0 * float(offers[i]["rate"]))
            if not _takes(i, hi):
                row["min_rate"] = None
                continue
            lo = 0.0
            for _ in range(9):
                mid = (lo + hi) / 2
                if _takes(i, mid):
                    hi = mid
                else:
                    lo = mid
            row["min_rate"] = round(hi, 2)

    # transient-rate fallbacks used in this run, visible instead of silent
    # A fallback only matters when the rate can enter the answer: the type has
    # non-group demand that month, or an offer of that type stays in the month.
    offer_months = {
        (o["room_type"], (pd.Timestamp(o["arrival"]) + pd.Timedelta(days=k)).month)
        for o in offers for k in range(int(o["nights"]))}
    warnings = []
    for t, m in sorted(_rate_fallback_used):
        if shares.get((t, m), 0.0) <= 0 and (t, m) not in offer_months:
            continue
        month_name = pd.Timestamp(2000, m, 1).strftime("%B")
        warnings.append(
            f"No non-group rate for room type {t} in {month_name}; using the "
            f"{month_name} average (EUR {rate_cache[(t, m)]:.2f})."
        )

    return {
        "model_id": "M3",
        "hotel": hotel,
        "window": [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")],
        "optimal_revenue": round(float(Z_star), 0),
        "offers": offer_results,
        "accepted_ids": accepted,
        "bid_prices": bid_prices,
        "headline_kpi": round(float(Z_star), 0),
        "warnings": warnings,
    }
