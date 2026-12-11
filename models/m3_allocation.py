"""
M3 -- week allocation by mixed-integer programming (static, risk). Version 1.1.

Question: several groups ask for rooms in the same week and not all of them
fit -- which groups should come first, and what is one room worth each night?

Every night d and every group g are valued exactly as in M2 (D13, D18):
  u_g      = rooms_g x a_g       rooms the group really uses (a_g = share of
                                 group bookings still on the books that many
                                 days ahead that finally arrived, as in M2)
  used_d   = sum_{g on d} u_g z_g
  f_d(x)   = E[min(D_d, C - x)],  D_d ~ N(mu_d, sigma^2)  (M2's per-night inputs)
  value    = sum_g rate_g u_g n_g z_g + sum_d p_d f_d(used_d)

  max  value
  s.t. used_d <= C                              (hotel, every night)
       sum_{g of type t on d} u_g z_g <= K_t     (a group's room type)
       z_g in {0,1}
f_d is concave, so it enters the MILP as its tangent lines at every whole
room (T_d <= f_d(x_k) + f_d'(x_k)(used_d - x_k)); the chosen set is then
re-valued with f_d exactly.

For each group the lowest worthwhile rate is the M2 floor given the other
chosen groups:  X_g = sum_d p_d [f_d(used_d^{-g}) - f_d(used_d^{-g} + u_g)] / (u_g n_g).
One group alone in the week therefore gets exactly the M2 floor (EV5).
A room on night d is worth  p_d x P(D_d > C - used_d)  (the slope of f_d).
"""

import math

import numpy as np
import pandas as pd
import pulp
from scipy import stats

import models.m1_forecast as m1
import models.m2_littlewood as m2

HOTEL_KEY = {"H1": 1, "H2": 2}
QUIET_VALUE = 0.5   # EUR: a room worth less than this is "plenty of rooms"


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


def _emin(mu: float, sigma: float, x: float) -> float:
    return m2.expected_min_classic(mu, sigma, x)


def _nights_of(o: dict) -> list[str]:
    a = pd.Timestamp(o["arrival"])
    return [(a + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(int(o["nights"]))]


def _value(nights: list[dict], sigma: float, C: int, used: dict) -> float:
    """Expected individual-guest revenue of the week for given group use."""
    return sum(n["p_H"] * _emin(n["mu"], sigma, C - used.get(n["date"], 0.0)) for n in nights)


def run(con, params: dict) -> dict:
    hotel = params["hotel"]
    start = pd.Timestamp(params["start_date"])
    end = pd.Timestamp(params["end_date"])
    offers = params["offers"]
    pickup_override = params.get("pickup_override")

    if start > end:
        raise ValueError(
            "The end date must be on or after the start date of the window.")
    if not offers:
        raise ValueError("Add at least one offer before optimising the week.")
    if start <= m2.SIM_TODAY and pickup_override is None:
        raise ValueError(
            f"Pick a week that starts after today ({m2.SIM_TODAY:%Y-%m-%d}).")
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

    K = _per_type_capacity(con, hotel)
    for i, o in enumerate(offers):
        if o.get("room_type") is not None and o["room_type"] not in K:
            raise ValueError(
                f"Offer {i + 1} asks for room type {o['room_type']!r}, which has "
                f"no capacity history at {hotel} (known types: {', '.join(sorted(K))}).")

    n_nights = (end - start).days + 1
    si = m2.stay_inputs(con, hotel, start.strftime("%Y-%m-%d"), n_nights)
    nights, sigma, C = si["nights"], si["sigma"], si["capacity"]
    dates = [n["date"] for n in nights]

    # the rooms each group really uses (same as M2)
    G = len(offers)
    used_by, pick = [], []
    for o in offers:
        if pickup_override is not None:
            a = float(pickup_override)
        else:
            ahead = (pd.Timestamp(o["arrival"]) - m2.SIM_TODAY).days
            a = m2.group_pickup(con, hotel, ahead)["share"]
        pick.append(a)
        used_by.append(float(o["rooms"]) * a)

    # ---- MILP: choose the groups --------------------------------------
    prob = pulp.LpProblem("allocation", pulp.LpMaximize)
    z = {i: pulp.LpVariable(f"z_{i}", cat="Binary") for i in range(G)}
    T = {d: pulp.LpVariable(f"T_{d.replace('-', '')}", lowBound=0) for d in dates}
    on = {d: [i for i, o in enumerate(offers) if d in _nights_of(o)] for d in dates}
    prob += (pulp.lpSum(float(o["rate"]) * used_by[i] * int(o["nights"]) * z[i]
                        for i, o in enumerate(offers))
             + pulp.lpSum(n["p_H"] * T[n["date"]] for n in nights))
    for n in nights:
        d = n["date"]
        used = pulp.lpSum(used_by[i] * z[i] for i in on[d])
        prob += used <= C, f"capH_{d.replace('-', '')}"
        mu = n["mu"]
        for k in range(0, C):                       # tangents at every whole room
            fk = _emin(mu, sigma, C - k)
            slope = -stats.norm.sf((C - k - mu) / sigma)   # d f / d x at x = k
            prob += T[d] <= fk + slope * (used - k)
        types = {offers[i].get("room_type") for i in on[d]} - {None}
        for t in types:
            prob += (pulp.lpSum(used_by[i] * z[i] for i in on[d]
                                if offers[i].get("room_type") == t) <= float(K[t]),
                     f"capT_{d.replace('-', '')}_{t}")
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"M3 status: {pulp.LpStatus[prob.status]}")
    chosen = [i for i in range(G) if z[i].value() > 0.5]

    def use_of(sel) -> dict:
        u = {d: 0.0 for d in dates}
        for i in sel:
            for d in _nights_of(offers[i]):
                u[d] += used_by[i]
        return u

    def fits(sel) -> bool:
        u = use_of(sel)
        if any(v > C + 1e-9 for v in u.values()):
            return False
        for d in dates:
            for t in {offers[i].get("room_type") for i in sel} - {None}:
                if sum(used_by[i] for i in sel if offers[i].get("room_type") == t
                       and d in _nights_of(offers[i])) > float(K[t]) + 1e-9:
                    return False
        return True

    def total(sel) -> float:
        return (sum(float(offers[i]["rate"]) * used_by[i] * int(offers[i]["nights"]) for i in sel)
                + _value(nights, sigma, C, use_of(sel)))

    # ---- per-group floor given the other chosen groups -----------------
    offer_rows = []
    for i, o in enumerate(offers):
        others = [j for j in chosen if j != i]
        base = use_of(others)
        if not fits(others + [i]):
            floor = None
        else:
            lost = 0.0
            for n in nights:
                d = n["date"]
                if d in _nights_of(o):
                    lost += n["p_H"] * (_emin(n["mu"], sigma, C - base[d])
                                        - _emin(n["mu"], sigma, C - base[d] - used_by[i]))
            floor = round(float(max(0.0, lost / (used_by[i] * int(o["nights"])))), 2)
        offer_rows.append({
            "offer": o, "accepted": i in chosen,
            "revenue": round(float(o["rate"]) * used_by[i] * int(o["nights"]), 0),
            "expected_rooms_used": round(used_by[i], 1),
            "pickup_share": round(pick[i], 4),
            "min_rate": floor,
            "fits_with_chosen": fits(others + [i]),
        })

    # ---- value of one room each night, with the chosen groups ----------
    u_star = use_of(chosen)
    night_rows = []
    for n in nights:
        d = n["date"]
        free = C - u_star[d]
        value = n["p_H"] * stats.norm.sf((free - n["mu"]) / sigma)
        night_rows.append({
            "date": d, "room_value": round(float(value), 2),
            "forecast_rooms": round(n["mu"], 1),
            "individual_rate": round(n["p_H"], 2),
            "group_rooms": round(u_star[d], 1),
            "quiet": bool(value < QUIET_VALUE)})

    Z = total(chosen)
    group_rev = sum(r["revenue"] for r in offer_rows if r["accepted"])
    warnings = [w for w in [si["forecast_warning"]] if w]
    return {
        "model_id": "M3",
        "hotel": hotel,
        "window": [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")],
        "optimal_revenue": round(float(Z), 0),
        "group_revenue": round(float(group_rev), 0),
        "individual_revenue": round(float(Z - group_rev), 0),
        "offers": offer_rows,
        "accepted_ids": chosen,
        "nights_detail": night_rows,
        "bid_prices": [{"date": r["date"], "bid_price": r["room_value"]}
                       for r in night_rows if not r["quiet"]],
        "capacity": int(C),
        "forecast_method": si["forecast_method"],
        "headline_kpi": round(float(Z), 0),
        "warnings": warnings,
    }


def best_by_enumeration(con, params: dict) -> tuple[list[int], float]:
    """Every subset of offers valued exactly (for tests and evaluation; n small)."""
    offers = params["offers"]
    best, best_val = [], -math.inf
    for mask in range(1 << len(offers)):
        sel = [i for i in range(len(offers)) if mask >> i & 1]
        val = _subset_value(con, params, sel)
        if val is not None and val > best_val + 1e-6:
            best, best_val = sel, val
    return best, best_val


def _subset_value(con, params: dict, sel: list[int]) -> float | None:
    """Exact expected week revenue when exactly the offers in `sel` are taken
    (None when they do not fit)."""
    start = pd.Timestamp(params["start_date"])
    end = pd.Timestamp(params["end_date"])
    hotel = params["hotel"]
    offers = params["offers"]
    si = m2.stay_inputs(con, hotel, start.strftime("%Y-%m-%d"), (end - start).days + 1)
    nights, sigma, C = si["nights"], si["sigma"], si["capacity"]
    K = _per_type_capacity(con, hotel)
    used = {n["date"]: 0.0 for n in nights}
    by_type: dict = {}
    grp = 0.0
    for i in sel:
        o = offers[i]
        if params.get("pickup_override") is not None:
            a = float(params["pickup_override"])
        else:
            a = m2.group_pickup(con, hotel, (pd.Timestamp(o["arrival"]) - m2.SIM_TODAY).days)["share"]
        u = float(o["rooms"]) * a
        grp += float(o["rate"]) * u * int(o["nights"])
        for d in _nights_of(o):
            used[d] += u
            if o.get("room_type") is not None:
                by_type[(d, o["room_type"])] = by_type.get((d, o["room_type"]), 0.0) + u
    if any(v > C + 1e-9 for v in used.values()):
        return None
    if any(v > float(K[t]) + 1e-9 for (d, t), v in by_type.items()):
        return None
    return grp + _value(nights, sigma, C, used)
