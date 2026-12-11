"""
M2 -- group quote (static, risk; optimisation via analytic formula). Version 1.1.

Question the desk asks: "a group wants G rooms for n nights -- what is the
lowest rate worth quoting, and at the rate they offered, how many rooms can
we give them?"  The model answers with numbers to negotiate with; it does not
accept or reject (the rate is negotiated outside the system).

For every night d of the stay, separately (displacement analysis):
  D_d ~ N(mu_d, sigma^2)   individual (non-group) demand for night d
      mu_d = the hotel's winning forecast for night d x the non-group share
             of night d's month; sigma = that method's pooled backtest error
  p_d      = the mean rate individual guests paid in night d's month
  u        = G x a, the rooms the group is expected to actually use, where
             a = share of group bookings still on the books that many days
                 before arrival that finally arrived (measured from the data)
             rooms the group gives back are resold to individual guests as
             their demand allows (they are simply not displaced)
  lost_d   = E[min(D_d, C)] - E[min(D_d, C - u)]   individual rooms displaced
  money_d  = p_d x lost_d
with E[min(D, x)] = mu - sigma [phi(z) - z (1 - Phi(z))], z = (x - mu)/sigma.

  floor_d  = money_d / u + cost - extra          the night's own floor
  floor    = sum_d money_d / (u n) + cost - extra   the rate to quote (>= 0)
  decisive night = the night with the highest floor_d
  max rooms at rate r = the largest g <= G with
      sum_d [ (r + extra - cost) g a - p_d (E[min(D_d,C)] - E[min(D_d,C - g a)]) ] >= 0
A night is quiet when the block is expected to displace less than one
individual room; on a stay of quiet nights any rate above the service cost pays.
`extra` is what the group spends beyond the room (food, meeting rooms) per
room-night; `cost` is the cost of servicing a room-night. Both default to 0.

The Littlewood protection level y* of the first night is kept for analysts.
"""

import numpy as np
import pandas as pd
from scipy import stats

import models.m1_forecast as m1

HOTEL_KEY = {"H1": 1, "H2": 2}
SIM_TODAY = pd.Timestamp(str(m1.DATA_END))   # the last recorded night: "today"
MAX_AHEAD = 120                              # forecast horizon (nights after today)
QUIET_ROOMS = 1.0   # a night is "quiet" when the block costs < 1 individual room


def check_future_month(month: int, year) -> None:
    """A plan is for a month after today (Q7); month-of-year runs without a
    year stay allowed for evaluation."""
    if year is None:
        return
    today = SIM_TODAY
    if (int(year), int(month)) <= (today.year, today.month):
        raise ValueError(
            f"Pick a month after today ({today:%d %b %Y}).")


def month_inputs(con, hotel: str, month: int) -> tuple[float, float]:
    """(p_H, non-group share) of one month-of-year, pooled over the window.

    p_H   = mean realised ADR of kept NON-GROUP booking-nights in that month
    share = non-group share of kept bookings arriving in that month."""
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
        [hotel, int(month), hotel, int(month)]).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"no kept bookings arriving in month {month} at {hotel}")
    return float(row[0]), float(row[1])


def _forecast_nights(con, hotel: str, first: pd.Timestamp, n: int, fc: dict) -> np.ndarray:
    """The winning method's forecast for nights first .. first + n - 1."""
    series = m1.read_series(con, hotel)
    first64 = np.datetime64(first)
    last_obs = series.index[-1]
    if first64 > last_obs:
        horizon = int((first64 - last_obs) / np.timedelta64(1, "D")) + n - 1
        if horizon > MAX_AHEAD + 30:
            raise ValueError(
                f"The stay ends more than {MAX_AHEAD} nights after the last "
                f"recorded night ({str(last_obs)[:10]}), outside the forecast range.")
        return np.asarray(fc["forecast"](series, horizon))[-n:]
    cutoff = series.index[series.index < first64][-1]
    return np.asarray(fc["forecast"](series[:cutoff], n))


def transient_inputs(con, hotel: str, date: str) -> dict:
    """First-night inputs (the form's defaults): p_H, mu, sigma, share."""
    fc = m1.winning_forecaster(con, hotel)
    ts = pd.Timestamp(date)
    p_H, share = month_inputs(con, hotel, ts.month)
    if ts > SIM_TODAY and (ts - SIM_TODAY).days > MAX_AHEAD:
        raise ValueError(
            f"The arrival date is more than {MAX_AHEAD} nights after today "
            f"({SIM_TODAY:%d %b %Y}): too far ahead to forecast. Pick an earlier date.")
    mu = float(_forecast_nights(con, hotel, ts, 1, fc)[0]) * share
    return {"p_H": p_H, "mu": mu, "sigma": float(fc["sigma"]),
            "sigma_source": fc["source"], "forecast_method": fc["method"],
            "forecast_warning": fc["warning"], "month": int(ts.month),
            "month_name": ts.strftime("%B"), "transient_share": share}


def group_pickup(con, hotel: str, days_ahead: int) -> dict:
    """Share of GROUP bookings still on the books `days_ahead` days before
    arrival that finally arrived (same estimator as M4, Groups segment only,
    pooled over all arrival months -- one month alone is too thin)."""
    h = max(1, int(days_ahead))
    row = con.execute("""
        SELECT COUNT(*), SUM(CASE WHEN b.IsCanceled = 0 THEN 1 ELSE 0 END)
        FROM v_booking b
        JOIN dim_hotel hh USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        JOIN dim_date ad ON ad.DateKey = b.ArrivalDateKey
        WHERE hh.HotelCode = ? AND s.MarketSegment = 'Groups'
          AND ad.InModelWindow = 1 AND b.LeadTime >= ?
          AND (b.IsCanceled = 0 OR date_diff('day', b.CancelDate, ad.Date) < ?)""",
        [hotel, h, h]).fetchone()
    on_books, arrived = int(row[0] or 0), int(row[1] or 0)
    if on_books < 100:
        raise ValueError(f"too few group bookings at {hotel} to measure pickup")
    return {"share": arrived / on_books, "on_books": on_books, "arrived": arrived,
            "days_ahead": h}


def expected_min_classic(mu: float, sigma: float, x: float) -> float:
    """E[min(D, x)] for D ~ N(mu, sigma^2), via the normal-loss function:
    E[min(D,x)] = mu - sigma * [phi(z) - z * (1 - Phi(z))],  z = (x - mu)/sigma."""
    z = (x - mu) / sigma
    return mu - sigma * (stats.norm.pdf(z) - z * stats.norm.sf(z))


def stay_inputs(con, hotel: str, arrival: str, nights: int,
                p_H=None, mu=None, sigma=None) -> dict:
    """Per-night demand and rate for the stay (overrides apply to every night)."""
    fc = m1.winning_forecaster(con, hotel)
    first = pd.Timestamp(arrival)
    dates = pd.date_range(first, periods=nights, freq="D")
    base = _forecast_nights(con, hotel, first, nights, fc)
    rows = []
    cache: dict = {}
    for d, b in zip(dates, base):
        if d.month not in cache:
            cache[d.month] = month_inputs(con, hotel, d.month)
        ph, share = cache[d.month]
        rows.append({"date": d.strftime("%Y-%m-%d"),
                     "mu": float(mu) if mu else float(b) * share,
                     "p_H": float(p_H) if p_H else ph,
                     "share": share})
    C = con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                    [hotel]).fetchone()[0]
    return {"nights": rows, "sigma": float(sigma) if sigma else float(fc["sigma"]),
            "capacity": int(C), "forecast_method": fc["method"],
            "forecast_warning": fc["warning"]}


def _displaced(night: dict, sigma: float, C: int, used: float) -> float:
    return (expected_min_classic(night["mu"], sigma, C)
            - expected_min_classic(night["mu"], sigma, C - used))


def quote(si: dict, G: int, pickup: float, extra: float = 0.0, cost: float = 0.0,
          rate: float | None = None) -> dict:
    """The quote from per-night inputs (pure function: no database)."""
    C, sigma, nights = si["capacity"], si["sigma"], si["nights"]
    n = len(nights)
    used = G * pickup
    per = []
    for nt in nights:
        lost = _displaced(nt, sigma, C, used)
        money = nt["p_H"] * lost
        per.append({"date": nt["date"], "forecast_rooms": round(float(nt["mu"]), 1),
                    "individual_rate": round(float(nt["p_H"]), 2),
                    "rooms_lost": round(float(lost), 2), "money_lost": round(float(money), 0),
                    "floor": round(float(max(0.0, money / used + cost - extra)), 2),
                    "quiet": bool(lost < QUIET_ROOMS),
                    "_money": money})
    total_money = sum(p["_money"] for p in per)
    floor = max(0.0, total_money / (used * n) + cost - extra)
    ref = sum(nt["p_H"] for nt in nights) / n
    decisive = max(per, key=lambda p: p["floor"])

    def net(g: int, r: float) -> float:
        u = g * pickup
        return sum((r + extra - cost) * u - nt["p_H"] * _displaced(nt, sigma, C, u)
                   for nt in nights)

    out = {
        "floor_rate": round(float(floor), 2),
        "reference_rate": round(ref, 2),
        "max_discount_pct": round(float(100 * (1 - floor / ref)), 1) if ref > 0 else None,
        "decisive_night": decisive["date"] if decisive["floor"] > 0 else None,
        "quiet_stay": all(p["quiet"] for p in per),
        "expected_rooms_used": round(float(used), 1),
        "displaced_rooms": round(float(sum(p["rooms_lost"] for p in per) / n), 1),
        "nights_detail": [{k: v for k, v in p.items() if k != "_money"} for p in per],
        "max_rooms_at_rate": None, "all_rooms_fit": None, "delta_revenue": None,
    }
    if rate is not None:
        best = 0
        for g in range(1, G + 1):      # net(g) is concave: feasible g form 0..g*
            if net(g, rate) >= 0:
                best = g
            else:
                break
        out["max_rooms_at_rate"] = best
        out["all_rooms_fit"] = best == G
        out["delta_revenue"] = round(float(net(G, rate)), 0)
    return out


def run(con, params: dict) -> dict:
    hotel = params["hotel"]
    arrival = params["arrival_date"]
    nights = int(params["nights"])
    G = int(params["rooms"])
    rate = params.get("rate")
    rate = float(rate) if rate not in (None, "") else None
    extra = float(params.get("extra_spend") or 0.0)
    cost = float(params.get("service_cost") or 0.0)

    window = con.execute("""
        SELECT MIN(o.DateKey) FROM fact_daily_occupancy o
        JOIN dim_hotel h USING (HotelKey) WHERE h.HotelCode = ?""", [hotel]).fetchone()
    first_night = window[0]
    arrival_ts = pd.Timestamp(arrival)
    if first_night is None or int(arrival_ts.strftime("%Y%m%d")) <= int(first_night):
        raise ValueError(
            f"The arrival date must be after the first night in the data "
            f"({str(first_night)[:4]}-{str(first_night)[4:6]}-{str(first_night)[6:8]}); "
            f"pick a later date.")
    if (arrival_ts - SIM_TODAY).days > MAX_AHEAD:
        raise ValueError(
            f"The arrival date is more than {MAX_AHEAD} nights after today "
            f"({SIM_TODAY:%d %b %Y}): too far ahead to forecast. Pick an earlier date.")

    si = stay_inputs(con, hotel, arrival, nights, params.get("p_H"),
                     params.get("mu"), params.get("sigma"))
    C = si["capacity"]
    if G >= C:
        raise ValueError(f"A group of {G} rooms does not fit a {C}-room hotel.")

    warnings = [w for w in [si["forecast_warning"]] if w]
    pk = None
    if params.get("pickup_override") is not None:
        # evaluation / replay only: a fixed share of the block is used
        pickup = float(params["pickup_override"])
    else:
        if arrival_ts <= SIM_TODAY:
            # a quote is for a stay that has not happened yet (Q7)
            raise ValueError(
                f"Pick an arrival date after today ({SIM_TODAY:%d %b %Y}).")
        pk = group_pickup(con, hotel, int((arrival_ts - SIM_TODAY).days))
        pickup = pk["share"]

    q = quote(si, G, pickup, extra, cost, rate)
    first = si["nights"][0]
    p_H0, mu0, sigma = first["p_H"], first["mu"], si["sigma"]
    p_for_y = rate if rate is not None else q["floor_rate"]
    y_star = (mu0 + sigma * stats.norm.ppf(1 - p_for_y / p_H0)
              if 0 < p_for_y < p_H0 else None)
    month = int(arrival_ts.month)
    return {
        "model_id": "M2",
        "hotel": hotel,
        "arrival_date": arrival,
        "nights": nights,
        "rooms": G,
        "p_L": rate,
        "p_H": round(q["reference_rate"], 2),
        "mu": round(mu0, 1),
        "sigma": round(sigma, 1),
        "capacity": C,
        "y_star": round(float(y_star), 1) if y_star is not None else None,
        "breakeven_rate": q["floor_rate"],
        "floor_rate": q["floor_rate"],
        "reference_rate": q["reference_rate"],
        "max_discount_pct": q["max_discount_pct"],
        "decisive_night": q["decisive_night"],
        "quiet_stay": q["quiet_stay"],
        "max_rooms_at_rate": q["max_rooms_at_rate"],
        "all_rooms_fit": q["all_rooms_fit"],
        "delta_revenue": q["delta_revenue"],
        "displaced_rooms": q["displaced_rooms"],
        "expected_rooms_used": q["expected_rooms_used"],
        "pickup_share": round(pickup, 4),
        "pickup_basis": ({"days_ahead": pk["days_ahead"], "on_books": pk["on_books"],
                          "arrived": pk["arrived"]} if pk else None),
        "extra_spend": extra,
        "service_cost": cost,
        "nights_detail": q["nights_detail"],
        "forecast_method": si["forecast_method"],
        "transient_share": round(first["share"], 3),
        "month": month,
        "month_name": arrival_ts.strftime("%B"),
        "headline_kpi": q["floor_rate"],
        "warnings": warnings,
    }


def breakeven_curve(con, hotel: str, date: str, sizes=None, p_H=None,
                    nights: int = 1, pickup: float | None = None) -> dict:
    """The quote floor for a range of group sizes, through the same quote()
    as run() (same nights; the measured pickup for a future arrival, full use
    for a past one). Read-only: nothing is logged to fact_scenario_run."""
    si = stay_inputs(con, hotel, date, int(nights), p_H)
    C = si["capacity"]
    if pickup is None:
        ahead = (pd.Timestamp(date) - SIM_TODAY).days
        pickup = group_pickup(con, hotel, ahead)["share"] if ahead > 0 else 1.0
    sizes = sizes or [g for g in range(5, 101, 5)]
    points = [{"rooms": int(g), "breakeven": quote(si, int(g), pickup)["floor_rate"]}
              for g in sizes if 1 <= g < C]
    first = si["nights"][0]
    return {"hotel": hotel, "arrival_date": date, "capacity": int(C),
            "p_H": round(first["p_H"], 2), "mu": round(first["mu"], 1),
            "sigma": round(si["sigma"], 1), "nights": int(nights),
            "pickup_share": round(pickup, 4), "points": points}
