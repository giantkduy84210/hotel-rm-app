"""
M4 -- overbooking (static, risk; optimisation via analytic formula + simulation).

With S ~ Binomial(B, p) arrivals, the expected profit is
    pi(B) = r * E[min(S, C)] - c_w * E[(S - C)+]
and the optimal limit is the smallest B satisfying the newsvendor critical ratio
    P(S >= C) >= r / (r + c_w).
The show-up probability p is estimated at a cut-off h days before arrival, from
bookings still on the books (the dataset records values as of the day prior to
arrival; industry practice revises forecasts 7-30 days before arrival).
"""

import calendar

import numpy as np
from scipy import stats

HOTEL_KEY = {"H1": 1, "H2": 2}


def showup_probability(con, hotel: str, month: int, cutoff: int) -> dict:
    """p(h): share of on-the-books bookings (cut-off h days before arrival)
    that finally showed up. Pooled over the arrival nights of one
    month-of-year (1-12), across every year in the canonical window.

    Reads the shared v_booking view: one row per booking, with real calendar
    dates, so the cut-off comparison is a date difference -- never arithmetic
    on YYYYMMDD keys (which breaks across month boundaries).
    """
    row = con.execute("""
        SELECT COUNT(*),
               SUM(CASE WHEN b.IsCanceled = 0 THEN 1 ELSE 0 END)
        FROM v_booking b
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date ad ON ad.DateKey = b.ArrivalDateKey
        WHERE h.HotelCode = ?
          AND ad.Month = ?
          AND b.LeadTime >= ?
          AND (b.IsCanceled = 0
               OR date_diff('day', b.CancelDate, ad.Date) < ?)""",
        [hotel, int(month), cutoff, cutoff]).fetchone()
    on_books, kept = row[0], row[1]
    if not on_books:
        raise ValueError(
            f"no on-the-books bookings for {hotel} month {month} at cut-off {cutoff}")
    return {"p": kept / on_books, "on_books": on_books, "kept": kept, "cutoff": cutoff}


def month_adr(con, hotel: str, month: int) -> float:
    """Realised ADR of a hotel-month-of-year, from the shared KPI view
    (canonical analysis window — the view filters to InModelWindow)."""
    row = con.execute(
        "SELECT ADR FROM v_kpi_month_of_year WHERE HotelCode = ? AND MonthNo = ?",
        [hotel, int(month)]).fetchone()
    if row is None:
        raise ValueError(f"no month-of-year baseline for {hotel} month {month}")
    return row[0]


def expected_pi(B: int, C: int, p: float, r: float, c_w: float) -> float:
    """pi(B) = r E[min(S,C)] - c_w E[(S-C)+] with S ~ Binomial(B, p)."""
    s = np.arange(0, B + 1)
    pm = stats.binom.pmf(s, B, p)
    return float(r * np.minimum(s, C).dot(pm) - c_w * np.maximum(s - C, 0).dot(pm))


def optimal_booking_limit(C: int, p: float, r: float, c_w: float,
                          scan_bound: int | None = None) -> tuple[int, bool]:
    """Smallest B >= C with P(S >= C) >= r / (r + c_w)  (S ~ Bin(B, p)).

    P(S >= C) is monotone increasing in B, so the critical-ratio condition is
    inverted by binary search over [C, scan_bound], every probe evaluated
    exactly with scipy.stats.binom.sf (the normal approximation is not needed).
    Returns (B*, hit_scan_bound): hit_scan_bound is True when no interior
    optimum exists below the bound -- the tail probability never reaches the
    critical ratio there, i.e. demand almost never fills the hotel at this
    arrival rate -- in which case the bound is returned flagged, never
    presented as a true optimum.
    """
    ratio = r / (r + c_w)
    bound = max(scan_bound or 20 * C, C + 1)
    if stats.binom.sf(C - 1, C, p) >= ratio:
        return C, False
    if stats.binom.sf(C - 1, bound, p) < ratio:
        return bound, True
    lo, hi = C, bound          # condition false at lo, true at hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if stats.binom.sf(C - 1, mid, p) >= ratio:
            hi = mid
        else:
            lo = mid
    return hi, False


def run(con, params: dict) -> dict:
    hotel = params["hotel"]
    month = int(params["month"])
    from models.m2_littlewood import check_future_month
    check_future_month(month, params.get("year"))
    h = int(params.get("cutoff") or 7)
    cw_mult = float(params.get("walk_cost_multiple") or 1.5)
    service_cost = float(params.get("service_cost") or 0.0)
    reps = int(params.get("mc_reps") or 20000)
    seed = int(params.get("seed") or 42)

    est = showup_probability(con, hotel, month, h)
    p = est["p"]
    if params.get("showup_override") is not None:      # what-if: parameter override at run time
        p = float(params["showup_override"])
        est = dict(est, p_override=p)
    C = con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                    [hotel]).fetchone()[0]
    adr = month_adr(con, hotel, month)
    c_w = cw_mult * adr               # walking a guest: a multiple of the room rate
    r = max(adr - service_cost, 0.01)  # what one more sold room really earns

    # critical-ratio inversion: smallest B >= C with P(S >= C) >= r / (r + c_w)
    ratio = r / (r + c_w)
    B, hit_scan_bound = optimal_booking_limit(C, p, r, c_w)

    pi_star = expected_pi(B, C, p, r, c_w)
    p_walk = float(stats.binom.sf(C, B, p))
    e_walk = float(np.maximum(np.arange(0, B + 1) - C, 0).dot(stats.binom.pmf(np.arange(0, B + 1), B, p)))

    # Monte Carlo verification (fixed seed, 95% CI)
    rng = np.random.default_rng(seed)
    S = rng.binomial(B, p, size=reps)
    profit = r * np.minimum(S, C) - c_w * np.maximum(S - C, 0)
    ci = (float(np.percentile(profit, 2.5)), float(np.percentile(profit, 97.5)))
    mc_walk_prob = float((S > C).mean())
    mc_walk_mean = float(np.maximum(S - C, 0).mean())

    # the month in hotel terms (D15): every night of the month taken up to
    # the limit; compared with taking exactly C bookings a night
    days = calendar.monthrange(2017, month)[1]
    gain_night = pi_star - expected_pi(C, C, p, r, c_w)
    month_effect = {
        "days": days,
        "extra_revenue": round(gain_night * days, 0),
        "walk_nights": round(p_walk * days, 1),
        "walked_guests": round(e_walk * days, 1),
        "walk_fees": round(c_w * e_walk * days, 0),
    }

    return {
        "model_id": "M4",
        "hotel": hotel,
        "month": month,
        "month_name": calendar.month_name[month],
        "cutoff_days": h,
        "showup_probability": round(p, 4),
        "showup_override_used": params.get("showup_override") is not None,
        "on_books": est["on_books"],
        "kept": est["kept"],
        "capacity": C,
        "adr": round(float(adr), 2),
        "service_cost": service_cost,
        "month_effect": month_effect,
        "walk_cost": round(c_w, 2),
        "critical_ratio": round(ratio, 4),
        "B_star": B,
        "overbooking_level": B - C,
        "hit_scan_bound": bool(hit_scan_bound),
        "expected_profit": round(pi_star, 0),
        "p_walk_at_least_one": round(p_walk, 4),
        "expected_walks": round(e_walk, 2),
        "mc": {"reps": reps, "profit_mean": round(float(profit.mean()), 0),
               "profit_ci95": [round(ci[0], 0), round(ci[1], 0)],
               "walk_prob": round(mc_walk_prob, 4),
               "walk_mean": round(mc_walk_mean, 2)},
        "headline_kpi": float(B),
        "warnings": [],   # the override and scan-bound flag are first-class fields above
    }
