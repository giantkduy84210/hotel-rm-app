"""
M5 -- pricing by goal seeking (static, uncertainty; what-if by formula).

The constant-elasticity demand response
    occ(ADR) = occ_0 * (ADR / ADR_0)^e
induces
    RevPAR(ADR) = ADR * occ(ADR).
Goal seeking inverts the curve: find the minimum ADR with RevPAR(ADR) = target
(Brent's method; well posed for -1 < e < 0). When no root is bracketed the run
returns a structured reason (reachable=False) instead of raising, so the
interface can explain the target in plain language and keep the last result.
The tornado varies each parameter by +/- 20% and reports the resulting required ADR.
"""

import numpy as np
from scipy import optimize

HOTEL_KEY = {"H1": 1, "H2": 2}


class TargetNotReachable(ValueError):
    """The target RevPAR has no root inside the economic bracket.

    reason is a stable code (target_above_curve / target_below_curve);
    message is the plain-language explanation the interface shows."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason
        self.message = message


def season_baselines(con, hotel: str, season: str) -> dict:
    """occ_0, ADR_0, RevPAR_0 for one hotel and season, from the warehouse."""
    row = con.execute("""
        SELECT AVG(night_rooms)::DOUBLE, MAX(cap) FROM (
            SELECT o.DateKey, SUM(o.RoomsSold) AS night_rooms, ANY_VALUE(o.Capacity) AS cap
            FROM fact_daily_occupancy o
            JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
            WHERE h.HotelCode = ? AND d.Season = ?
            GROUP BY o.DateKey)""", [hotel, season]).fetchone()
    occ0 = row[0] / row[1]
    adr0 = con.execute("""
        SELECT AVG(f.ADR) FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND d.Season = ?""",
        [hotel, season]).fetchone()[0]
    return {"occ_0": float(occ0), "ADR_0": float(adr0), "RevPAR_0": float(occ0 * adr0)}


def required_adr(occ0: float, adr0: float, e: float, target: float) -> float:
    def revpar_minus_target(a: float) -> float:
        return a * occ0 * (a / adr0) ** e - target

    lo, hi = 0.1 * adr0, 12.0 * adr0
    f_lo, f_hi = revpar_minus_target(lo), revpar_minus_target(hi)
    if f_lo * f_hi > 0:
        if f_hi < 0:
            # the curve flattens before it ever reaches the target: even a
            # very high rate cannot close the gap at this price sensitivity
            raise TargetNotReachable(
                "target_above_curve",
                "This target can't be reached at this price sensitivity - "
                "the demand curve flattens faster than the rate rises. Try a "
                "lower target or a lower guest price sensitivity.")
        raise TargetNotReachable(
            "target_below_curve",
            "This target is below the RevPAR the hotel already achieves at "
            "the lowest sensible rate - try a higher target.")
    return float(optimize.brentq(revpar_minus_target, lo, hi))


def sensitivity_levels(occ0: float, adr0: float, e: float, target: float,
                      levels=(-20, -10, -5, 5, 10, 20)) -> dict:
    """Multi-level one-way sensitivity of the required ADR (7 points/parameter).

    Each point is the closed form evaluated at that parameter level with the
    other three held at base. Points carry the raw value and an in-bracket
    flag, where the bracket is the economic search range of the goal seeking
    itself ([0.1*ADR0, 12*ADR0]); a point outside it is mathematically valid
    but economically absurd, and the interface marks it as such.
    """
    br_lo, br_hi = 0.1 * adr0, 12.0 * adr0

    def _cf(o, a, ee, t):
        if 1 + ee <= 1e-9:          # well-posedness boundary (e <= -1)
            raise ValueError
        return (t / (o * a ** (-ee))) ** (1 / (1 + ee))

    def curve(fn):
        out = []
        for lv in levels:
            k = 1 + lv / 100.0
            try:
                v = float(fn(k))
                out.append({"pct": lv, "adr": round(v, 2),
                            "in_bracket": br_lo <= v <= br_hi})
            except (ValueError, ZeroDivisionError, OverflowError):
                out.append({"pct": lv, "adr": None, "in_bracket": False})
        return out

    return {
        "elasticity":   curve(lambda k: _cf(occ0, adr0, e * k, target)),
        "occupancy":    curve(lambda k: _cf(occ0 * k, adr0, e, target)),
        "baseline_adr": curve(lambda k: _cf(occ0, adr0 * k, e, target)),
        "target":       curve(lambda k: _cf(occ0, adr0, e, target * k)),
    }


def run(con, params: dict) -> dict:
    hotel = params["hotel"]
    season = params["season"]
    e = float(params.get("elasticity") or -0.8)
    uplift = float(params.get("target_uplift") or 0.20)

    base = season_baselines(con, hotel, season)
    occ0, adr0 = base["occ_0"], base["ADR_0"]
    target = base["RevPAR_0"] * (1 + uplift)

    try:
        a_req = required_adr(occ0, adr0, e, target)
    except TargetNotReachable as exc:
        # structured no-root answer: the interface keeps the previous result
        # rendered and shows the plain-language reason instead
        return {
            "model_id": "M5",
            "hotel": hotel,
            "season": season,
            "elasticity": e,
            "baseline": {k: round(v, 4) for k, v in base.items()},
            "target_revpar": round(target, 2),
            "target_uplift": uplift,
            "reachable": False,
            "reason": exc.reason,
            "message": exc.message,
            "headline_kpi": None,
        }
    occ_req = occ0 * (a_req / adr0) ** e

    # tornado: +/- 20% per parameter (each side independent; a side with no
    # finite root -- e.g. elasticity too close to -1 -- is reported as None)
    def _try(fn):
        try:
            return round(fn(), 2)
        except ValueError:
            return None

    cases = {
        "elasticity e": (lambda: required_adr(occ0, adr0, min(e * 0.8, -0.01), target),
                         lambda: required_adr(occ0, adr0, max(e * 1.2, -0.99), target)),
        "occupancy occ_0": (lambda: required_adr(occ0 * 1.2, adr0, e, target),
                            lambda: required_adr(occ0 * 0.8, adr0, e, target)),
        "baseline ADR_0": (lambda: required_adr(occ0, adr0 * 1.2, e, target),
                           lambda: required_adr(occ0, adr0 * 0.8, e, target)),
        "target": (lambda: required_adr(occ0, adr0, e, target * 1.2),
                   lambda: required_adr(occ0, adr0, e, target * 0.8)),
    }
    tornado = []
    for name, (fn_hi, fn_lo) in cases.items():
        tornado.append({"parameter": name, "low": _try(fn_lo), "high": _try(fn_hi),
                        "base": round(a_req, 2)})

    return {
        "model_id": "M5",
        "hotel": hotel,
        "season": season,
        "elasticity": e,
        "baseline": {k: round(v, 4) for k, v in base.items()},
        "target_revpar": round(target, 2),
        "target_uplift": uplift,
        "reachable": True,
        "required_adr": round(a_req, 2),
        "adr_increase_pct": round(100 * (a_req / adr0 - 1), 1),
        "occupancy_at_required_adr": round(occ_req, 4),
        "tornado": tornado,
        "sensitivity": sensitivity_levels(occ0, adr0, e, target),
        "headline_kpi": round(a_req, 2),
    }
