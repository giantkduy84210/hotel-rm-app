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

import calendar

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


def month_baselines(con, hotel: str, month: int) -> dict:
    """occ_0, ADR_0, RevPAR_0 for one hotel and month-of-year (1-12), from
    the shared v_kpi_month_of_year view (ratio-of-sums, so the three numbers
    are consistent)."""
    row = con.execute(
        "SELECT Occupancy, ADR, RevPAR FROM v_kpi_month_of_year "
        "WHERE HotelCode = ? AND MonthNo = ?", [hotel, int(month)]).fetchone()
    if row is None:
        raise ValueError(f"no month-of-year baseline for {hotel} month {month}")
    return {"occ_0": float(row[0]), "ADR_0": float(row[1]), "RevPAR_0": float(row[2])}


SENSITIVITY = [("little", "Guests pay little attention to price", -0.3),
               ("normal", "Guests react to price as usual", -0.5),
               ("strong", "Guests watch prices closely", -0.8)]


def month_history(con, hotel: str, month: int) -> list[dict]:
    """The month's ADR, occupancy and RevPAR year by year (complete months)."""
    rows = con.execute("""
        SELECT Year, ADR, Occupancy, RevPAR FROM v_kpi_monthly
        WHERE HotelCode = ? AND MonthNo = ? AND RoomNights > 0
        ORDER BY Year""", [hotel, int(month)]).fetchall()
    return [{"year": int(y), "adr": float(a), "occ": float(o), "revpar": float(r)}
            for y, a, o, r in rows]


def last_year_baseline(con, hotel: str, month: int) -> dict:
    """D16: the same month of the most recent year with data."""
    hist = month_history(con, hotel, month)
    if not hist:
        raise ValueError(f"no history for {hotel} month {month}")
    h = hist[-1]
    return {"occ_0": h["occ"], "ADR_0": h["adr"], "RevPAR_0": h["revpar"], "year": h["year"]}


def reality_check(con, hotel: str, month: int) -> dict:
    """The highest ADR the month ever reached and the yearly rises seen."""
    hist = month_history(con, hotel, month)
    best = max(hist, key=lambda h: h["adr"])
    rises = [100 * (b["adr"] / a["adr"] - 1) for a, b in zip(hist, hist[1:])]
    if not rises:   # one year only: use the rises seen in any month
        rows = con.execute("""
            SELECT a.ADR, b.ADR FROM v_kpi_monthly a JOIN v_kpi_monthly b
              ON a.HotelCode = b.HotelCode AND a.MonthNo = b.MonthNo AND b.Year = a.Year + 1
            WHERE a.HotelCode = ?""", [hotel]).fetchall()
        rises = [100 * (b / a - 1) for a, b in rows if a]
    return {"highest_adr": round(best["adr"], 2), "highest_year": best["year"],
            "largest_yearly_rise_pct": round(max(rises), 1) if rises else None,
            "yearly_rises_pct": [round(x, 1) for x in rises]}


def required_adr(occ0: float, adr0: float, e: float, target: float) -> float:
    if e <= -1:
        # raising the rate loses so many guests that revenue per room falls
        raise TargetNotReachable(
            "price_sensitive",
            "When guests react this strongly to price, a higher rate brings in "
            "less per room, not more. This target cannot be reached by raising "
            "the rate.")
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
                "This goal cannot be reached by raising the rate: guests "
                "would drop away faster than the rate goes up. Try a lower "
                "goal.")
        raise TargetNotReachable(
            "target_below_curve",
            "The hotel already earns this much per room. Try a higher goal.")
    a = float(optimize.brentq(revpar_minus_target, lo, hi))
    if occ0 * (a / adr0) ** e > 1.0 + 1e-9:
        # a lower rate would need more rooms than the hotel has
        raise TargetNotReachable(
            "occupancy_cap",
            "Reaching this target would need more rooms than the hotel has.")
    return a


def sensitivity_levels(occ0: float, adr0: float, e: float, target: float,
                      levels=tuple(range(-20, 21))) -> dict:
    """Multi-level one-way sensitivity of the required ADR (41 points/parameter).

    Every integer percentage from -20% to +20% is evaluated so the interface
    can drive a 1–20% shock slider without interpolating. Each point carries
    the raw value and an in-bracket flag, where the bracket is the economic
    search range of the goal seeking itself ([0.1*ADR0, 12*ADR0]); a point
    outside it is mathematically valid but economically absurd, and the
    interface marks it as such.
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
    month = int(params["month"])
    from models.m2_littlewood import check_future_month
    check_future_month(month, params.get("year"))
    e = float(params.get("elasticity") or -0.5)
    uplift = float(params.get("target_uplift") or 0.15)
    basis = params.get("baseline") or "last_year"

    if basis == "pooled":                       # all years together (version 1.0)
        base = month_baselines(con, hotel, month)
        base_year = None
    else:                                       # same month, most recent year (D16)
        lb = last_year_baseline(con, hotel, month)
        base_year = lb.pop("year")
        base = lb
    occ0, adr0 = base["occ_0"], base["ADR_0"]
    target = base["RevPAR_0"] * (1 + uplift)
    check = reality_check(con, hotel, month)

    # the hotel may state its own three levels (little, normal, strong)
    custom = params.get("sensitivities")
    levels = SENSITIVITY
    if custom:
        if len(custom) != 3 or not all(isinstance(c, (int, float)) and -1 < c < 0 for c in custom):
            raise ValueError("[M5] sensitivities must be three numbers between -1 and 0")
        levels = [(k, lab, float(c)) for (k, lab, _), c in zip(SENSITIVITY, custom)]
    scenarios = []
    for key, label, ee in levels:
        row = {"key": key, "label": label, "elasticity": ee}
        try:
            a = required_adr(occ0, adr0, ee, target)
            rise = 100 * (a / adr0 - 1)
            big = check["largest_yearly_rise_pct"]
            row.update(reachable=True, required_adr=round(a, 2),
                       adr_increase_pct=round(rise, 1),
                       occupancy=round(occ0 * (a / adr0) ** ee, 4),
                       beyond_history=bool(big is not None and rise > max(big, 0) + 5))
        except TargetNotReachable as exc:
            row.update(reachable=False, reason=exc.reason, message=exc.message)
        scenarios.append(row)
    common = {"baseline_basis": basis, "baseline_year": base_year,
              "scenarios": scenarios, "reality_check": check}

    try:
        a_req = required_adr(occ0, adr0, e, target)
    except TargetNotReachable as exc:
        # structured no-root answer: the interface keeps the previous result
        # rendered and shows the plain-language reason instead
        return {
            "model_id": "M5",
            "hotel": hotel,
            "month": month,
            "month_name": calendar.month_name[month],
            "elasticity": e,
            "baseline": {k: round(v, 4) for k, v in base.items()},
            "target_revpar": round(target, 2),
            "target_uplift": uplift,
            "reachable": False,
            "reason": exc.reason,
            "message": exc.message,
            **common,
            "headline_kpi": None,
            "warnings": [],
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
        "month": month,
        "month_name": calendar.month_name[month],
        "elasticity": e,
        "baseline": {k: round(v, 4) for k, v in base.items()},
        "target_revpar": round(target, 2),
        "target_uplift": uplift,
        "reachable": True,
        "required_adr": round(a_req, 2),
        "adr_increase_pct": round(100 * (a_req / adr0 - 1), 1),
        "occupancy_at_required_adr": round(occ_req, 4),
        "tornado": tornado,
        **common,
        "sensitivity": sensitivity_levels(occ0, adr0, e, target),
        "headline_kpi": round(a_req, 2),
        "warnings": [],   # unreachable targets return a structured reason, not a warning
    }
