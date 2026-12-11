"""
Known-answer tests for M1-M5. All model runs go through run_model() -- the
same registry path the interactive interface uses -- so the tests exercise the
full validation chain (catalog lookup, parameter validation, logging).
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import mbms
from models.m2_littlewood import expected_min_classic
from models.m4_overbooking import expected_pi, optimal_booking_limit
from models.m5_pricing import required_adr
from models import m1_forecast as m1


# ----------------------------------------------------------------------
# M2 -- Littlewood closed form
# ----------------------------------------------------------------------
def test_m2_littlewood_symmetric_case():
    """p_L/p_H = 0.5 and D ~ N(100, 30): y* = mu + sigma * Phi^-1(0.5) = 100."""
    y_star = 100 + 30 * stats.norm.ppf(1 - 100 / 200)
    assert y_star == pytest.approx(100.0, abs=1e-9)


def test_m2_normal_loss_at_mean():
    """E[min(D, x)] at x = mu: mu - sigma * phi(0) = 100 - 30 * 0.39894."""
    assert expected_min_classic(100, 30, 100) == pytest.approx(100 - 30 * stats.norm.pdf(0), abs=1e-9)


def _floor_by_hand(mu, sigma, C, p_H, used):
    """One night's floor recomputed from first principles (normal-loss)."""
    def emin(x):
        z = (x - mu) / sigma
        return mu - sigma * (stats.norm.pdf(z) - z * stats.norm.sf(z))
    return p_H * (emin(C) - emin(C - used)) / used


def test_m2_run_via_registry(con):
    """Fixed demand on every night: the floor is the per-night displacement
    over the rooms the group really uses; the y* of the asking rate is kept."""
    res = mbms.run_model(con, "M2", {
        "hotel": "H2", "arrival_date": "2017-09-15", "nights": 3, "rooms": 10,
        "rate": 70.0, "p_H": 100.0, "mu": 80.0, "sigma": 20.0,
        "pickup_override": 0.8}, scenario_name="test")
    C = res["capacity"]
    assert res["floor_rate"] == pytest.approx(_floor_by_hand(80, 20, C, 100, 8), abs=0.01)
    assert res["expected_rooms_used"] == pytest.approx(8.0)
    assert res["y_star"] == pytest.approx(80 + 20 * stats.norm.ppf(0.3), abs=0.15)
    assert "accept" not in res                      # numbers, not a verdict (D1)


def test_m2_old_case_reproduced(con):
    """Options off, one night, full use: the version 1.0 answer (113.56)."""
    res = mbms.run_model(con, "M2", {
        "hotel": "H1", "arrival_date": "2016-08-15", "nights": 1, "rooms": 25,
        "rate": 100.0, "pickup_override": 1.0}, scenario_name="test")
    assert res["floor_rate"] == pytest.approx(113.56, abs=0.01)
    assert res["max_rooms_at_rate"] == 13


def test_m2_every_night_counts(con):
    """Three nights, full use: each night has its own floor; the quote is
    their average and the last (busiest) night decides."""
    res = mbms.run_model(con, "M2", {
        "hotel": "H1", "arrival_date": "2016-08-15", "nights": 3, "rooms": 25,
        "rate": 100.0, "pickup_override": 1.0}, scenario_name="test")
    floors = [n["floor"] for n in res["nights_detail"]]
    assert floors == pytest.approx([113.56, 120.00, 125.46], abs=0.01)
    assert res["floor_rate"] == pytest.approx(sum(floors) / 3, abs=0.01)
    assert res["decisive_night"] == "2016-08-17"
    assert res["max_rooms_at_rate"] == 8
    # independent recomputation of every night
    C, s = res["capacity"], res["sigma"]
    for n in res["nights_detail"]:
        assert n["floor"] == pytest.approx(
            _floor_by_hand(n["forecast_rooms"], s, C, n["individual_rate"], 25), abs=0.1)


def test_m2_max_rooms_is_the_largest_that_pays(con):
    res = mbms.run_model(con, "M2", {
        "hotel": "H1", "arrival_date": "2016-08-15", "nights": 3, "rooms": 25,
        "rate": 100.0, "pickup_override": 1.0}, scenario_name="test")
    g = res["max_rooms_at_rate"]
    at = lambda k: mbms.run_model(con, "M2", {
        "hotel": "H1", "arrival_date": "2016-08-15", "nights": 3, "rooms": k,
        "rate": 100.0, "pickup_override": 1.0}, scenario_name="test")
    assert at(g)["delta_revenue"] >= 0 and at(g + 1)["delta_revenue"] < 0


def test_m2_extra_spend_and_cost_shift_the_floor(con):
    base = {"hotel": "H1", "arrival_date": "2017-09-11", "nights": 3, "rooms": 20}
    f0 = mbms.run_model(con, "M2", base, scenario_name="test")["floor_rate"]
    f1 = mbms.run_model(con, "M2", {**base, "service_cost": 12.0}, scenario_name="test")["floor_rate"]
    assert f1 == pytest.approx(f0 + 12.0, abs=0.02)
    f2 = mbms.run_model(con, "M2", {**base, "extra_spend": 5.0}, scenario_name="test")["floor_rate"]
    assert f2 == pytest.approx(max(0.0, f0 - 5.0), abs=0.02)


def test_m2_pickup_from_group_history(con):
    """A future stay uses the share of group bookings that arrived, measured
    by hand here from the bookings (H1, 39 days ahead)."""
    res = mbms.run_model(con, "M2", {"hotel": "H1", "arrival_date": "2017-10-09",
                                     "nights": 4, "rooms": 15, "rate": 60.0},
                         scenario_name="test")
    on_books, arrived = con.execute("""
        SELECT COUNT(*), SUM(1 - b.IsCanceled) FROM v_booking b
        JOIN dim_hotel h USING (HotelKey) JOIN dim_market_segment s USING (MarketSegmentKey)
        JOIN dim_date ad ON ad.DateKey = b.ArrivalDateKey
        WHERE h.HotelCode = 'H1' AND s.MarketSegment = 'Groups' AND ad.InModelWindow = 1
          AND b.LeadTime >= 39
          AND (b.IsCanceled = 0 OR date_diff('day', b.CancelDate, ad.Date) < 39)""").fetchone()
    assert res["pickup_share"] == pytest.approx(arrived / on_books, abs=1e-4)
    assert res["expected_rooms_used"] == pytest.approx(15 * arrived / on_books, abs=0.05)
    assert res["pickup_basis"]["days_ahead"] == 39


def test_m2_quiet_stay(con):
    """Rooms to spare on every night: no individual guest is pushed out."""
    res = mbms.run_model(con, "M2", {
        "hotel": "H1", "arrival_date": "2017-09-11", "nights": 2, "rooms": 5,
        "rate": 40.0, "mu": 60.0}, scenario_name="test")
    assert res["quiet_stay"] is True
    assert res["floor_rate"] < 0.5 and res["all_rooms_fit"] is True


def test_m2_quote_is_for_a_future_stay(con):
    with pytest.raises(ValueError, match="after today"):
        mbms.run_model(con, "M2", {"hotel": "H1", "arrival_date": "2017-08-20",
                                   "nights": 2, "rooms": 10}, scenario_name="test")


def test_m2_rejects_arrival_before_data_start(con):
    with pytest.raises(ValueError, match="arrival date"):
        mbms.run_model(con, "M2", {
            "hotel": "H1", "arrival_date": "2015-06-01", "nights": 3,
            "rooms": 10, "rate": 70.0, "p_H": 100.0, "mu": 80.0, "sigma": 20.0},
            scenario_name="test")


def test_m2_rejects_bad_params(con):
    with pytest.raises(ValueError):
        mbms.run_model(con, "M2", {"hotel": "H1"})  # missing required params
    with pytest.raises(ValueError):
        mbms.run_model(con, "M2", {"hotel": "H1", "arrival_date": "2017-09-10",
                                   "nights": 2, "rooms": 300})   # bigger than the hotel


# ----------------------------------------------------------------------
# M4 -- newsvendor critical ratio
# ----------------------------------------------------------------------
def test_m4_inversion_matches_bruteforce():
    """The binary-search inversion must return the smallest B with
    P(S >= C) >= r/(r+c_w), verified by an independent explicit-pmf loop."""
    C, p, r, c_w = 10, 0.80, 100.0, 50.0
    ratio = r / (r + c_w)
    expected = None
    for B in range(C, 4 * C):
        prob = sum(stats.binom.pmf(s, B, p) for s in range(C, B + 1))  # explicit P(S >= C)
        if prob >= ratio:
            expected = B
            break
    B, hit_bound = optimal_booking_limit(C, p, r, c_w)
    assert B == expected
    assert hit_bound is False


def test_m4_inversion_far_tail():
    """A tiny show-up rate pushes the optimum far out; the inversion must
    still find the exact smallest B (where the old 4x C scan silently
    returned its cap)."""
    C, p, r, c_w = 50, 0.10, 100.0, 150.0
    ratio = r / (r + c_w)
    B, hit_bound = optimal_booking_limit(C, p, r, c_w)
    assert hit_bound is False
    assert B > 4 * C                                    # beyond the old scan cap
    assert stats.binom.sf(C - 1, B, p) >= ratio         # condition satisfied
    assert stats.binom.sf(C - 1, B - 1, p) < ratio      # and it is the smallest


def test_m4_scan_bound_flag():
    """When no interior optimum exists below the bound, the cap comes back
    flagged -- never presented as a true optimum."""
    C, p, r, c_w = 100, 0.02, 100.0, 50.0   # needs B ~ C/p = 5000 >> bound
    B, hit_bound = optimal_booking_limit(C, p, r, c_w, scan_bound=20 * C)
    assert hit_bound is True
    assert B == 20 * C


def test_m4_expected_pi_known():
    """pi(B) for B = C: no walks possible -> pi = r * E[S] = r * B * p."""
    C, p, r, c_w = 10, 0.9, 100.0, 150.0
    assert expected_pi(C, C, p, r, c_w) == pytest.approx(r * C * p, abs=1e-6)


def test_m4_run_via_registry(con):
    res = mbms.run_model(con, "M4", {"hotel": "H2", "month": 8,
                                     "cutoff": 7, "mc_reps": 5000}, scenario_name="test")
    assert res["B_star"] >= res["capacity"]
    assert 0 < res["showup_probability"] <= 1
    assert res["critical_ratio"] == pytest.approx(
        res["adr"] / (res["adr"] + res["walk_cost"]), abs=0.01)
    # Monte Carlo mean must be close to the analytic expected profit
    assert res["mc"]["profit_mean"] == pytest.approx(res["expected_profit"], rel=0.02)


# ----------------------------------------------------------------------
# M3 -- MILP allocation (structural known-answers)
# ----------------------------------------------------------------------
def test_m3_must_accept_and_must_reject(con):
    week = {"start_date": "2017-09-11", "end_date": "2017-09-17", "hotel": "H2"}
    tiny = dict(week, offers=[{"arrival": "2017-09-12", "nights": 2, "rooms": 1,
                               "room_type": "A", "rate": 500.0}])
    huge = dict(week, offers=[{"arrival": "2017-09-12", "nights": 2, "rooms": 5000,
                               "room_type": "A", "rate": 1.0}])
    r1 = mbms.run_model(con, "M3", tiny, scenario_name="test")
    assert r1["accepted_ids"] == [0]
    r2 = mbms.run_model(con, "M3", huge, scenario_name="test")
    assert r2["accepted_ids"] == []


def test_m3_bid_prices_nonnegative(con):
    res = mbms.run_model(con, "M3", {
        "hotel": "H1", "start_date": "2017-09-11", "end_date": "2017-09-17",
        "offers": [{"arrival": "2017-09-12", "nights": 3, "rooms": 15,
                    "room_type": "A", "rate": 60.0}]}, scenario_name="test")
    assert all(b["bid_price"] >= 0 for b in res["bid_prices"])


def test_m3_rejects_out_of_window_offer(con):
    week = {"hotel": "H1", "start_date": "2017-09-11", "end_date": "2017-09-17"}
    with pytest.raises(ValueError, match="outside the window"):
        mbms.run_model(con, "M3", dict(week, offers=[
            {"arrival": "2017-09-24", "nights": 2, "rooms": 10,
             "room_type": "A", "rate": 90.0}]), scenario_name="test")
    with pytest.raises(ValueError, match="last night of the week"):
        mbms.run_model(con, "M3", dict(week, end_date="2017-09-05", offers=[
            {"arrival": "2017-09-06", "nights": 2, "rooms": 10,
             "room_type": "A", "rate": 90.0}]), scenario_name="test")


def test_m3_run_ids_logged(con):
    """Every logged run carries a stable id (no NULLs for the history page)."""
    mbms.run_model(con, "M1", {"hotel": "H1", "horizon": 7}, scenario_name="test")
    nulls = con.execute(
        "SELECT COUNT(*) FROM fact_scenario_run WHERE run_id IS NULL").fetchone()[0]
    rid = con.execute(
        "SELECT MAX(run_id) FROM fact_scenario_run").fetchone()[0]
    assert nulls == 0
    assert rid is not None and rid > 0


# ----------------------------------------------------------------------
# M5 -- goal seeking
# ----------------------------------------------------------------------
def test_m5_brentq_matches_closed_form():
    """Closed form: a* = (target / (occ0 * ADR0^-e))^(1/(1+e))."""
    occ0, adr0, e, target = 0.70, 100.0, -0.8, 77.0
    a_cf = (target / (occ0 * adr0 ** (-e))) ** (1 / (1 + e))
    assert required_adr(occ0, adr0, e, target) == pytest.approx(a_cf, rel=1e-6)


def test_m5_run_via_registry(con):
    res = mbms.run_model(con, "M5", {"hotel": "H1", "month": 1,
                                     "elasticity": -0.8, "target_uplift": 0.2},
                         scenario_name="test")
    # the required ADR must achieve the target RevPAR (round-trip check)
    occ = res["baseline"]["occ_0"] * (res["required_adr"] / res["baseline"]["ADR_0"]) ** -0.8
    revpar = res["required_adr"] * occ
    assert revpar == pytest.approx(res["target_revpar"], rel=0.005)
    assert res["adr_increase_pct"] > 0
    assert res["reachable"] is True


def test_m5_unreachable_target_returns_structured_reason(con):
    """A high sensitivity plus a +20% target has no root in the bracket:
    the run returns reachable=False with a plain-language reason instead
    of raising, so the UI can keep the previous result rendered."""
    res = mbms.run_model(con, "M5", {"hotel": "H1", "month": 1,
                                     "elasticity": -0.95, "target_uplift": 0.2},
                         scenario_name="test")
    assert res["reachable"] is False
    assert res["reason"] == "target_above_curve"
    assert "raising the rate" in res["message"]
    assert "required_adr" not in res
    assert res["headline_kpi"] is None


# ----------------------------------------------------------------------
# M1 -- forecasting baselines
# ----------------------------------------------------------------------
def test_m1_snaive7_repeats_last_week():
    import pandas as pd
    idx = pd.date_range("2020-01-01", periods=21)
    train = pd.Series(np.arange(21.0), index=idx)
    fc = m1.forecast_snaive7(train, 10)
    # seasonal-naive repeats the last 7 days: [14..20] then [14,15,16]
    assert list(fc) == [14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 14.0, 15.0, 16.0]


def test_m1_run_via_registry(con):
    res = mbms.run_model(con, "M1", {"hotel": "H1", "horizon": 7}, scenario_name="test")
    assert len(res["forecast"]) == 7
    assert all(f["rooms"] > 0 for f in res["forecast"])


# ----------------------------------------------------------------------
# Registry itself
# ----------------------------------------------------------------------
def test_registry_logs_runs(con):
    n = con.execute("SELECT COUNT(*) FROM fact_scenario_run WHERE model_id = 'M1'").fetchone()[0]
    assert n >= 1  # the run above was logged


def test_registry_rejects_unknown_model(con):
    with pytest.raises(ValueError):
        mbms.run_model(con, "M9", {})


def test_m2_breakeven_curve_matches_run(con):
    """The read-only curve goes through M2's own quote: each point equals the
    floor a full run returns for that group size (same nights, same pickup)."""
    import models.m2_littlewood as m2
    curve = m2.breakeven_curve(con, "H2", "2017-10-02", sizes=[10, 25], nights=3)
    for pt in curve["points"]:
        res = m2.run(con, {"hotel": "H2", "arrival_date": "2017-10-02",
                           "nights": 3, "rooms": pt["rooms"]})
        assert pt["breakeven"] == pytest.approx(res["floor_rate"], abs=0.01)


# ----------------------------------------------------------------------
# M3 -- valued like M2; the MILP agrees with checking every choice
# ----------------------------------------------------------------------
M3_WEEK = {"hotel": "H1", "start_date": "2017-10-09", "end_date": "2017-10-15", "offers": [
    {"arrival": "2017-10-09", "nights": 4, "rooms": 40, "room_type": "A", "rate": 60.0},
    {"arrival": "2017-10-10", "nights": 3, "rooms": 30, "room_type": "A", "rate": 45.0},
    {"arrival": "2017-10-11", "nights": 3, "rooms": 50, "room_type": "D", "rate": 55.0},
    {"arrival": "2017-10-09", "nights": 2, "rooms": 25, "room_type": "E", "rate": 20.0}]}


def test_m3_one_group_equals_group_quote(con):
    """EV5: a group alone in the week gets exactly the group quote's floor."""
    import models.m2_littlewood as m2
    for hotel, arrival, nights, rooms in [("H1", "2017-10-09", 4, 15),
                                          ("H2", "2017-12-04", 3, 40),
                                          ("H1", "2017-09-11", 2, 60)]:
        start = pd.Timestamp(arrival)
        res = mbms.run_model(con, "M3", {
            "hotel": hotel, "start_date": arrival,
            "end_date": (start + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
            "offers": [{"arrival": arrival, "nights": nights, "rooms": rooms, "rate": 50.0}]},
            scenario_name="test")
        q = m2.run(con, {"hotel": hotel, "arrival_date": arrival, "nights": nights,
                         "rooms": rooms, "rate": 50.0})
        assert res["offers"][0]["min_rate"] == pytest.approx(q["floor_rate"], abs=0.01)
        assert res["offers"][0]["pickup_share"] == pytest.approx(q["pickup_share"], abs=1e-4)


def test_m3_milp_matches_every_choice(con):
    """The MILP's choice is the best of all 2^n choices, valued exactly."""
    import models.m3_allocation as m3
    res = mbms.run_model(con, "M3", M3_WEEK, scenario_name="test")
    best, value = m3.best_by_enumeration(con, M3_WEEK)
    assert res["accepted_ids"] == best
    assert res["optimal_revenue"] == pytest.approx(value, abs=1.0)


def test_m3_left_out_group_price_is_tight(con):
    """At its quoted price a left-out group adds nothing; one euro less, it loses."""
    import models.m3_allocation as m3
    res = mbms.run_model(con, "M3", M3_WEEK, scenario_name="test")
    chosen = res["accepted_ids"]
    base = m3._subset_value(con, M3_WEEK, chosen)
    for i, row in enumerate(res["offers"]):
        if row["accepted"] or row["min_rate"] is None:
            continue
        at = lambda r: m3._subset_value(con, dict(M3_WEEK, offers=[
            dict(o, rate=r) if j == i else o for j, o in enumerate(M3_WEEK["offers"])]),
            chosen + [i])
        assert at(row["min_rate"]) >= base - 1.0
        assert at(row["min_rate"] - 1) < base


def test_m3_room_values(con):
    """One room's value = month rate x the chance the night would fill;
    nights with plenty of rooms are marked quiet."""
    from scipy import stats as st
    res = mbms.run_model(con, "M3", M3_WEEK, scenario_name="test")
    C = res["capacity"]
    sigma = m1.winning_forecaster(con, "H1")["sigma"]
    for n in res["nights_detail"]:
        free = C - n["group_rooms"]
        v = n["individual_rate"] * st.norm.sf((free - n["forecast_rooms"]) / sigma)
        assert n["room_value"] == pytest.approx(v, abs=0.1)
        assert n["quiet"] == (n["room_value"] < 0.5)


def test_m3_week_after_today_only(con):
    with pytest.raises(ValueError, match="after today"):
        mbms.run_model(con, "M3", dict(M3_WEEK, start_date="2017-08-28",
                                       end_date="2017-09-03", offers=[
            {"arrival": "2017-08-29", "nights": 2, "rooms": 10, "rate": 90.0}]),
            scenario_name="test")

# ----------------------------------------------------------------------
def test_m3_sold_rooms_follow_the_forecast(con):
    """A quiet January week must not be priced as a full house (replay)."""
    res = mbms.run_model(con, "M3", {
        "hotel": "H1", "start_date": "2017-01-09", "end_date": "2017-01-14",
        "pickup_override": 1.0,
        "offers": [{"arrival": "2017-01-09", "nights": 2, "rooms": 20,
                    "room_type": "A", "rate": 30}]}, scenario_name="test")
    assert res["accepted_ids"] == [0]       # empty rooms: any positive rate pays
    assert all(n["quiet"] for n in res["nights_detail"])


# ----------------------------------------------------------------------
# M4 / M5 version 1.1
# ----------------------------------------------------------------------
def test_m4_month_in_hotel_terms(con):
    """Month figures recomputed by hand from the per-night answer."""
    from scipy import stats as st
    res = mbms.run_model(con, "M4", {"hotel": "H1", "month": 8}, scenario_name="test")
    assert res["B_star"] == 193
    B, C, p = res["B_star"], res["capacity"], res["kept"] / res["on_books"]
    s = np.arange(B + 1)
    pm = st.binom.pmf(s, B, p)
    walks = np.maximum(s - C, 0).dot(pm)
    me = res["month_effect"]
    assert me["days"] == 31
    assert me["walk_nights"] == pytest.approx(31 * st.binom.sf(C, B, p), abs=0.1)
    assert me["walked_guests"] == pytest.approx(31 * walks, abs=0.1)
    assert me["walk_fees"] == pytest.approx(31 * walks * res["walk_cost"], abs=2)
    gain = expected_pi(B, C, p, res["adr"], res["walk_cost"]) - expected_pi(C, C, p, res["adr"], res["walk_cost"])
    assert me["extra_revenue"] == pytest.approx(31 * gain, abs=2)


def test_m4_service_cost_lowers_what_a_room_earns(con):
    a = mbms.run_model(con, "M4", {"hotel": "H1", "month": 8}, scenario_name="test")
    b = mbms.run_model(con, "M4", {"hotel": "H1", "month": 8, "service_cost": 30.0},
                       scenario_name="test")
    assert b["month_effect"]["extra_revenue"] < a["month_effect"]["extra_revenue"]
    assert b["B_star"] <= a["B_star"]


def test_m5_occupancy_never_above_full():
    """Very price-sensitive guests (-1.2) used to give 223% occupancy."""
    from models.m5_pricing import TargetNotReachable
    with pytest.raises(TargetNotReachable) as exc:
        required_adr(0.9, 100.0, -1.2, 100.0)
    assert exc.value.reason == "price_sensitive"
    # a lower target than today needs a lower rate: never more rooms than exist
    with pytest.raises(TargetNotReachable) as exc:
        required_adr(0.95, 100.0, -0.5, 60.0)
    assert exc.value.reason == "occupancy_cap"


def test_m5_hotel_sets_its_own_three_levels(con):
    res = mbms.run_model(con, "M5", {"hotel": "H1", "month": 10, "target_uplift": 0.10,
                                     "sensitivities": [-0.2, -0.4, -0.6]}, scenario_name="test")
    assert [s["elasticity"] for s in res["scenarios"]] == [-0.2, -0.4, -0.6]
    with pytest.raises(ValueError):
        mbms.run_model(con, "M5", {"hotel": "H1", "month": 10, "sensitivities": [-0.2, -0.4]},
                       scenario_name="test")


def test_m5_three_answers_and_reality_check(con):
    res = mbms.run_model(con, "M5", {"hotel": "H1", "month": 10, "target_uplift": 0.15},
                         scenario_name="test")
    assert [s["elasticity"] for s in res["scenarios"]] == [-0.3, -0.5, -0.8]
    adrs = [s["required_adr"] for s in res["scenarios"]]
    assert adrs == sorted(adrs)                      # the more guests watch price, the higher
    assert all(s["occupancy"] <= 1 for s in res["scenarios"])
    rc = res["reality_check"]
    hist = con.execute("""SELECT Year, ADR FROM v_kpi_monthly WHERE HotelCode = 'H1'
                          AND MonthNo = 10 ORDER BY Year""").fetchall()
    assert rc["highest_adr"] == pytest.approx(max(a for _, a in hist), abs=0.01)
