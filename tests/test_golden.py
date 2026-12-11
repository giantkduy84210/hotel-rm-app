"""
Golden-number regression tests.

These pin the canonical published numbers (report + verified API responses)
so any change that moves them fails loudly here, before it can reach the
report or the interface:

  M1  H1, 28 nights          first forecast night 2017-09-01, total 4,827 rooms
  M2  H1 2016-08-15, 3n, 25 rooms @ EUR 100   reject, Delta -EUR 1,016,
      breakeven EUR 113.55, y* 180.1, p_H EUR 177.22 (August stay-month ADR)
  M3  H1 2017-10-09..15, 4 offers              EUR 72,006, groups 1-3 first, group 4 needs EUR 27.61
  M4  H1 August, defaults    B* = 193 (+6 over capacity 187)
  M5  H1 January, elasticity -0.8, target +20%  required ADR EUR 140.49
  dashboard H1   793 nights / 80.5% occupancy / ADR 96.60 / RevPAR 77.71

The M2 defaults read sigma from the stored M1 backtest (model_catalog.metrics).
On a freshly built warehouse without a stored backtest that scenario is not
the published configuration, so the test skips with a reason instead of
failing; every other golden is backtest-independent.
"""

import json

import pytest

import mbms

pytestmark = pytest.mark.usefixtures("con")


def stored_backtest(con) -> dict:
    raw = con.execute(
        "SELECT metrics FROM model_catalog WHERE model_id = 'M1'").fetchone()[0]
    return json.loads(raw) if raw else {}


# ----------------------------------------------------------------------
# M1 -- demand forecast
# ----------------------------------------------------------------------
def test_golden_m1_h1_28d(con):
    res = mbms.run_model(con, "M1", {"hotel": "H1", "horizon": 28},
                         scenario_name="golden")
    assert res["method"] == "holt_winters"
    assert res["forecast"][0]["date"] == "2017-09-01"
    assert res["forecast"][0]["rooms"] == pytest.approx(173.2, abs=0.15)
    assert res["total_rooms"] == pytest.approx(4827.0, abs=1.0)


# ----------------------------------------------------------------------
# M2 -- Littlewood group decision (the published canonical request)
# ----------------------------------------------------------------------
def test_golden_m2_h1_canonical_request(con):
    """The version 1.0 request replayed (full use, as 1.0 assumed): every
    night now counts, so the floor rises from 113.56 to 119.67."""
    if "H1" not in stored_backtest(con):
        pytest.skip("no stored M1 backtest -- canonical M2 defaults are only "
                    "defined for the published configuration "
                    "(run experiments/backtest_m1.py)")
    res = mbms.run_model(con, "M2", {
        "hotel": "H1", "arrival_date": "2016-08-15", "nights": 3,
        "rooms": 25, "rate": 100.0, "pickup_override": 1.0}, scenario_name="golden")
    assert res["month"] == 8 and res["month_name"] == "August"
    assert res["floor_rate"] == pytest.approx(119.67, abs=0.01)
    assert res["max_rooms_at_rate"] == 8
    assert res["decisive_night"] == "2016-08-17"
    assert res["delta_revenue"] == pytest.approx(-1_475.0, abs=1.0)
    assert res["p_H"] == pytest.approx(177.23, abs=0.01)
    assert res["warnings"] == []          # sigma came from the stored backtest


GOLDEN_M2_NEW = {"floor": 1.63}


def test_golden_m2_new_example(con):
    """The new worked example (C11): H1, 15 rooms, 4 nights from 9 Oct 2017,
    asking 60 EUR, quoted on 31 Aug 2017."""
    if "H1" not in stored_backtest(con):
        pytest.skip("no stored M1 backtest")
    res = mbms.run_model(con, "M2", {
        "hotel": "H1", "arrival_date": "2017-10-09", "nights": 4,
        "rooms": 15, "rate": 60.0}, scenario_name="golden")
    assert res["pickup_share"] == pytest.approx(0.7858, abs=1e-4)
    assert res["floor_rate"] == pytest.approx(GOLDEN_M2_NEW["floor"], abs=0.01)
    assert res["reference_rate"] == pytest.approx(67.12, abs=0.01)
    assert res["max_rooms_at_rate"] == 15 and res["all_rooms_fit"] is True


# ----------------------------------------------------------------------
# M3 -- allocation (the interface's default week and its 4 default offers)
# ----------------------------------------------------------------------
M3_DEFAULT_OFFERS = [
    {"arrival": "2017-01-09", "nights": 5, "rooms": 12, "room_type": "A", "rate": 55},
    {"arrival": "2017-01-12", "nights": 3, "rooms": 15, "room_type": "A", "rate": 50},
    {"arrival": "2017-01-11", "nights": 4, "rooms": 25, "room_type": "B", "rate": 38},
    {"arrival": "2017-01-09", "nights": 6, "rooms": 40, "room_type": "B", "rate": 30},
]


def test_golden_m3_h1_old_default_week_replayed(con):
    """The version 1.0 default week replayed with full use: same choice (the
    two type-A offers; type B holds one room), revenue now expected value."""
    res = mbms.run_model(con, "M3", {
        "hotel": "H1", "start_date": "2017-01-09", "end_date": "2017-01-15",
        "pickup_override": 1.0,
        "offers": [dict(o) for o in M3_DEFAULT_OFFERS]}, scenario_name="golden")
    assert res["optimal_revenue"] == pytest.approx(34_163.0, abs=1.0)
    assert res["accepted_ids"] == [0, 1]
    assert all(n["quiet"] for n in res["nights_detail"])


M3_NEW_WEEK = [
    {"arrival": "2017-10-09", "nights": 4, "rooms": 40, "room_type": "A", "rate": 60},
    {"arrival": "2017-10-10", "nights": 3, "rooms": 30, "room_type": "A", "rate": 45},
    {"arrival": "2017-10-11", "nights": 3, "rooms": 50, "room_type": "D", "rate": 55},
    {"arrival": "2017-10-09", "nights": 2, "rooms": 25, "room_type": "E", "rate": 20},
]


def test_golden_m3_h1_new_default_week(con):
    """The screen's default week (after today): groups 1-3 first, group 4
    would need at least EUR 27.61."""
    res = mbms.run_model(con, "M3", {
        "hotel": "H1", "start_date": "2017-10-09", "end_date": "2017-10-15",
        "offers": [dict(o) for o in M3_NEW_WEEK]}, scenario_name="golden")
    assert res["optimal_revenue"] == pytest.approx(72_006.0, abs=1.0)
    assert res["accepted_ids"] == [0, 1, 2]
    assert res["offers"][3]["min_rate"] == pytest.approx(27.61, abs=0.01)


# ----------------------------------------------------------------------
# M4 -- overbooking
# ----------------------------------------------------------------------
def test_golden_m4_h1_august(con):
    res = mbms.run_model(con, "M4", {"hotel": "H1", "month": 8},
                         scenario_name="golden")
    assert res["month"] == 8 and res["month_name"] == "August"
    assert res["adr"] == pytest.approx(177.22, abs=0.01)   # v_kpi_month_of_year
    assert res["B_star"] == 193
    assert res["overbooking_level"] == 6        # B* - capacity(187)
    assert res["hit_scan_bound"] is False


# ----------------------------------------------------------------------
# M5 -- pricing by goal seeking
# ----------------------------------------------------------------------
def test_golden_m5_h1_january(con):
    """Version 1.0's example, replayed on the pooled baseline."""
    res = mbms.run_model(con, "M5", {"hotel": "H1", "month": 1, "baseline": "pooled",
                                     "elasticity": -0.8, "target_uplift": 0.20},
                         scenario_name="golden")
    assert res["month"] == 1 and res["month_name"] == "January"
    assert res["reachable"] is True
    assert res["required_adr"] == pytest.approx(140.49, abs=0.01)


def test_golden_m5_three_answers_pooled_august(con):
    """The plan's check: H1 August, +15%, pooled baseline."""
    res = mbms.run_model(con, "M5", {"hotel": "H1", "month": 8, "baseline": "pooled",
                                     "target_uplift": 0.15}, scenario_name="golden")
    assert [s["required_adr"] for s in res["scenarios"]] == pytest.approx(
        [216.38, 234.38, 356.46], abs=0.01)


@pytest.mark.parametrize("hotel,target,adr", [("H1", 73.55, 91.25), ("H2", 118.80, None)])
def test_golden_m5_october_last_year(con, hotel, target, adr):
    """D16: October 2017 planned against October 2016, +15%, normal guests."""
    res = mbms.run_model(con, "M5", {"hotel": hotel, "month": 10, "target_uplift": 0.15},
                         scenario_name="golden")
    assert res["baseline_year"] == 2016
    assert res["target_revpar"] == pytest.approx(target, abs=0.01)
    if adr is not None:
        assert res["required_adr"] == pytest.approx(adr, abs=0.01)


# ----------------------------------------------------------------------
# dashboard KPIs (the numbers the dashboard page shows for H1)
# ----------------------------------------------------------------------
def test_golden_dashboard_h1(con, monkeypatch):
    from fastapi.testclient import TestClient
    import api
    # the session fixture holds a read-write connection; DuckDB refuses a
    # read-only connection to the same file alongside it, so route the
    # endpoint through the same read-write mode (the queries are identical).
    # No TestClient context manager: the lifespan would re-run init_mbms,
    # which the fixture already did.
    monkeypatch.setattr(api, "get_db", api.get_db_rw)
    client = TestClient(api.app)
    r = client.get("/api/dashboard/H1")
    assert r.status_code == 200
    k = r.json()["kpis"]
    assert k["nights"] == 793
    assert k["capacity"] == 187
    assert k["occupancy_pct"] == pytest.approx(80.5, abs=0.05)
    assert k["adr"] == pytest.approx(96.60, abs=0.005)
    assert k["revenue"] == pytest.approx(11_524_246.0, abs=1.0)
    # RevPAR identity: revenue / (capacity x nights) -- the EUR 77.71 the
    # report quotes for H1
    assert k["revenue"] / (k["capacity"] * k["nights"]) == pytest.approx(77.71, abs=0.005)
