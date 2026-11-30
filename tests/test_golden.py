"""
Golden-number regression tests.

These pin the canonical published numbers (report + verified API responses)
so any change that moves them fails loudly here, before it can reach the
report or the interface:

  M1  H1, 28 nights          first forecast night 2017-09-01, total 4,827 rooms
  M2  H1 2016-08-15, 3n, 25 rooms @ EUR 100   accept, Delta +EUR 521,
      breakeven EUR 93.05, y* 171.4
  M3  H1 2017-01-09..15, the 4 default offers   Z* EUR 83,368, 2 of 4 accepted
  M4  H1 High season, defaults    B* = 192 (+5 over capacity 187)
  M5  H1 Low, elasticity -0.8, target +20%     required ADR EUR 140.66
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
    if "H1" not in stored_backtest(con):
        pytest.skip("no stored M1 backtest -- canonical M2 defaults are only "
                    "defined for the published configuration "
                    "(run experiments/backtest_m1.py)")
    res = mbms.run_model(con, "M2", {
        "hotel": "H1", "arrival_date": "2016-08-15", "nights": 3,
        "rooms": 25, "rate": 100.0}, scenario_name="golden")
    assert res["accept"] is True
    assert res["delta_revenue"] == pytest.approx(521.0, abs=1.0)
    assert res["breakeven_rate"] == pytest.approx(93.05, abs=0.01)
    assert res["y_star"] == pytest.approx(171.4, abs=0.1)
    assert res["warnings"] == []          # sigma came from the stored backtest


# ----------------------------------------------------------------------
# M3 -- allocation (the interface's default week and its 4 default offers)
# ----------------------------------------------------------------------
M3_DEFAULT_OFFERS = [
    {"arrival": "2017-01-09", "nights": 5, "rooms": 12, "room_type": "A", "rate": 55},
    {"arrival": "2017-01-12", "nights": 3, "rooms": 15, "room_type": "A", "rate": 50},
    {"arrival": "2017-01-11", "nights": 4, "rooms": 25, "room_type": "B", "rate": 38},
    {"arrival": "2017-01-09", "nights": 6, "rooms": 40, "room_type": "B", "rate": 30},
]


def test_golden_m3_h1_default_week(con):
    res = mbms.run_model(con, "M3", {
        "hotel": "H1", "start_date": "2017-01-09", "end_date": "2017-01-15",
        "offers": [dict(o) for o in M3_DEFAULT_OFFERS]}, scenario_name="golden")
    assert res["optimal_revenue"] == pytest.approx(83_368.0, abs=1.0)
    assert res["accepted_ids"] == [0, 1]        # the two type-A offers


# ----------------------------------------------------------------------
# M4 -- overbooking
# ----------------------------------------------------------------------
def test_golden_m4_h1_high(con):
    res = mbms.run_model(con, "M4", {"hotel": "H1", "season": "High"},
                         scenario_name="golden")
    assert res["B_star"] == 192
    assert res["overbooking_level"] == 5        # B* - capacity(187)
    assert res["hit_scan_bound"] is False


# ----------------------------------------------------------------------
# M5 -- pricing by goal seeking
# ----------------------------------------------------------------------
def test_golden_m5_h1_low(con):
    res = mbms.run_model(con, "M5", {"hotel": "H1", "season": "Low",
                                     "elasticity": -0.8, "target_uplift": 0.20},
                         scenario_name="golden")
    assert res["reachable"] is True
    assert res["required_adr"] == pytest.approx(140.66, abs=0.01)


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
