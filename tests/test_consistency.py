"""EV5 -- the screens agree with each other and with the warehouse.

  * the Dashboard figures equal a direct sum over the fact table;
  * the group quote, the week allocation and the Forecast screen use the
    same forecasting method (D8);
  * a group alone in the week gets the group quote's rate (D13, also in
    test_models);
  * the booking limit for a month and the arrival-night limit for a night
    of that month (same days ahead) are the same number;
  * every decision is for after today (also in test_model_contracts).
"""

import pytest

import mbms
import models.m1_forecast as m1
import models.m2_littlewood as m2
import models.m3_allocation as m3


@pytest.mark.parametrize("hotel", ["H1", "H2"])
def test_dashboard_equals_warehouse(con, monkeypatch, hotel):
    from fastapi.testclient import TestClient
    import api
    monkeypatch.setattr(api, "get_db", api.get_db_rw)
    k = TestClient(api.app).get(f"/api/dashboard/{hotel}").json()["kpis"]
    rev, sold = con.execute("""
        SELECT SUM(f.RevenueRealised), COUNT(*)
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d ON d.DateKey = f.DateKey
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND d.InModelWindow = 1""",
        [hotel]).fetchone()
    assert k["revenue"] == pytest.approx(rev, abs=1.0)
    assert k["adr"] == pytest.approx(rev / sold, abs=0.01)


@pytest.mark.parametrize("hotel", ["H1", "H2"])
def test_one_forecast_method_everywhere(con, hotel):
    best, _ = m1.best_method(con, hotel)
    quote = mbms.run_model(con, "M2", {"hotel": hotel, "arrival_date": "2017-10-12",
                                       "nights": 2, "rooms": 10}, scenario_name="contract")
    week = mbms.run_model(con, "M3", {
        "hotel": hotel, "start_date": "2017-10-09", "end_date": "2017-10-15",
        "offers": [{"arrival": "2017-10-12", "nights": 2, "rooms": 10, "rate": 50.0}]},
        scenario_name="contract")
    assert quote["forecast_method"] == week["forecast_method"] == best


def test_month_limit_equals_arrival_night_limit(con):
    month = mbms.run_model(con, "M4", {"hotel": "H1", "month": 9, "year": 2017},
                           scenario_name="contract")
    night = mbms.run_model(con, "M4", {"hotel": "H1", "month": 9, "cutoff": 7},
                           scenario_name="contract")
    assert month["B_star"] == night["B_star"]


def test_group_alone_in_week_equals_quote(con):
    offer = {"arrival": "2017-10-12", "nights": 3, "rooms": 25, "rate": 70.0}
    week = m3.run(con, {"hotel": "H1", "start_date": "2017-10-09", "end_date": "2017-10-15",
                        "offers": [offer]})
    quote = m2.run(con, {"hotel": "H1", "arrival_date": offer["arrival"],
                         "nights": offer["nights"], "rooms": offer["rooms"]})
    assert week["offers"][0]["min_rate"] == pytest.approx(quote["floor_rate"], abs=0.01)
