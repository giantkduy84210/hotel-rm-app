"""
One forecasting method end to end (PLAN D8): M2 and M3 use the method that
won the stored backtest for the hotel, with that method's own pooled error.
H1's winner is Holt-Winters (so H1 results are unchanged); H2's winner is the
seven-day seasonal naive ("same night last week").
"""

import json

import numpy as np
import pandas as pd
import pytest

import mbms
import models.m1_forecast as m1
import models.m2_littlewood as m2
import models.m3_allocation as m3


def _stored(con):
    raw = con.execute("SELECT metrics FROM model_catalog WHERE model_id = 'M1'").fetchone()[0]
    return json.loads(raw) if raw else None


@pytest.fixture
def stored(con):
    s = _stored(con)
    if not s:
        pytest.skip("no stored M1 backtest")
    return s


@pytest.mark.parametrize("hotel", ["H1", "H2"])
def test_winner_and_its_own_sigma(con, stored, hotel):
    fc = m1.winning_forecaster(con, hotel)
    assert fc["method"] == stored[hotel]["winner"]
    row = next(r for r in stored[hotel]["metrics"] if r["method"] == fc["method"])
    assert fc["sigma"] == pytest.approx(row["sigma_pooled"])
    assert fc["source"] == "backtest" and fc["warning"] is None


def test_known_winners(con, stored):
    assert m1.winning_forecaster(con, "H1")["method"] == "holt_winters"
    assert m1.winning_forecaster(con, "H2")["method"] == "snaive7"
    assert m1.winning_forecaster(con, "H2")["sigma"] == pytest.approx(39.73, abs=0.01)


def test_m2_h2_uses_last_week_forecast(con, stored):
    """mu recomputed by hand: same night last week x non-group share."""
    d = m2.transient_inputs(con, "H2", "2017-08-11")
    series = m1.read_series(con, "H2")
    cutoff = series.index[series.index < np.datetime64("2017-08-11")][-1]
    last7 = series[:cutoff].iloc[-7:].to_numpy()
    assert d["forecast_method"] == "snaive7"
    assert d["mu"] == pytest.approx(float(last7[0]) * d["transient_share"], rel=1e-9)
    assert d["sigma"] == pytest.approx(39.73, abs=0.01)


def test_m2_h1_canonical_unchanged(con, stored):
    res = mbms.run_model(con, "M2", {"hotel": "H1", "arrival_date": "2016-08-15",
                                     "nights": 1, "rooms": 25, "rate": 100.0,
                                     "pickup_override": 1.0},
                         scenario_name="test")
    assert res["breakeven_rate"] == pytest.approx(113.56, abs=0.01)
    assert res["sigma"] == pytest.approx(26.4, abs=0.05)


def test_m3_future_week_matches_forecast_screen(con, stored):
    """A future week in M3 gets exactly the numbers the Forecast screen shows
    for those nights (same method, same dates)."""
    res = mbms.run_model(con, "M1", {"hotel": "H2", "horizon": 28}, scenario_name="test")
    screen = {r["date"]: r["rooms"] for r in res["forecast"]}
    dates = pd.date_range("2017-09-11", "2017-09-17")
    d_hat = m3._forecast_per_night(con, "H2", dates)
    for d in dates:
        k = d.strftime("%Y-%m-%d")
        assert d_hat[k] == pytest.approx(screen[k], abs=0.05)


def test_fallback_is_announced(con):
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute("UPDATE model_catalog SET metrics = NULL WHERE model_id = 'M1'")
        fc = m1.winning_forecaster(con, "H2")
        assert fc["method"] == "holt_winters" and fc["source"] == "fallback"
        assert fc["sigma"] == m1.FALLBACK_SIGMA and fc["warning"]
        res = mbms.run_model(con, "M2", {"hotel": "H2", "arrival_date": "2017-09-11",
                                         "nights": 2, "rooms": 10, "rate": 60.0},
                             scenario_name="test")
        assert res["warnings"], "a fallback must never be silent"
    finally:
        con.execute("ROLLBACK")
