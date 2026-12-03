"""The desk view applies the last logged allocation plan; it never re-solves.

`GET /api/m3/latest/{hotel}` exists so the operations desk can read the bid
prices the revenue manager's plan already produced. The test pins that the
response is the stored run read back verbatim -- not a fresh LP solve whose
duals could differ -- and that a hotel with no plan is a clean 404.
"""

import json

import pytest


def _client(monkeypatch):
    from fastapi.testclient import TestClient

    import api

    # The session fixture holds a read-write connection; route the endpoint
    # through the same mode (queries are identical).
    monkeypatch.setattr(api, "get_db", api.get_db_rw)
    return TestClient(api.app)


def test_latest_plan_is_the_stored_run(con, monkeypatch):
    client = _client(monkeypatch)
    r = client.get("/api/m3/latest/H1")
    assert r.status_code == 200
    d = r.json()

    assert len(d["window"]) == 2
    assert d["bid_prices"], "the plan logged for H1 must carry bid prices"
    for b in d["bid_prices"]:
        assert set(b) == {"date", "room_type", "bid_price"}
        assert d["window"][0] <= b["date"] <= d["window"][1]
        assert b["bid_price"] > 0

    stored = con.execute(
        """SELECT result FROM fact_scenario_run
           WHERE model_id = 'M3'
             AND json_extract_string(params, '$.hotel') = 'H1'
           ORDER BY run_at DESC LIMIT 1""").fetchone()[0]
    stored = json.loads(stored)
    assert d["bid_prices"] == stored["bid_prices"]
    assert d["window"] == stored["window"]
    assert d["accepted_count"] == len(stored.get("accepted_ids") or [])


def test_unknown_hotel_is_404(con, monkeypatch):
    client = _client(monkeypatch)
    assert client.get("/api/m3/latest/H9").status_code == 404
