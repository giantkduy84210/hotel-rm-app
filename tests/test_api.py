

def test_decision_saved_once_and_removable(tmp_path, monkeypatch):
    import api
    from fastapi.testclient import TestClient
    monkeypatch.setattr(api, "STATE_PATH", tmp_path / "saved_work.json")
    c = TestClient(api.app)
    body = {"hotel": "H1", "screen": "Rate for a month", "summary": "October: rate 73.20"}
    a = c.post("/api/decisions", json=body).json()
    b = c.post("/api/decisions", json=body).json()
    assert a["id"] == b["id"]
    assert len(c.get("/api/decisions/H1").json()["decisions"]) == 1
    assert c.delete(f"/api/decisions/{a['id']}").status_code == 200
    assert c.get("/api/decisions/H1").json()["decisions"] == []
    assert c.delete(f"/api/decisions/{a['id']}").status_code == 404


def test_deleting_a_kept_request_removes_its_decision(tmp_path, monkeypatch):
    import api
    from fastapi.testclient import TestClient
    monkeypatch.setattr(api, "STATE_PATH", tmp_path / "saved_work.json")
    c = TestClient(api.app)
    r = c.post("/api/requests", json={"hotel": "H1", "name": "Coach tour", "arrival": "2099-01-01",
                                      "nights": 2, "rooms": 10, "rate": 50}).json()
    c.post("/api/decisions", json={"hotel": "H1", "screen": "Group quote", "summary": "Coach tour kept",
                                   "details": {"request_id": r["id"]}})
    c.post("/api/decisions", json={"hotel": "H1", "screen": "Booking limits", "summary": "other"})
    assert c.delete(f"/api/requests/{r['id']}").status_code == 200
    left = [d["summary"] for d in c.get("/api/decisions/H1").json()["decisions"]]
    assert left == ["other"]


def test_rollup_revenue_per_room_is_revenue_over_rooms_and_days():
    import api
    from fastapi.testclient import TestClient
    c = TestClient(api.app)
    rev = {r["period"]: r["value"] for r in c.get("/api/olap/H1/rollup?level=month&measure=revenue").json()["rows"]}
    rp = {r["period"]: r["value"] for r in c.get("/api/olap/H1/rollup?level=month&measure=revpar").json()["rows"]}
    assert rp.keys() == rev.keys()
    cap, month = 187, "2016-08"          # 31 days
    assert abs(rp[month] - rev[month] / (cap * 31)) < 0.02
