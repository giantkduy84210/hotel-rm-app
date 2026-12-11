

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
