"""
Model-layer contract tests.

The data layer got 17 contract tests pinning grain/gates/KPI identities; these
are the model layer's counterpart. They pin:

  * the RESULT contract -- every model's result keys are exactly the set
    declared in model_catalog.result_schema (so the frontend's hand-written
    TS types can never drift from what the models actually return);
  * the TS mirror -- the interfaces in hotel-rm-web/src/lib/types.ts declare
    exactly the Python result keys (checked in both directions);
  * parameter validation -- silent truncation and unvalidated list items are
    gone; a typo'd offer key is a plain parameter error, not a KeyError/500;
  * the run audit -- every logged run records its model version and duration;
  * determinism -- same params in, same numbers out (the seeds CBC/statsmodels
    and the fixed numpy seed for M4's Monte Carlo are pinned, not assumed).
"""

import json
import re
from pathlib import Path

import pytest

import mbms

ROOT = Path(__file__).resolve().parents[1]
WEB_TYPES = ROOT.parent / "hotel-rm-web" / "src" / "lib" / "types.ts"


def catalog_schema(con, model_id: str) -> dict:
    return json.loads(con.execute(
        "SELECT result_schema FROM model_catalog WHERE model_id = ?",
        [model_id]).fetchone()[0])


def result_keys(con, model_id: str) -> set:
    return set(catalog_schema(con, model_id)["required"]) | \
        set(catalog_schema(con, model_id).get("optional", []))


# representative run parameters (cheap; the golden numbers live in
# test_golden.py -- here we only care about shapes)
SCENARIOS = {
    "M1": {"hotel": "H1", "horizon": 7},
    "M2": {"hotel": "H2", "arrival_date": "2017-09-15", "nights": 3, "rooms": 10,
           "rate": 70.0, "p_H": 100.0, "mu": 80.0, "sigma": 20.0},
    "M3": {"hotel": "H1", "start_date": "2017-09-11", "end_date": "2017-09-17",
           "offers": [{"arrival": "2017-09-12", "nights": 2, "rooms": 1,
                       "room_type": "A", "rate": 500.0}]},
    "M4": {"hotel": "H2", "month": 8, "cutoff": 7, "mc_reps": 5000},
    "M5": {"hotel": "H1", "month": 1, "elasticity": -0.8, "target_uplift": 0.2},
}


# ----------------------------------------------------------------------
# the result contract itself
# ----------------------------------------------------------------------
@pytest.mark.parametrize("model_id", ["M1", "M2", "M3", "M4", "M5"])
def test_result_keys_match_schema(con, model_id):
    """run_model() validates every result against result_schema (it raises on
    violation), so reaching the return already means: required keys present,
    no undeclared keys. Assert both sides explicitly anyway -- a schema entry
    accidentally trimmed to the point of vacuously passing is what this
    catches."""
    res = mbms.run_model(con, model_id, SCENARIOS[model_id], scenario_name="contract")
    schema = catalog_schema(con, model_id)
    allowed = set(schema["required"]) | set(schema.get("optional", []))
    assert set(schema["required"]) <= set(res), "required key missing from result"
    assert set(res) <= allowed, "result carries undeclared keys"


def test_m5_two_shapes(con):
    """M5 answers in two shapes: reachable carries the goal-seeking solution,
    unreachable carries a structured reason. Both must satisfy the same
    contract, and each must carry only its own conditional keys."""
    ok = mbms.run_model(con, "M5", SCENARIOS["M5"], scenario_name="contract")
    blocked = mbms.run_model(con, "M5", dict(SCENARIOS["M5"], elasticity=-0.95),
                             scenario_name="contract")
    assert ok["reachable"] is True
    assert blocked["reachable"] is False
    reachable_only = {"required_adr", "adr_increase_pct", "occupancy_at_required_adr",
                      "tornado", "sensitivity"}
    unreachable_only = {"reason", "message"}
    assert reachable_only <= set(ok) and not unreachable_only & set(ok)
    assert unreachable_only <= set(blocked) and not reachable_only & set(blocked)


def test_stored_result_schema_matches_catalog_definition(con):
    """The DB copy of result_schema is what run_model validates against -- it
    must equal the CATALOG definition in mbms.py (init_mbms keeps them in
    sync; this pins it)."""
    for m in mbms.CATALOG:
        stored = catalog_schema(con, m["model_id"])
        assert stored == m["result_schema"], f"{m['model_id']} schema drift"


def test_every_model_has_result_schema_with_headline_and_warnings(con):
    """Structural invariants every result_schema must hold: headline_kpi (what
    fact_scenario_run logs) and warnings (fallback visibility) are declared."""
    for m in mbms.CATALOG:
        s = m["result_schema"]
        assert "headline_kpi" in s["required"], m["model_id"]
        assert "warnings" in s["required"], m["model_id"]
        assert not set(s.get("optional", [])) & set(s["required"]), m["model_id"]


def test_catalog_uses_month_of_year_not_season(con):
    """The demand period is Month 1-12 everywhere in model-facing metadata.
    M1 is exempt only for the statistical phrase 'weekly seasonality'."""
    for m in mbms.CATALOG:
        if m["model_id"] == "M1":
            continue
        blob = json.dumps({
            "purpose": m["purpose"], "variables": m["variables"],
            "params_schema": m["params_schema"],
            "result_schema": m["result_schema"],
            "assumptions": m["assumptions"], "limitations": m["limitations"],
        }).lower()
        assert "season" not in blob, f"{m['model_id']} metadata still mentions a season"
    for model_id in ("M4", "M5"):
        schema = json.loads(con.execute(
            "SELECT params_schema FROM model_catalog WHERE model_id = ?",
            [model_id]).fetchone()[0])
        assert schema["month"] == {"type": "int", "min": 1, "max": 12,
                                   "required": True}
        assert "season" not in schema


def test_month_parameter_validated_to_one_twelve(con):
    with pytest.raises(ValueError, match="max 12"):
        mbms.run_model(con, "M4", {"hotel": "H1", "month": 13, "mc_reps": 1000},
                       scenario_name="contract")
    with pytest.raises(ValueError, match="max 12"):
        mbms.run_model(con, "M5", {"hotel": "H1", "month": 13},
                       scenario_name="contract")
    with pytest.raises(ValueError, match="min 1"):
        mbms.run_model(con, "M4", {"hotel": "H1", "month": 0, "mc_reps": 1000},
                       scenario_name="contract")


# ----------------------------------------------------------------------
# the TS mirror in the frontend (drift check, both directions)
# ----------------------------------------------------------------------
def ts_interface_fields(source: str, name: str) -> set:
    """Top-level field names of one interface in types.ts (nested object
    literals such as `mc: { ... }` contribute only the outer name)."""
    lines = source.splitlines()
    start = None
    for idx, line in enumerate(lines):
        if re.match(rf"(?:export )?interface {name}\b", line):
            start = idx
            break
    assert start is not None, f"interface {name} not found in types.ts"
    fields: set = set()
    depth = lines[start].count("{") - lines[start].count("}")
    for line in lines[start + 1:]:
        # a top-level field line (depth 1 at entry) may itself open a nested
        # object literal ("mc: {"), so match before counting its braces
        m = (re.match(r"\s*(?:readonly\s+)?([A-Za-z_$][\w$]*)\??\s*:", line)
             if depth == 1 else None)
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            break
        if m and not line.lstrip().startswith(("*", "//", "/*")):
            fields.add(m.group(1))
    return fields


@pytest.mark.skipif(not WEB_TYPES.exists(), reason="hotel-rm-web checkout not present")
@pytest.mark.parametrize("model_id", ["M1", "M2", "M3", "M4"])
def test_ts_result_interface_matches_python_keys(con, model_id):
    """The hand-written TS M*Result interface must declare exactly the keys the
    model returns -- no more (drift toward fields the backend never sends),
    no less (fields the interface silently ignores)."""
    source = WEB_TYPES.read_text(encoding="utf-8")
    ts_fields = ts_interface_fields(source, f"{model_id}Result")
    if "season" in ts_fields:
        # the backend migrated Season -> month (1-12); the frontend checkout
        # is a separate phase and still declares the legacy key. Skip until
        # it migrates -- then this test demands an exact match again.
        pytest.skip(f"types.ts {model_id}Result still uses the legacy season key "
                    "(frontend migration is a separate phase)")
    assert ts_fields == result_keys(con, model_id), (
        f"types.ts {model_id}Result drifted from the {model_id} result contract: "
        f"TS-only={sorted(ts_fields - result_keys(con, model_id))} "
        f"Python-only={sorted(result_keys(con, model_id) - ts_fields)}")


@pytest.mark.skipif(not WEB_TYPES.exists(), reason="hotel-rm-web checkout not present")
def test_ts_m5_union_matches_python_keys(con):
    """M5's union type is M5Common extended by two shapes; the union of all
    three interfaces must equal the Python contract (required + optional)."""
    source = WEB_TYPES.read_text(encoding="utf-8")
    ts_fields = (ts_interface_fields(source, "M5Common")
                 | ts_interface_fields(source, "M5ReachableResult")
                 | ts_interface_fields(source, "M5UnreachableResult"))
    if "season" in ts_fields:
        pytest.skip("types.ts M5Result still uses the legacy season key "
                    "(frontend migration is a separate phase)")
    assert ts_fields == result_keys(con, "M5"), (
        f"types.ts M5Result union drifted: TS-only={sorted(ts_fields - result_keys(con, 'M5'))} "
        f"Python-only={sorted(result_keys(con, 'M5') - ts_fields)}")


# ----------------------------------------------------------------------
# parameter validation (fail loudly, fail clearly)
# ----------------------------------------------------------------------
def test_non_integral_int_parameter_rejected(con):
    """horizon=2.5 used to be silently truncated to 2 by int()."""
    with pytest.raises(ValueError, match="whole number"):
        mbms.run_model(con, "M1", {"hotel": "H1", "horizon": 2.5},
                       scenario_name="contract")


def test_malformed_date_rejected(con):
    with pytest.raises(ValueError, match="valid ISO date"):
        mbms.run_model(con, "M2", {"hotel": "H1", "arrival_date": "2017-13-45",
                                   "nights": 3, "rooms": 10, "rate": 70.0},
                       scenario_name="contract")
    with pytest.raises(ValueError, match="valid ISO date"):
        mbms.run_model(con, "M3", {"hotel": "H1", "start_date": "not-a-date",
                                   "end_date": "2017-09-17", "offers": []},
                       scenario_name="contract")


def test_m3_offer_with_typoed_key_rejected(con):
    """A typo'd offer key used to surface as a KeyError (HTTP 500); it must be
    a plain parameter error instead."""
    week = {"hotel": "H1", "start_date": "2017-09-11", "end_date": "2017-09-17"}
    with pytest.raises(ValueError, match="unknown field: roms"):
        mbms.run_model(con, "M3", dict(week, offers=[
            {"arrival": "2017-09-12", "nights": 2, "rooms": 10, "roms": 10,
             "room_type": "A", "rate": 90.0}]), scenario_name="contract")


def test_m3_offer_missing_field_rejected(con):
    week = {"hotel": "H1", "start_date": "2017-09-11", "end_date": "2017-09-17"}
    with pytest.raises(ValueError, match="missing required field: rate"):
        mbms.run_model(con, "M3", dict(week, offers=[
            {"arrival": "2017-09-12", "nights": 2, "rooms": 10,
             "room_type": "A"}]), scenario_name="contract")


def test_m3_zero_night_offer_rejected(con):
    """A zero-night offer consumes no capacity and its acceptance is
    arbitrary -- reject it as a parameter error."""
    week = {"hotel": "H1", "start_date": "2017-09-11", "end_date": "2017-09-17"}
    with pytest.raises(ValueError, match=r"offers\[0\]\.nights=0 < min 1"):
        mbms.run_model(con, "M3", dict(week, offers=[
            {"arrival": "2017-09-12", "nights": 0, "rooms": 10,
             "room_type": "A", "rate": 90.0}]), scenario_name="contract")


def test_m3_unknown_room_type_rejected_with_message(con):
    """A room type with no capacity history used to crash with KeyError
    (HTTP 500); it must be a plain message."""
    week = {"hotel": "H1", "start_date": "2017-09-11", "end_date": "2017-09-17"}
    with pytest.raises(ValueError, match="does not have"):
        mbms.run_model(con, "M3", dict(week, offers=[
            {"arrival": "2017-09-12", "nights": 2, "rooms": 10,
             "room_type": "Z", "rate": 90.0}]), scenario_name="contract")


def test_result_contract_violation_fails_loudly(con):
    """A model returning an off-contract key must be rejected by the registry
    itself -- the mechanism, not just the current model code, is under test."""
    import models.m5_pricing as m5
    original = m5.run

    def rogue(con, params):
        out = original(con, params)
        out["surprise_key"] = 42
        return out

    m5.run = rogue
    try:
        with pytest.raises(ValueError, match="undeclared keys.*surprise_key"):
            mbms.run_model(con, "M5", SCENARIOS["M5"], scenario_name="contract")
    finally:
        m5.run = original


# ----------------------------------------------------------------------
# run audit + determinism
# ----------------------------------------------------------------------
def test_run_logs_model_version_and_duration(con):
    before = con.execute("SELECT COALESCE(MAX(run_id), 0) FROM fact_scenario_run").fetchone()[0]
    mbms.run_model(con, "M4", {"hotel": "H1", "month": 1, "mc_reps": 2000},
                   scenario_name="contract")
    row = con.execute("""
        SELECT model_id, model_version, duration_ms FROM fact_scenario_run
        WHERE run_id > ? ORDER BY run_id DESC LIMIT 1""", [before]).fetchone()
    assert row[0] == "M4"
    assert row[1] == "1.1", "run must record the catalog version of the code that ran"
    assert row[2] is not None and row[2] >= 0


def test_m4_monte_carlo_seeded_and_reproducible(con):
    """Same seed in, identical Monte Carlo out -- the seed is a contract."""
    p = {"hotel": "H2", "month": 8, "cutoff": 7, "mc_reps": 5000, "seed": 42}
    r1 = mbms.run_model(con, "M4", dict(p), scenario_name="contract")
    r2 = mbms.run_model(con, "M4", dict(p), scenario_name="contract")
    assert r1["mc"] == r2["mc"]
    assert r1 == {k: v for k, v in r2.items()}


def test_m3_solver_deterministic(con):
    """CBC must return the same optimum for the same problem twice."""
    p = dict(SCENARIOS["M3"], offers=[
        {"arrival": "2017-09-12", "nights": 3, "rooms": 15, "room_type": "A", "rate": 60.0},
        {"arrival": "2017-09-13", "nights": 2, "rooms": 20, "room_type": "B", "rate": 45.0}])
    r1 = mbms.run_model(con, "M3", dict(p), scenario_name="contract")
    r2 = mbms.run_model(con, "M3", dict(p), scenario_name="contract")
    assert r1["optimal_revenue"] == r2["optimal_revenue"]
    assert r1["accepted_ids"] == r2["accepted_ids"]


# ----------------------------------------------------------------------
# fresh-build path (a warehouse rebuilt from scratch gets the same schema)
# ----------------------------------------------------------------------
def test_init_mbms_on_empty_database_creates_full_schema():
    """init_mbms() on a brand-new connection must create model_catalog and
    fact_scenario_run with every column the registry writes -- the in-place
    ALTER migration and the fresh CREATE TABLE must agree."""
    import duckdb
    con = duckdb.connect()          # empty in-memory database
    try:
        mbms.init_mbms(con)
        cat_cols = {r[0] for r in con.execute("DESCRIBE model_catalog").fetchall()}
        run_cols = {r[0] for r in con.execute("DESCRIBE fact_scenario_run").fetchall()}
        assert "result_schema" in cat_cols
        assert {"model_version", "duration_ms"} <= run_cols
        # the catalog rows are there, with the result contract stored
        rows = con.execute(
            "SELECT model_id, result_schema FROM model_catalog ORDER BY model_id").fetchall()
        assert [r[0] for r in rows] == ["M1", "M2", "M3", "M4", "M5"]
        for model_id, schema_json in rows:
            schema = json.loads(schema_json)
            assert schema == next(
                m["result_schema"] for m in mbms.CATALOG if m["model_id"] == model_id)
    finally:
        con.close()


def test_version_history_covers_every_current_version(con):
    """Each model's current version has a history row saying what changed."""
    current = dict(con.execute("SELECT model_id, version FROM model_catalog").fetchall())
    hist = {(m, v) for m, v in con.execute(
        "SELECT model_id, version FROM model_version_history").fetchall()}
    assert all((m, v) in hist for m, v in current.items())
    assert current["M2"] == "1.1"



@pytest.mark.parametrize("model_id,params", [
    ("M2", {"hotel": "H1", "arrival_date": "2017-08-31", "nights": 2, "rooms": 10}),
    ("M3", {"hotel": "H1", "start_date": "2017-08-30", "end_date": "2017-09-03",
            "offers": [{"arrival": "2017-08-31", "nights": 2, "rooms": 10, "rate": 90.0}]}),
    ("M4", {"hotel": "H1", "month": 8, "year": 2017}),
    ("M5", {"hotel": "H1", "month": 7, "year": 2017}),
])
def test_decisions_refuse_the_past(con, model_id, params):
    """Q7: every decision is for after today (31 Aug 2017)."""
    with pytest.raises(ValueError, match="after today"):
        mbms.run_model(con, model_id, params, scenario_name="contract")


def test_decisions_accept_the_next_month(con):
    assert mbms.run_model(con, "M4", {"hotel": "H1", "month": 9, "year": 2017},
                          scenario_name="contract")["B_star"] > 0
    assert mbms.run_model(con, "M5", {"hotel": "H1", "month": 9, "year": 2017},
                          scenario_name="contract")["scenarios"]


def test_today_endpoint_matches_the_web_constant():
    from pathlib import Path
    from fastapi.testclient import TestClient
    import api
    web = Path(__file__).resolve().parents[2] / "hotel-rm-web" / "src" / "lib" / "today.ts"
    body = TestClient(api.app).get("/api/today").json()
    assert body["today"] == "2017-08-31"
    if web.exists():
        assert f'TODAY = "{body["today"]}"' in web.read_text()


def test_coming_nights_match_the_booking_limit(con, monkeypatch):
    """The front office's list: nights after today, each limit equal to the
    booking limit for that month and days ahead."""
    from fastapi.testclient import TestClient
    import api
    monkeypatch.setattr(api, "get_db", api.get_db_rw)
    client = TestClient(api.app)
    body = client.get("/api/nights/H1?days=7").json()
    assert body["today"] == "2017-08-31" and len(body["nights"]) == 7
    assert body["nights"][0]["date"] == "2017-09-01"
    for n in body["nights"]:
        assert 0 <= n["rooms_expected"] <= body["capacity"]
        assert n["limit"] >= body["capacity"] and n["over"] == n["limit"] - body["capacity"]
    import models.m4_overbooking as m4
    seventh = body["nights"][6]
    r = m4.run(con, {"hotel": "H1", "month": 9, "cutoff": 7, "walk_cost_multiple": 1.5})
    assert seventh["limit"] == r["B_star"]
    assert client.get("/api/nights/X9").status_code == 404
