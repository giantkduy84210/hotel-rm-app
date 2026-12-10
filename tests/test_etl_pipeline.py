"""
End-to-end tests of the ETL order: source checks -> staging -> gates -> load.

Each test runs the real pipeline on the real raw files into a throwaway
folder, after breaking exactly one thing on purpose:
  * one of the three source checks (P1 columns, P2 row count, P3 values), by
    editing a copy of the raw files;
  * one of the six quality gates, by editing the in-memory staging tables
    through run(tamper=...).
In every case the pipeline must stop, write NO warehouse file, leave an
already-published warehouse untouched, and log which check failed.
A clean run must publish, keep the rejected rows with their rule, and log PASS.
"""

import json
import shutil
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import etl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

pytestmark = pytest.mark.skipif(not (RAW / "H1.csv").exists(),
                                reason="raw data not downloaded")


def _raw_copy(tmp: Path, edit=None) -> Path:
    d = tmp / "raw"
    d.mkdir()
    for f in ("H1.csv", "H2.csv"):
        shutil.copy(RAW / f, d / f)
    if edit is not None:
        df = pd.read_csv(d / "H1.csv", dtype=str, keep_default_na=False)
        edit(df).to_csv(d / "H1.csv", index=False)
    return d


def _assert_stopped(tmp: Path, db: Path, failed_name: str):
    assert not db.exists(), "a warehouse file was written although a check failed"
    assert not db.with_name(db.stem + ".building.duckdb").exists()
    report = json.loads((db.parent / "etl_failure.json").read_text())
    assert report["status"] == "FAIL"
    names = [c.get("check") or c.get("gate_name") for c in report["failed"]]
    assert failed_name in names, names
    # the failed check carries what was observed and what was expected
    hit = next(c for c in report["failed"] if (c.get("check") or c.get("gate_name")) == failed_name)
    assert hit["observed"] and hit["expected"]
    last = json.loads((db.parent / "etl_runs.jsonl").read_text().splitlines()[-1])
    assert last["status"] == "FAIL" and failed_name in last["failed"]


# ---------------------------------------------------------------- source checks
@pytest.mark.parametrize("name, edit", [
    ("P1 files, columns and types", lambda df: df.drop(columns=["ADR"])),
    ("P2 row counts", lambda df: df.iloc[:-1]),
    ("P3 value domains", lambda df: df.assign(
        ArrivalDateMonth=["Smarch"] + df["ArrivalDateMonth"].tolist()[1:])),
])
def test_source_check_failure_stops_before_staging(tmp_path, name, edit):
    data = _raw_copy(tmp_path, edit)
    db = tmp_path / "wh" / "hotel_rm.duckdb"
    assert etl.run(data, db) is False
    _assert_stopped(tmp_path, db, name)


# ---------------------------------------------------------------- quality gates
ONE = "(SELECT MIN(BookingId) FROM fact_room_night)"
GATE_TAMPER = {
    "referential integrity":
        f"UPDATE fact_room_night SET HotelKey = 99 WHERE BookingId = {ONE}",
    "row-count & grain reconciliation":
        f"DELETE FROM fact_room_night WHERE BookingId = {ONE}",
    "cancellation consistency":
        f"UPDATE fact_room_night SET IsCanceled = 1 - IsCanceled WHERE BookingId = {ONE}",
    "revenue reconciliation":
        f"UPDATE fact_room_night SET RevenueRealised = RevenueRealised + 1 "
        f"WHERE BookingId = {ONE} AND StayNight = 1",
    "capacity assertion":
        "UPDATE fact_daily_occupancy SET RoomsSold = RoomsSold + 500 "
        "WHERE DateKey = 20160815 AND HotelKey = 1 AND RoomTypeKey = 1",
    "density check":
        "DELETE FROM fact_daily_occupancy WHERE DateKey = 20160101 AND HotelKey = 2",
}


@pytest.mark.parametrize("gate", list(GATE_TAMPER))
def test_gate_failure_writes_no_warehouse(tmp_path, gate):
    db = tmp_path / "wh" / "hotel_rm.duckdb"
    assert etl.run(RAW, db, tamper=lambda con: con.execute(GATE_TAMPER[gate])) is False
    _assert_stopped(tmp_path, db, gate)


def test_gate_failure_leaves_published_warehouse_untouched(tmp_path):
    db = tmp_path / "wh" / "hotel_rm.duckdb"
    assert etl.run(RAW, db) is True
    before = db.read_bytes()
    assert etl.run(RAW, db, tamper=lambda con: con.execute(
        GATE_TAMPER["revenue reconciliation"])) is False
    assert db.read_bytes() == before


# ---------------------------------------------------------------- clean run
def test_clean_run_publishes_and_keeps_rejected_rows(tmp_path):
    db = tmp_path / "wh" / "hotel_rm.duckdb"
    assert etl.run(RAW, db) is True
    assert not (db.parent / "etl_failure.json").exists()
    con = duckdb.connect(str(db), read_only=True)
    rules = dict(con.execute(
        f"SELECT Rule, COUNT(*) FROM {etl.REJECT_TABLE} GROUP BY 1").fetchall())
    # the rejected rows themselves match the counts in the cleaning log
    assert rules == dict(con.execute(
        "SELECT rule, rows_removed FROM cleaning_rule").fetchall())
    assert sum(rules.values()) == 837
    # a rejected row is never also in the facts
    assert con.execute(f"""
        SELECT COUNT(*) FROM {etl.REJECT_TABLE} r
        JOIN fact_room_night f ON f.BookingId = r.SourceRowId""").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM fact_room_night").fetchone()[0] == 408_381
    con.close()
    last = json.loads((db.parent / "etl_runs.jsonl").read_text().splitlines()[-1])
    assert last["status"] == "PASS" and last["gates_passed"] == 6 \
        and last["source_checks_passed"] == 3 and last["rows_rejected"] == 837


def test_refresh_keeps_run_version_and_duration(tmp_path):
    """A warehouse refresh copies the whole run log, including the model
    version and duration of every run (they were once dropped)."""
    import duckdb
    import mbms
    prev = tmp_path / "prev.duckdb"
    p = duckdb.connect(str(prev))
    mbms.init_mbms(p)
    p.execute("""INSERT INTO fact_scenario_run (run_id, model_id, scenario_name, params,
                 result, headline_kpi, run_at, model_version, duration_ms)
                 VALUES (7, 'M2', 's', '{}', '{}', 1.0, now(), '1.0', 12.5)""")
    p.close()
    new = duckdb.connect(str(tmp_path / "new.duckdb"))
    etl._restore_mbms(new, prev)
    assert new.execute("""SELECT run_id, model_version, duration_ms
                          FROM fact_scenario_run""").fetchall() == [(7, "1.0", 12.5)]
