"""Shared fixtures: the built warehouse + initialised MBMS."""

import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def con(tmp_path_factory):
    """A throwaway copy of the warehouse.

    Model runs are logged to fact_scenario_run, so tests must never write to
    the live file the app reads: the copy keeps the real data and history but
    discards whatever the tests log. The API is pointed at the same copy.
    """
    live = ROOT / "warehouse" / "hotel_rm.duckdb"
    if not live.exists():
        subprocess.run([sys.executable, "etl.py"], cwd=ROOT, check=True)
    db = tmp_path_factory.mktemp("warehouse") / "hotel_rm.duckdb"
    shutil.copy(live, db)
    c = duckdb.connect(str(db))
    sys.path.insert(0, str(ROOT))
    import api
    api.DB_PATH = db
    import mbms
    mbms.init_mbms(c)
    yield c
    c.close()
