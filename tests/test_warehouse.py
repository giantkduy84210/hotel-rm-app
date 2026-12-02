"""
Warehouse contract tests.

These run against the published DuckDB file (the `con` fixture builds it with
etl.py if it is missing) and pin the invariants the report and the models rely
on: the grain, the six quality gates, the KPI identities, the dimension flags
and the shared views.  A schema or ETL change that breaks a number in the report
fails here first.
"""

import pytest

import etl

pytestmark = pytest.mark.usefixtures("con")


def one(con, sql, params=None):
    row = con.execute(sql, params or []).fetchone()
    return row[0] if row else None


# ----------------------------------------------------------------------
# structure
# ----------------------------------------------------------------------
def test_star_schema_and_views_exist(con):
    tables = {r[0] for r in con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE database_name = current_database()"
    ).fetchall()}
    views = {r[0] for r in con.execute(
        "SELECT view_name FROM duckdb_views() WHERE database_name = current_database()"
    ).fetchall()}
    assert set(etl.TABLES) <= tables
    assert set(etl.VIEWS) <= views
    # the MBMS lives in the same warehouse
    assert {"model_catalog", "fact_scenario_run"} <= tables
    # the audit layer
    assert {"etl_run", "dq_gate_result", "cleaning_rule"} <= tables


def test_row_counts(con):
    assert one(con, "SELECT COUNT(DISTINCT BookingId) FROM fact_room_night") == 118_553
    assert one(con, "SELECT COUNT(*) FROM fact_room_night") == 408_381
    assert one(con, "SELECT COUNT(*) FROM fact_daily_occupancy") == 12_896
    assert one(con, "SELECT COUNT(*) FROM v_booking") == 118_553
    # the analytical view is the CANONICAL analysis window (InModelWindow):
    # 793 nights per hotel (Jul 2015 - Aug 2017), not the full 806-night
    # stay span -- the same window every report KPI is computed on
    assert one(con, "SELECT COUNT(*) FROM v_daily_hotel") == 1_586
    # 12 month-of-year rows per hotel, pooled over the window's years
    assert one(con, "SELECT COUNT(*) FROM v_kpi_month_of_year") == 24


def test_fact_grain_is_unique_and_keys_are_present(con):
    dup = one(con, """
        SELECT COUNT(*) FROM (
          SELECT BookingId, StayNight FROM fact_room_night
          GROUP BY 1, 2 HAVING COUNT(*) > 1)""")
    assert dup == 0
    nulls = one(con, """
        SELECT COUNT(*) FROM fact_room_night
        WHERE HotelKey IS NULL OR DateKey IS NULL OR ReservedRoomTypeKey IS NULL
           OR MarketSegmentKey IS NULL OR CustomerTypeKey IS NULL
           OR DepositTypeKey IS NULL OR DistributionChannelKey IS NULL
           OR BookingId IS NULL OR BookingStatus IS NULL""")
    assert nulls == 0


def test_no_orphan_foreign_keys(con):
    orphan = one(con, """
        SELECT
          (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_date d ON f.DateKey = d.DateKey
             WHERE d.DateKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_hotel h ON f.HotelKey = h.HotelKey
             WHERE h.HotelKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_room_type r
             ON f.ReservedRoomTypeKey = r.RoomTypeKey WHERE r.RoomTypeKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_market_segment s
             ON f.MarketSegmentKey = s.MarketSegmentKey WHERE s.MarketSegmentKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_customer_type c
             ON f.CustomerTypeKey = c.CustomerTypeKey WHERE c.CustomerTypeKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_deposit_type p
             ON f.DepositTypeKey = p.DepositTypeKey WHERE p.DepositTypeKey IS NULL)
        + (SELECT COUNT(*) FROM fact_room_night f LEFT JOIN dim_channel ch
             ON f.DistributionChannelKey = ch.DistributionChannelKey
             WHERE ch.DistributionChannelKey IS NULL)""")
    assert orphan == 0


# ----------------------------------------------------------------------
# numbers the report quotes
# ----------------------------------------------------------------------
def test_revenue_reconciliation_by_hotel(con):
    rows = con.execute("""
        SELECT h.HotelCode,
               SUM(f.RevenueBooked) - SUM(CASE WHEN f.IsCanceled = 1 THEN f.RevenueBooked ELSE 0 END)
                 - SUM(f.RevenueRealised) AS residual,
               SUM(f.RevenueRealised) AS realised
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        GROUP BY 1 ORDER BY 1""").fetchall()
    assert max(abs(r[1]) for r in rows) < 0.01
    realised = {r[0]: r[2] for r in rows}
    assert realised["H1"] == pytest.approx(11_601_634.03, abs=0.05)
    assert realised["H2"] == pytest.approx(14_385_342.00, abs=0.05)


def test_capacity_and_dense_snapshot(con):
    cap = dict(con.execute(
        "SELECT HotelCode, CapacityEstimate FROM dim_hotel").fetchall())
    assert cap == {"H1": 187, "H2": 226}
    over = one(con, """
        SELECT COUNT(*) FROM (
          SELECT HotelKey, DateKey, SUM(RoomsSold) AS s, ANY_VALUE(Capacity) AS c
          FROM fact_daily_occupancy GROUP BY 1, 2 HAVING s > c)""")
    assert over == 0
    zero_rows = one(con, "SELECT COUNT(*) FROM fact_daily_occupancy WHERE RoomsSold = 0")
    assert zero_rows > 0
    # the grid is complete: days x room-type/hotel combinations
    days = one(con, "SELECT COUNT(DISTINCT DateKey) FROM fact_daily_occupancy")
    combos = one(con, "SELECT SUM(n) FROM (SELECT COUNT(DISTINCT RoomTypeKey) AS n "
                      "FROM fact_daily_occupancy GROUP BY HotelKey)")
    assert days * combos == 12_896


def test_kpi_identities(con):
    # RevPAR = ADR x Occupancy, to floating precision, on every hotel-night
    resid = one(con, "SELECT MAX(ABS(ADR * Occupancy - RevPAR)) FROM v_daily_hotel")
    assert resid < 1e-9
    # the monthly view aggregates the daily view exactly
    daily = one(con, "SELECT SUM(Revenue) FROM v_daily_hotel")
    monthly = one(con, "SELECT SUM(Revenue) FROM v_kpi_monthly")
    assert monthly == pytest.approx(daily, rel=1e-9)
    # and the month-of-year view (12 rows per hotel, pooled over years) too
    moy = one(con, "SELECT SUM(Revenue) FROM v_kpi_month_of_year")
    assert moy == pytest.approx(daily, rel=1e-9)
    assert one(con, "SELECT COUNT(*) FROM v_kpi_month_of_year") == 24
    assert one(con, """
        SELECT COUNT(*) FROM (
          SELECT HotelCode, COUNT(*) AS n FROM v_kpi_month_of_year
          GROUP BY 1 HAVING n <> 12)""") == 0
    assert one(con, """
        SELECT COUNT(*) FROM v_kpi_month_of_year
        WHERE MonthNo < 1 OR MonthNo > 12""") == 0


def test_booking_view_matches_facts(con):
    assert one(con, "SELECT SUM(Nights) FROM v_booking") == 408_381
    resid = one(con, """
        SELECT SUM(RevenueBooked) - SUM(CASE WHEN IsCanceled = 1 THEN RevenueBooked ELSE 0 END)
               - SUM(RevenueRealised) FROM v_booking""")
    assert abs(resid) < 0.01
    assert one(con, "SELECT COUNT(*) FROM v_booking WHERE Nights < 1") == 0


# ----------------------------------------------------------------------
# dimension flags added to match the report's claims
# ----------------------------------------------------------------------
def test_market_segment_group_flag(con):
    flags = dict(con.execute(
        "SELECT MarketSegment, IsGroup FROM dim_market_segment").fetchall())
    assert flags["Groups"] == 1
    assert all(v == 0 for k, v in flags.items() if k != "Groups")
    groups = dict(con.execute(
        "SELECT SegmentGroup, COUNT(*) FROM dim_market_segment GROUP BY 1").fetchall())
    assert groups["Group"] == 1 and groups["Other"] == 3


def test_date_dimension_is_dense_and_flagged(con):
    assert one(con, "SELECT COUNT(*) FROM dim_date") == 806
    # the model window ends on the last arrival date
    assert one(con, "SELECT InModelWindow FROM dim_date WHERE DateKey = 20170831") == 1
    assert one(con, "SELECT InModelWindow FROM dim_date WHERE DateKey = 20170901") == 0
    # Portugal national holidays, including the 2013-2015 suspension
    assert one(con, "SELECT IsHoliday FROM dim_date WHERE DateKey = 20151225") == 1
    assert one(con, "SELECT IsHoliday FROM dim_date WHERE DateKey = 20151005") == 0
    assert one(con, "SELECT IsHoliday FROM dim_date WHERE DateKey = 20161005") == 1
    assert one(con, "SELECT HolidayName FROM dim_date WHERE DateKey = 20160815") == "Assumption Day"
    # quarter and month-of-year are derived consistently; the Season column
    # is gone from the schema (the demand period is Month 1-12)
    cols = {r[0] for r in con.execute("DESCRIBE dim_date").fetchall()}
    assert "Season" not in cols
    assert one(con, "SELECT Quarter FROM dim_date WHERE DateKey = 20160815") == 3
    assert one(con, "SELECT Month FROM dim_date WHERE DateKey = 20160815") == 8
    assert one(con, "SELECT Month FROM dim_date WHERE DateKey = 20160115") == 1
    assert one(con, "SELECT MonthName FROM dim_date WHERE DateKey = 20160815") == "August"


# ----------------------------------------------------------------------
# audit layer
# ----------------------------------------------------------------------
def test_six_gates_passed_and_recorded(con):
    n, passed = con.execute(
        "SELECT COUNT(*), SUM(passed) FROM dq_gate_result").fetchone()
    assert n == 6 and passed == 6
    run = con.execute(
        "SELECT gates_passed, gates_total, status FROM etl_run").fetchone()
    assert run == (6, 6, "PASS")
    assert one(con, "SELECT COUNT(*) FROM cleaning_rule") == 4
    rules = dict(con.execute(
        "SELECT rule, rows_removed FROM cleaning_rule").fetchall())
    assert rules == {"negative_adr": 1, "extreme_adr": 1,
                     "impossible_party": 190, "zero_nights": 645}


def test_cleaning_log_matches_table(con):
    import json
    from pathlib import Path
    log = json.loads((Path(__file__).resolve().parents[1] / "warehouse"
                      / "cleaning_log.json").read_text())
    assert log == {"negative_adr": 1, "extreme_adr": 1, "impossible_party": 190,
                   "zero_nights": 645, "rows_in": 119_390, "rows_out": 118_553}
