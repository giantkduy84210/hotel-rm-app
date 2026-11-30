"""
Unit tests for the ETL rules on a small hand-built frame.

These do not need the warehouse or the raw data: they pin the behaviour of the
cleaning rules, the date assembly, the stay explosion and the capacity rule, so
a change in pandas or in the rules is caught before the full pipeline runs.
"""

import numpy as np
import pandas as pd
import pytest

import etl


def source_frame() -> pd.DataFrame:
    """Nine bookings covering every cleaning rule and a month-boundary stay."""
    rows = [
        # a normal 3-night stay across a month boundary, with a string field
        # that carries the source's trailing spaces
        dict(IsCanceled=0, LeadTime=10, ArrivalDateYear=2017, ArrivalDateMonth="July",
             ArrivalDateDayOfMonth=30, StaysInWeekendNights=1, StaysInWeekNights=3,
             Adults=2, Children=0, Babies=0, ADR=100.0, ReservationStatus="Check-Out",
             ReservationStatusDate="2017-08-02", HotelCode="H1",
             MarketSegment="  Direct  ", ReservedRoomType="A"),
        # negative ADR
        dict(IsCanceled=0, LeadTime=1, ArrivalDateYear=2017, ArrivalDateMonth="August",
             ArrivalDateDayOfMonth=1, StaysInWeekendNights=0, StaysInWeekNights=2,
             Adults=2, Children=0, Babies=0, ADR=-5.0, ReservationStatus="Check-Out",
             ReservationStatusDate="2017-08-03", HotelCode="H1",
             MarketSegment="Direct", ReservedRoomType="A"),
        # extreme ADR
        dict(IsCanceled=0, LeadTime=1, ArrivalDateYear=2017, ArrivalDateMonth="August",
             ArrivalDateDayOfMonth=1, StaysInWeekendNights=0, StaysInWeekNights=2,
             Adults=2, Children=0, Babies=0, ADR=1500.0, ReservationStatus="Check-Out",
             ReservationStatusDate="2017-08-03", HotelCode="H2",
             MarketSegment="Direct", ReservedRoomType="A"),
        # impossible party: too many adults
        dict(IsCanceled=0, LeadTime=1, ArrivalDateYear=2017, ArrivalDateMonth="August",
             ArrivalDateDayOfMonth=1, StaysInWeekendNights=0, StaysInWeekNights=2,
             Adults=25, Children=0, Babies=0, ADR=100.0, ReservationStatus="Check-Out",
             ReservationStatusDate="2017-08-03", HotelCode="H1",
             MarketSegment="Direct", ReservedRoomType="A"),
        # impossible party: zero guests
        dict(IsCanceled=0, LeadTime=1, ArrivalDateYear=2017, ArrivalDateMonth="August",
             ArrivalDateDayOfMonth=1, StaysInWeekendNights=0, StaysInWeekNights=2,
             Adults=0, Children=0, Babies=0, ADR=100.0, ReservationStatus="Check-Out",
             ReservationStatusDate="2017-08-03", HotelCode="H1",
             MarketSegment="Direct", ReservedRoomType="A"),
        # zero-night stay
        dict(IsCanceled=0, LeadTime=1, ArrivalDateYear=2017, ArrivalDateMonth="August",
             ArrivalDateDayOfMonth=1, StaysInWeekendNights=0, StaysInWeekNights=0,
             Adults=2, Children=0, Babies=0, ADR=100.0, ReservationStatus="Check-Out",
             ReservationStatusDate="2017-08-03", HotelCode="H1",
             MarketSegment="Direct", ReservedRoomType="A"),
        # missing Children -> filled with zero; kept
        dict(IsCanceled=1, LeadTime=5, ArrivalDateYear=2017, ArrivalDateMonth="August",
             ArrivalDateDayOfMonth=2, StaysInWeekendNights=0, StaysInWeekNights=2,
             Adults=2, Children=np.nan, Babies=0, ADR=90.0, ReservationStatus="Canceled",
             ReservationStatusDate="2017-07-30", HotelCode="H2",
             MarketSegment="Online TA", ReservedRoomType="B"),
        # a normal one-night stay, with a group segment
        dict(IsCanceled=0, LeadTime=20, ArrivalDateYear=2017, ArrivalDateMonth="August",
             ArrivalDateDayOfMonth=3, StaysInWeekendNights=1, StaysInWeekNights=0,
             Adults=1, Children=2, Babies=0, ADR=80.0, ReservationStatus="Check-Out",
             ReservationStatusDate="2017-08-04", HotelCode="H1",
             MarketSegment="Groups", ReservedRoomType="C"),
    ]
    return pd.DataFrame(rows)


def test_cleaning_rules_count_and_remove():
    log: dict = {}
    out = etl.clean(source_frame(), log)
    assert log == {"negative_adr": 1, "extreme_adr": 1, "impossible_party": 2,
                   "zero_nights": 1, "rows_in": 8, "rows_out": 3}
    # the month-boundary booking, the cancelled one with missing Children, and
    # the one-night group stay survive
    assert len(out) == 3
    assert out["Children"].tolist() == [0, 0, 2]
    # fixed-width strings are stripped
    assert "Direct" in out["MarketSegment"].tolist()
    assert not out["MarketSegment"].str.contains("  ").any()


def test_date_assembly_and_booking_identity():
    out = etl.transform_dates(etl.clean(source_frame(), {}))
    first = out.iloc[0]
    assert first["ArrivalDate"] == pd.Timestamp("2017-07-30")
    assert first["BookingDate"] == pd.Timestamp("2017-07-20")     # arrival - 10 days
    assert first["DepartureDate"] == pd.Timestamp("2017-08-03")   # 4 nights
    assert out["BookingId"].is_unique
    assert out["BookingId"].str.startswith(("H1_", "H2_")).all()


def test_stay_explosion_crosses_the_month_boundary():
    clean = etl.transform_dates(etl.clean(source_frame(), {}))
    fn = etl.explode_stays(clean)
    assert len(fn) == int(clean["StaysInWeekendNights"].sum()
                          + clean["StaysInWeekNights"].sum())
    # the first booking arrives 2017-07-30 with 4 nights: Jul 30, 31, Aug 1, 2
    b0 = fn[fn["BookingId"] == clean.iloc[0]["BookingId"]].sort_values("StayNight")
    assert [d.strftime("%Y-%m-%d") for d in b0["StayDate"]] == [
        "2017-07-30", "2017-07-31", "2017-08-01", "2017-08-02"]
    assert b0["StayNight"].tolist() == [1, 2, 3, 4]
    # (BookingId, StayNight) is the grain
    assert not fn.duplicated(["BookingId", "StayNight"]).any()


def test_capacity_is_max_rooms_sold_after_warmup():
    fn = pd.DataFrame({
        "HotelCode": ["H1"] * 5 + ["H2"] * 3,
        "StayDate": pd.to_datetime(["2016-01-01", "2016-01-01", "2016-01-01",
                                    "2016-01-02", "2016-01-02",
                                    "2016-01-01", "2016-01-01", "2016-01-02"]),
        "IsCanceled": [0, 0, 1, 0, 0, 0, 0, 0],   # the cancelled row does not count
    })
    hotels = etl.estimate_capacity(fn)
    cap = dict(zip(hotels["HotelCode"], hotels["CapacityEstimate"]))
    assert cap == {"H1": 2, "H2": 2}
    # a pre-warm-up night is ignored even if it is busier
    early = pd.DataFrame({
        "HotelCode": ["H1"] * 3 + ["H1"] * 2,
        "StayDate": pd.to_datetime(["2015-08-01"] * 3 + ["2016-01-01"] * 2),
        "IsCanceled": [0, 0, 0, 0, 0]})
    assert dict(zip(etl.estimate_capacity(early)["HotelCode"],
                    etl.estimate_capacity(early)["CapacityEstimate"]))["H1"] == 2


def test_refuses_unparseable_dates():
    df = etl.clean(source_frame(), {})
    df.loc[df.index[0], "ArrivalDateMonth"] = "NotAMonth"
    with pytest.raises(ValueError, match="unparseable arrival date"):
        etl.transform_dates(df)
