"""The 9 OLAP queries demonstrating the warehouse (report Section 4.1).

Each query exercises one classical OLAP operation -- roll-up, drill-down,
slice, dice, drill-across (joining the two fact tables on their conformed
dimensions) -- or one analytical pattern the models depend on (show-up rate,
group share, day-of-week, booking window).  Run:

    python experiments/olap_queries.py [--db warehouse/hotel_rm.duckdb]

The queries read the published star schema and the shared views; they are the
same SQL the Analytics screen executes, kept here as an executable appendix so
the numbers quoted in the report can be reproduced outside the UI.
"""
import argparse
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]

QUERIES = {
    "Q1 ROLL-UP": (
        "Q1 ROLL-UP: realised revenue by hotel -> year -> month (H2 head)",
        """
        SELECT h.HotelCode, d.Year, d.Month, SUM(f.RevenueRealised) AS rev
        FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        GROUP BY GROUPING SETS ((h.HotelCode), (h.HotelCode, d.Year), (h.HotelCode, d.Year, d.Month))
        ORDER BY 1, 2 NULLS LAST, 3 NULLS LAST LIMIT 6"""),
    "Q2 DRILL-DOWN": (
        "Q2 DRILL-DOWN: H2 monthly revenue by market segment (2017-08)",
        """
        SELECT s.MarketSegment, SUM(f.RevenueRealised) AS rev
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = 'H2' AND d.Year = 2017 AND d.Month = 8
        GROUP BY 1 ORDER BY 2 DESC LIMIT 4"""),
    "Q3 SLICE": (
        "Q3 SLICE: the Groups segment, both hotels, whole window",
        """
        SELECT h.HotelCode, COUNT(*) AS group_bookings,
               SUM(b.RevenueRealised) AS rev,
               SUM(b.RevenueRealised) / NULLIF(SUM(CASE WHEN b.IsCanceled = 0 THEN b.Nights ELSE 0 END), 0) AS adr
        FROM v_booking b JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE s.MarketSegment = 'Groups'
        GROUP BY 1"""),
    "Q4 DICE": (
        "Q4 DICE: H2 x High season x 2017",
        """
        SELECT COUNT(DISTINCT f.BookingId) AS bookings, SUM(f.RevenueRealised) AS rev
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = 'H2' AND d.Season = 'High' AND d.Year = 2017"""),
    "Q5 SHOW-UP RATE": (
        "Q5 SHOW-UP RATE: by hotel and season at cut-off h=7 (M4's basis)",
        """
        SELECT h.HotelCode, ad.Season,
               SUM(CASE WHEN b.IsCanceled = 0 THEN 1 ELSE 0 END)::DOUBLE / COUNT(*) AS showup_rate,
               COUNT(*) AS on_books
        FROM v_booking b
        JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date ad ON ad.DateKey = b.ArrivalDateKey
        WHERE b.LeadTime >= 7
          AND (b.IsCanceled = 0 OR date_diff('day', b.CancelDate, ad.Date) < 7)
        GROUP BY 1, 2 ORDER BY 1, 2"""),
    "Q6 GROUP SHARE": (
        "Q6 GROUP SHARE: group vs transient revenue by hotel and season",
        """
        SELECT h.HotelCode, d.Season,
               SUM(CASE WHEN s.IsGroup = 1 THEN f.RevenueRealised ELSE 0 END)
                 / SUM(f.RevenueRealised) AS group_share
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date d USING (DateKey) JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE f.IsCanceled = 0
        GROUP BY 1, 2 ORDER BY 1, 2"""),
    "Q7 DAY-OF-WEEK": (
        "Q7 DAY-OF-WEEK: average rooms sold (H1)",
        """
        SELECT d.DayName, AVG(v.RoomsSold) AS avg_rooms
        FROM v_daily_hotel v
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        WHERE h.HotelCode = 'H1' AND v.DateKey <= 20170831
        GROUP BY 1, d.DayOfWeek ORDER BY d.DayOfWeek"""),
    "Q8 LEAD TIME": (
        "Q8 LEAD TIME: median by market segment (H1)",
        """
        SELECT s.MarketSegment, median(b.LeadTime) AS med_lead
        FROM v_booking b
        JOIN dim_hotel h USING (HotelKey) JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = 'H1'
        GROUP BY 1 ORDER BY 2 DESC LIMIT 5"""),
    "Q9 DRILL-ACROSS": (
        "Q9 DRILL-ACROSS: revenue (fact_room_night) vs rooms sold (fact_daily_occupancy),"
        " aggregated to the shared hotel-and-date grain",
        """
        WITH rev AS (
            SELECT HotelKey, DateKey, SUM(RevenueRealised) AS revenue
            FROM fact_room_night WHERE IsCanceled = 0 GROUP BY 1, 2
        ),
        occ AS (
            SELECT HotelKey, DateKey, SUM(RoomsSold) AS rooms_sold
            FROM fact_daily_occupancy GROUP BY 1, 2
        )
        SELECT h.HotelCode, d.Season,
               ROUND(SUM(r.revenue), 0) AS revenue,
               SUM(o.rooms_sold) AS rooms_sold,
               ROUND(SUM(r.revenue) / NULLIF(SUM(o.rooms_sold), 0), 2) AS adr
        FROM rev r JOIN occ o USING (HotelKey, DateKey)
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d USING (DateKey)
        GROUP BY 1, 2 ORDER BY 1, 2"""),
}


def run(con) -> dict:
    out = {}
    for key, (title, sql) in QUERIES.items():
        df = con.execute(sql).fetch_df()
        out[key] = df
        print(f"\n{title}")
        print(df.to_string(index=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "warehouse" / "hotel_rm.duckdb"))
    args = ap.parse_args()
    con = duckdb.connect(args.db, read_only=True)
    run(con)
    con.close()
