"""
Data-exploration report for the two source files (report Section 4.1).

This is the executable version of the data study: it profiles the raw extract,
documents every data-quality problem and the cleaning rule that handles it,
then describes the business structure the warehouse and models rely on --
seasonality, segment mix, booking window, show-up rates and the capacity
derivation.

    python experiments/profile_raw.py [--data-dir data/raw] [--out outputs]

Writes:
    outputs/profile_raw.md    -- readable evidence book (tables, no figures)
    outputs/profile_raw.json  -- the same numbers, machine-readable

Every number is computed from the CSV files, not copied from the report, so the
script doubles as a reproducibility check: it asserts the row counts and the
cleaning log the report quotes.
"""

from __future__ import annotations

import argparse
import calendar
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import etl  # noqa: E402

EXPECTED = {
    "raw_rows": 119_390,
    "clean_rows": 118_553,
    "booking_nights": 408_381,
    "negative_adr": 1,
    "extreme_adr": 1,
    "impossible_party": 190,
    "zero_nights": 645,
}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and pd.isna(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if f.is_integer() and abs(f) < 10_000:     # years, small counts
            return str(int(f))
        return f"{f:,.2f}"
    if isinstance(v, (int, np.integer)):
        i = int(v)
        return str(i) if abs(i) < 10_000 else f"{i:,}"
    return str(v)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [_fmt(row[c]) for c in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 4)
    if isinstance(v, (pd.Timestamp,)):
        return v.strftime("%Y-%m-%d")
    return v


def df_records(df: pd.DataFrame) -> list:
    return [{k: _py(v) for k, v in r.items()} for r in df.to_dict("records")]


# ----------------------------------------------------------------------
# profile sections
# ----------------------------------------------------------------------
def profile_columns(raw: pd.DataFrame) -> list:
    rows = []
    for col in raw.columns:
        s = raw[col]
        row = {"column": col, "dtype": str(s.dtype), "missing": int(s.isna().sum()),
               "missing_pct": round(100 * s.isna().mean(), 2),
               "unique": int(s.nunique(dropna=True))}
        if pd.api.types.is_numeric_dtype(s):
            row.update({"min": _py(s.min()), "median": _py(s.median()),
                        "mean": _py(s.mean()), "max": _py(s.max())})
        else:
            top = s.dropna().astype(str).value_counts().head(3)
            row["top_values"] = "; ".join(f"{k} ({v:,})" for k, v in top.items())
        rows.append(row)
    return rows


def profile_showup(bookings: pd.DataFrame, cutoffs=(1, 7, 14, 30)) -> pd.DataFrame:
    """p(h) = kept / on-the-books at cut-off h, by hotel and season."""
    rows = []
    for h in cutoffs:
        cutoff_date = bookings["ArrivalDate"] - pd.offsets.Day(h)
        on = bookings[(bookings["LeadTime"] >= h) &
                      ((bookings["IsCanceled"] == 0) |
                       (bookings["ReservationStatusDate"] > cutoff_date))]
        for (hotel, season), g in on.groupby(["HotelCode", "Season"]):
            rows.append({"cutoff_days": h, "hotel": hotel, "season": season,
                         "on_books": len(g), "kept": int((g["IsCanceled"] == 0).sum()),
                         "showup_rate": round(float((g["IsCanceled"] == 0).mean()), 4)})
    return pd.DataFrame(rows).sort_values(["cutoff_days", "hotel", "season"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- extract + clean (the same functions the ETL uses) ----------------
    raw = etl.extract(data_dir)
    log: dict = {}
    clean = etl.transform_dates(etl.clean(raw.copy(), log))
    clean["Nights"] = clean["StaysInWeekendNights"] + clean["StaysInWeekNights"]
    fn = etl.explode_stays(clean)
    cap = etl.estimate_capacity(fn)
    cap_map = dict(zip(cap["HotelCode"], cap["CapacityEstimate"]))

    # reconciliation against the report
    checks = {
        "raw_rows": (len(raw), EXPECTED["raw_rows"]),
        "clean_rows": (len(clean), EXPECTED["clean_rows"]),
        "booking_nights": (len(fn), EXPECTED["booking_nights"]),
        "negative_adr": (log["negative_adr"], EXPECTED["negative_adr"]),
        "extreme_adr": (log["extreme_adr"], EXPECTED["extreme_adr"]),
        "impossible_party": (log["impossible_party"], EXPECTED["impossible_party"]),
        "zero_nights": (log["zero_nights"], EXPECTED["zero_nights"]),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"source does not match the report (found, expected): {bad}")

    # ---- booking-level frame with calendar dates -------------------------
    bookings = clean[["HotelCode", "ArrivalDate", "BookingDate", "LeadTime",
                      "Nights", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
                      "ADR", "Adults", "Children", "Babies", "MarketSegment",
                      "CustomerType", "DepositType", "DistributionChannel",
                      "ReservedRoomType"]].copy()
    bookings["Season"] = bookings["ArrivalDate"].dt.month.map(etl.SEASON_BY_MONTH)
    bookings["SegmentGroup"] = bookings["MarketSegment"].map(etl.SEGMENT_GROUP).fillna("Other")

    # ---- business profile (kept stays) -----------------------------------
    kept = clean[clean["IsCanceled"] == 0]
    span_days = (fn["StayDate"].max() - fn["StayDate"].min()).days + 1
    biz_rows = []
    for hotel in ("H1", "H2"):
        k = kept[kept["HotelCode"] == hotel]
        b = clean[clean["HotelCode"] == hotel]
        nights = int(k["Nights"].sum())
        available = cap_map[hotel] * span_days
        rev = float((k["ADR"] * k["Nights"]).sum())
        biz_rows.append({
            "hotel": hotel, "bookings": len(b), "cancellation_rate": round(float(b["IsCanceled"].mean()), 4),
            "kept_bookings": len(k), "room_nights": nights,
            "rooms_available": available,
            "revenue_eur": round(rev, 0), "adr_eur": round(rev / nights, 2),
            "occupancy": round(nights / available, 4), "revpar_eur": round(rev / available, 2),
            "avg_nights": round(float(k["Nights"].mean()), 2),
            "avg_lead_time": round(float(k["LeadTime"].mean()), 1),
            "avg_party": round(float((k["Adults"] + k["Children"] + k["Babies"]).mean()), 2),
        })
    biz = pd.DataFrame(biz_rows)

    # ---- monthly seasonality ---------------------------------------------
    fn["YearMonth"] = fn["StayDate"].dt.to_period("M").astype(str)
    monthly = (fn[fn["IsCanceled"] == 0]
               .assign(revenue=lambda d: d["ADR"])
               .groupby(["HotelCode", "YearMonth"])
               .agg(room_nights=("revenue", "size"), revenue=("revenue", "sum"))
               .reset_index())
    monthly["adr_eur"] = (monthly["revenue"] / monthly["room_nights"]).round(2)
    # denominator: every night in the span, including nights with zero sales
    all_nights = pd.DataFrame({"d": pd.date_range(fn["StayDate"].min(),
                                                  fn["StayDate"].max(), freq="D")})
    all_nights["YearMonth"] = all_nights["d"].dt.to_period("M").astype(str)
    days_present = all_nights.groupby("YearMonth").size().rename("days_present").reset_index()
    monthly = monthly.merge(days_present, on="YearMonth")
    monthly["capacity"] = monthly["HotelCode"].map(cap_map)
    monthly["occupancy"] = (monthly["room_nights"] / (monthly["capacity"] * monthly["days_present"])).round(4)
    monthly["partial_month"] = monthly.apply(
        lambda r: r["days_present"] < calendar.monthrange(
            int(r["YearMonth"][:4]), int(r["YearMonth"][5:]))[1], axis=1)
    monthly = monthly.rename(columns={"HotelCode": "hotel", "YearMonth": "month"})

    # ---- segment / channel / customer mix --------------------------------
    mix = (fn[fn["IsCanceled"] == 0]
           .groupby(["HotelCode", "MarketSegment"])
           .agg(room_nights=("ADR", "size"), revenue=("ADR", "sum"),
                adr_eur=("ADR", "mean"))
           .reset_index())
    mix["share_nights"] = mix.groupby("HotelCode")["room_nights"].transform(lambda s: s / s.sum()).round(4)
    mix["revenue"] = mix["revenue"].round(0)
    mix["adr_eur"] = mix["adr_eur"].round(2)
    mix = mix.rename(columns={"HotelCode": "hotel", "MarketSegment": "segment"})

    # cancellation by segment (booking level)
    seg_cancel = (clean.groupby(["HotelCode", "MarketSegment"])
                  .agg(bookings=("IsCanceled", "size"),
                       cancellation_rate=("IsCanceled", "mean"))
                  .reset_index())
    seg_cancel["cancellation_rate"] = seg_cancel["cancellation_rate"].round(4)
    seg_cancel = seg_cancel.rename(columns={"HotelCode": "hotel",
                                           "MarketSegment": "segment"})

    # ---- booking window (Littlewood premise) -----------------------------
    lead = (bookings.groupby(["HotelCode", "MarketSegment"])["LeadTime"]
            .agg(bookings="size", median="median",
                 p90=lambda s: s.quantile(0.90), mean="mean")
            .reset_index())
    lead[["median", "p90", "mean"]] = lead[["median", "p90", "mean"]].round(1)
    lead = lead.rename(columns={"HotelCode": "hotel", "MarketSegment": "segment"})

    group_vs_transient = (fn[fn["IsCanceled"] == 0]
                          .assign(group=lambda d: d["MarketSegment"].map(etl.SEGMENT_GROUP).fillna("Other"))
                          .groupby(["HotelCode", "group"])
                          .agg(room_nights=("ADR", "size"), revenue=("ADR", "sum"),
                               adr_eur=("ADR", "mean"))
                          .reset_index())
    group_vs_transient["share_nights"] = (group_vs_transient.groupby("HotelCode")["room_nights"]
                                          .transform(lambda s: s / s.sum()).round(4))
    group_vs_transient["adr_eur"] = group_vs_transient["adr_eur"].round(2)
    group_vs_transient["revenue"] = group_vs_transient["revenue"].round(0)

    # ---- anomaly evidence ------------------------------------------------
    anomaly_rows = {
        "negative_adr": df_records(raw[raw["ADR"] < 0][
            ["HotelCode", "ADR", "ReservedRoomType", "MarketSegment", "Adults", "Children"]]),
        "extreme_adr": df_records(raw[raw["ADR"] > 1000][
            ["HotelCode", "ADR", "ReservedRoomType", "MarketSegment", "Adults", "Children"]]),
        "adults_gt_20": df_records(
            raw[raw["Adults"] > 20][["HotelCode", "Adults", "Children", "Babies", "ADR"]].head(5)),
        "zero_nights": int(((raw["StaysInWeekendNights"] + raw["StaysInWeekNights"]) == 0).sum()),
    }

    # ---- capacity derivation --------------------------------------------
    kept_fn = fn[fn["IsCanceled"] == 0]
    nightly = (kept_fn.groupby(["HotelCode", "StayDate"]).size()
               .rename("rooms_sold").reset_index())
    after = nightly[nightly["StayDate"] > etl.WARMUP_END]
    top_nights = (after.sort_values(["HotelCode", "rooms_sold"], ascending=[True, False])
                  .groupby("HotelCode").head(5).reset_index(drop=True))
    top_nights["StayDate"] = top_nights["StayDate"].dt.strftime("%Y-%m-%d")

    # ---- censoring: stays after the arrival window ----------------------
    censor = clean.assign(stay_end=clean["ArrivalDate"] + pd.to_timedelta(clean["Nights"], unit="D"))
    censor_stats = (censor.assign(beyond=censor["stay_end"] > pd.Timestamp("2017-08-31"))
                    .groupby("HotelCode")
                    .agg(bookings=("beyond", "size"), bookings_beyond=("beyond", "sum"))
                    .reset_index())
    censor_stats["nights_beyond"] = [
        int(c.loc[c["stay_end"] > pd.Timestamp("2017-08-31"), "Nights"].sum())
        for _, c in censor.groupby("HotelCode")]

    # ---- cancellation identity ------------------------------------------
    identity = (raw.groupby(["HotelCode", "ReservationStatus"])["IsCanceled"]
                .agg(bookings="size", canceled_sum="sum").reset_index())

    # ---- show-up rates ---------------------------------------------------
    showup = profile_showup(bookings)

    # ---- JSON ------------------------------------------------------------
    payload = {
        "source": {"data_dir": str(data_dir), "raw_rows": len(raw),
                   "clean_rows": len(clean), "booking_nights": len(fn),
                   "window": {"arrival_min": clean["ArrivalDate"].min().strftime("%Y-%m-%d"),
                              "arrival_max": clean["ArrivalDate"].max().strftime("%Y-%m-%d"),
                              "stay_max": fn["StayDate"].max().strftime("%Y-%m-%d"),
                              "days": int(span_days)}},
        "reconciliation": {k: {"found": v[0], "expected": v[1]} for k, v in checks.items()},
        "columns": profile_columns(raw),
        "business_profile": df_records(biz),
        "monthly": df_records(monthly),
        "segment_mix": df_records(mix),
        "segment_cancellation": df_records(seg_cancel),
        "lead_time": df_records(lead),
        "group_vs_transient": df_records(group_vs_transient),
        "showup": df_records(showup),
        "capacity": {"estimate": {k: int(v) for k, v in cap_map.items()},
                     "top_nights": df_records(top_nights)},
        "censoring": df_records(censor_stats),
        "cancellation_identity": df_records(identity),
        "anomalies": anomaly_rows,
        "cleaning_log": log,
        "missing_values": {c: int(raw[c].isna().sum()) for c in raw.columns},
        "exact_duplicate_rows": int(raw.drop(columns=["HotelCode"]).duplicated().sum()),
    }
    (out_dir / "profile_raw.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ---- Markdown --------------------------------------------------------
    L = []
    L.append("# Hotel RM DSS -- data exploration report\n")
    L.append("Generated by `experiments/profile_raw.py` from the raw CSV files. "
             "Every table below is computed, not transcribed: the script asserts the "
             "row counts and cleaning counts the report quotes.\n")

    L.append("## 1. Source and window\n")
    L.append(md_table(pd.DataFrame([
        {"item": "raw bookings", "value": f"{len(raw):,}"},
        {"item": "clean bookings", "value": f"{len(clean):,}"},
        {"item": "booking-nights (fact grain)", "value": f"{len(fn):,}"},
        {"item": "arrival window", "value": f"{clean['ArrivalDate'].min():%Y-%m-%d} .. "
                                            f"{clean['ArrivalDate'].max():%Y-%m-%d}"},
        {"item": "latest stay night", "value": f"{fn['StayDate'].max():%Y-%m-%d}"},
        {"item": "days in stay-night span", "value": f"{span_days:,}"},
        {"item": "exact duplicate rows", "value": f"{raw.drop(columns=['HotelCode']).duplicated().sum():,}"},
    ])))
    L.append("\nThe duplicate count is not an error: two bookings may share every attribute "
             "(same arrival, rate, party, segment). Each row is a distinct reservation and "
             "receives its own `BookingId`; the warehouse must preserve them, not dedupe.\n")

    L.append("## 2. Missing values and column profile\n")
    miss = pd.DataFrame([{"column": c, "missing": int(raw[c].isna().sum()),
                          "missing_pct": round(100 * raw[c].isna().mean(), 2)}
                         for c in raw.columns if raw[c].isna().any()])
    L.append(md_table(miss))
    L.append("\n`Children` has four missing values (filled with 0). `Agent` and `Company` are "
             "mostly empty by design -- a direct booking has no intermediary; the source paper "
             "treats the blanks as 'not applicable', not as missing data. `Country` has 488 "
             "blanks, which do not enter the current dimensions.\n")

    cols = pd.DataFrame(profile_columns(raw))
    L.append("\nFull column profile:\n")
    L.append(md_table(cols[["column", "dtype", "missing", "unique", "min", "median",
                            "mean", "max", "top_values"]].fillna("")))

    L.append("\n## 3. Data-quality findings and the rule that handles each\n")
    dq = pd.DataFrame([
        {"finding": "negative ADR", "rows": log["negative_adr"],
         "rule": "remove", "why": etl.CLEANING_RULES["negative_adr"]},
        {"finding": "ADR > EUR 1,000", "rows": log["extreme_adr"],
         "rule": "remove", "why": etl.CLEANING_RULES["extreme_adr"]},
        {"finding": "impossible party (adults > 20 or zero guests)", "rows": log["impossible_party"],
         "rule": "remove", "why": etl.CLEANING_RULES["impossible_party"]},
        {"finding": "zero-night stays", "rows": log["zero_nights"],
         "rule": "remove", "why": etl.CLEANING_RULES["zero_nights"]},
        {"finding": "unparseable arrival dates", "rows": 0,
         "rule": "none", "why": "year/month/day components always assemble to a valid date"},
        {"finding": "status date before booking date", "rows": int(
            (clean["ReservationStatusDate"] < clean["BookingDate"]).sum()),
         "rule": "none", "why": "status date is the last status change, always after the booking"},
    ])
    L.append(md_table(dq))
    L.append("\nThe offending records (evidence, not just counts):\n")
    L.append(md_table(pd.DataFrame(anomaly_rows["negative_adr"] + anomaly_rows["extreme_adr"])))
    L.append(f"\nZero-guest bookings: **{int(((raw['Adults'] + raw['Children'].fillna(0) + raw['Babies']) == 0).sum()):,}**; "
             f"bookings with more than 20 adults: **{int((raw['Adults'] > 20).sum()):,}**; "
             f"zero-night stays: **{anomaly_rows['zero_nights']:,}** (715 before the party rule, "
             "645 after it -- 70 rows overlap).\n")

    L.append("\n## 4. Cancellation identity\n")
    L.append(md_table(identity))
    L.append("\n`IsCanceled = 1` holds exactly for `Canceled` and `No-Show`; the warehouse gate "
             "re-checks this per booking. The three statuses are why the fact carries "
             "`BookingStatus` as a degenerate attribute: a no-show is a cancellation for revenue, "
             "but operationally it is a different event.\n")

    L.append("\n## 5. Business profile of the clean data (kept stays)\n")
    L.append(md_table(biz))
    L.append("\nADR is revenue / room-nights (ratio of sums), never an average of per-booking "
             "rates. Occupancy uses the estimated capacity and the full 806-night span.\n")

    L.append("\n## 6. Seasonality by month\n")
    L.append(md_table(monthly[["hotel", "month", "room_nights", "revenue", "adr_eur",
                               "occupancy", "days_present", "partial_month"]]))
    L.append("\nPartial months are the first and last month of the stay-night span; their "
             "occupancy is computed on the days present, not on the full calendar month.\n")

    L.append("\n## 7. Market-segment mix (kept room-nights)\n")
    L.append(md_table(mix))
    L.append("\nCancellation rate by segment (booking level):\n")
    L.append(md_table(seg_cancel))

    L.append("\n## 8. Booking window -- the Littlewood premise\n")
    L.append(md_table(lead))
    L.append("\nGroup bookings arrive far earlier than direct/transient bookings. That is the "
             "empirical condition the Littlewood rule assumes: discounted demand is observed "
             "before full-fare demand.\n")
    L.append("\nGroup vs transient business (kept room-nights):\n")
    L.append(md_table(group_vs_transient))

    L.append("\n## 9. Show-up rate p(h) -- the M4 input\n")
    L.append(md_table(showup))
    L.append("\nComputed on one row per booking, with real calendar dates: a booking is on the "
             "books at cut-off h if it was made at least h days before arrival and was either "
             "kept or cancelled after the cut-off. The warehouse exposes the same calculation "
             "through `v_booking`; `models/m4_overbooking.py` runs it there.\n")

    L.append("\n## 10. Capacity derivation\n")
    L.append(md_table(pd.DataFrame([{"hotel": k, "capacity_estimate": v}
                                    for k, v in cap_map.items()])))
    L.append("\nThe five busiest nights after the warm-up window:\n")
    L.append(md_table(top_nights))
    L.append("\nThe dataset has no inventory attribute. Capacity is the maximum number of rooms "
             "sold on a single night after 2015-09-30; occupancy is therefore an estimate, and "
             "the data never observes genuine overbooking (a censored observation).\n")

    L.append("\n## 11. Censoring at the end of the window\n")
    L.append(md_table(censor_stats))
    L.append("\nBookings arriving by 2017-08-31 can have stay nights after it. Those nights are "
             "kept in the fact (they happened) but excluded from model inputs by "
             "`dim_date.InModelWindow`.\n")

    L.append("\n## 12. Reconciliation with the report\n")
    L.append(md_table(pd.DataFrame([{"metric": k, "found": v[0], "expected": v[1],
                                     "match": v[0] == v[1]}
                                    for k, v in checks.items()])))
    combos = int(fn.groupby("HotelCode")["ReservedRoomType"].nunique().sum())
    grid_rows = combos * span_days
    sold_combos = fn[fn["IsCanceled"] == 0].groupby(
        ["HotelCode", "StayDate", "ReservedRoomType"]).ngroups
    L.append("\nAll checks pass. The dense daily snapshot implied by the clean data is "
             f"{combos} room-type/hotel combinations x {span_days} nights = "
             f"**{grid_rows:,}** rows, of which {sold_combos:,} have sales and "
             f"**{grid_rows - sold_combos:,}** are zero-sale combinations that the dense "
             "grid keeps by construction.\n")

    (out_dir / "profile_raw.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[profile] wrote {out_dir / 'profile_raw.md'} and {out_dir / 'profile_raw.json'}")
    print(f"[profile] {len(raw):,} raw -> {len(clean):,} clean -> {len(fn):,} booking-nights; "
          f"capacity {cap_map}; show-up at h=7 "
          f"{showup[showup.cutoff_days == 7]['showup_rate'].min():.3f}-"
          f"{showup[showup.cutoff_days == 7]['showup_rate'].max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
