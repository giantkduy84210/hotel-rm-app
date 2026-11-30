"""
Fetch the public hotel-booking dataset and rebuild the two source files H1/H2.

The project's source is Antonio, Almeida & Nunes (2019), "Hotel booking demand
datasets", Data in Brief 26:104412 (CC BY 4.0).  The release is distributed as
one combined CSV (119,390 bookings, 31 columns + a `hotel` column) on the
public mirrors; the authors' own H1.csv / H2.csv are the same records split by
property.  This script reproduces that split deterministically, so a clean
clone can rebuild the warehouse without a manual download:

    python scripts/fetch_data.py            # writes data/raw/H1.csv, H2.csv
    python scripts/fetch_data.py --force    # re-download even if files exist

The script is deliberately strict: it validates the known row counts and the
anomaly counts the report's cleaning log depends on (1 negative ADR, 1 ADR
above the EUR 1,000 cap, 190 impossible parties, 715 zero-night stays).  If a
mirror ever serves a different file, the script fails instead of silently
building a different warehouse.

Provenance, URL and SHA-256 of the downloaded file are written to
data/raw/SOURCE.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# A stable public mirror of the combined release.  Override with --url if it
# moves; the Kaggle "Hotel booking demand" dataset (jessemostipak) is the
# canonical public copy of the same file.
DEFAULT_URL = ("https://raw.githubusercontent.com/aaqibqadeer/"
               "Hotel-booking-demand/master/hotel_bookings.csv")

HOTEL_CODES = {"Resort Hotel": "H1", "City Hotel": "H2"}

# snake_case (combined file) -> PascalCase (the authors' H1.csv / H2.csv)
COLUMNS = {
    "is_canceled": "IsCanceled",
    "lead_time": "LeadTime",
    "arrival_date_year": "ArrivalDateYear",
    "arrival_date_month": "ArrivalDateMonth",
    "arrival_date_week_number": "ArrivalDateWeekNumber",
    "arrival_date_day_of_month": "ArrivalDateDayOfMonth",
    "stays_in_weekend_nights": "StaysInWeekendNights",
    "stays_in_week_nights": "StaysInWeekNights",
    "adults": "Adults",
    "children": "Children",
    "babies": "Babies",
    "meal": "Meal",
    "country": "Country",
    "market_segment": "MarketSegment",
    "distribution_channel": "DistributionChannel",
    "is_repeated_guest": "IsRepeatedGuest",
    "previous_cancellations": "PreviousCancellations",
    "previous_bookings_not_canceled": "PreviousBookingsNotCanceled",
    "reserved_room_type": "ReservedRoomType",
    "assigned_room_type": "AssignedRoomType",
    "booking_changes": "BookingChanges",
    "deposit_type": "DepositType",
    "agent": "Agent",
    "company": "Company",
    "days_in_waiting_list": "DaysInWaitingList",
    "customer_type": "CustomerType",
    "adr": "ADR",
    "required_car_parking_spaces": "RequiredCarParkingSpaces",
    "total_of_special_requests": "TotalOfSpecialRequests",
    "reservation_status": "ReservationStatus",
    "reservation_status_date": "ReservationStatusDate",
}

# Expected fingerprints of the public release (and of the cleaning log in the
# report).  Any deviation means the source is not the file the report describes.
EXPECTED_ROWS = {"H1": 40_060, "H2": 79_330, "total": 119_390}
EXPECTED_ANOMALIES = {
    "negative_adr": 1,
    "extreme_adr_gt_1000": 1,
    "impossible_party": 190,
    "zero_night_stays": 715,
}


def _download(url: str, dest: Path) -> None:
    import urllib.request

    print(f"[fetch] downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    print(f"[fetch] saved {dest.stat().st_size:,} bytes to {dest}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_source_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """Combined release -> the 31-column PascalCase source schema."""
    df = raw.rename(columns=COLUMNS)
    if "hotel" not in raw.columns:
        raise ValueError("combined file has no 'hotel' column -- is this the release?")

    # The mirror stores reservation_status_date as dd-mm-yy; the authors' CSV
    # stores ISO.  Parse explicitly (never let pandas guess month-first).
    rsd = df["ReservationStatusDate"].astype(str)
    parsed = pd.to_datetime(rsd, format="%d-%m-%y", errors="coerce")
    fallback = pd.to_datetime(rsd, errors="coerce", format="mixed", dayfirst=True)
    df["ReservationStatusDate"] = parsed.fillna(fallback)
    if df["ReservationStatusDate"].isna().any():
        bad = int(df["ReservationStatusDate"].isna().sum())
        raise ValueError(f"{bad} ReservationStatusDate values could not be parsed")

    # Agent / Company are identifier numbers; keep them as nullable integers so
    # the CSV keeps the source's numeric form (blank when unknown).
    for c in ("Agent", "Company"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")

    ordered = list(COLUMNS.values())
    out = df[ordered].copy()
    out["ReservationStatusDate"] = out["ReservationStatusDate"].dt.strftime("%Y-%m-%d")
    return out


def _validate_anomalies(df: pd.DataFrame) -> dict:
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    found = {
        "negative_adr": int((df["ADR"] < 0).sum()),
        "extreme_adr_gt_1000": int((df["ADR"] > 1000).sum()),
        "impossible_party": int(((df["Adults"] > 20) |
                                 ((df["Adults"] + df["Children"].fillna(0) +
                                   df["Babies"]) == 0)).sum()),
        "zero_night_stays": int((nights == 0).sum()),
    }
    bad = {k: (found[k], v) for k, v in EXPECTED_ANOMALIES.items() if found[k] != v}
    if bad:
        raise ValueError(f"source fingerprint mismatch (found, expected): {bad}")
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--force", action="store_true",
                    help="download even if H1.csv and H2.csv already exist")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    h1, h2 = data_dir / "H1.csv", data_dir / "H2.csv"

    if h1.exists() and h2.exists() and not args.force:
        n1 = sum(1 for _ in open(h1, encoding="utf-8")) - 1
        n2 = sum(1 for _ in open(h2, encoding="utf-8")) - 1
        if n1 == EXPECTED_ROWS["H1"] and n2 == EXPECTED_ROWS["H2"]:
            print(f"[fetch] {h1} ({n1:,}) and {h2} ({n2:,}) already present -- "
                  f"use --force to re-download")
            return 0
        print(f"[fetch] existing files have unexpected counts ({n1:,}/{n2:,}) -- "
              f"re-downloading")

    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "_source" / "hotel_bookings.csv"
    if not cache.exists() or args.force:
        _download(args.url, cache)

    raw = pd.read_csv(cache, dtype={"agent": str, "company": str})
    if len(raw) != EXPECTED_ROWS["total"]:
        raise ValueError(f"expected {EXPECTED_ROWS['total']:,} rows, got {len(raw):,}")

    hotels = raw["hotel"].map(HOTEL_CODES)
    if hotels.isna().any():
        raise ValueError(f"unknown hotel labels: {sorted(raw['hotel'].unique())}")
    raw = raw.assign(hotel=hotels)

    src = _to_source_schema(raw)
    anomalies = _validate_anomalies(src)

    counts = {}
    for code, out in (("H1", h1), ("H2", h2)):
        part = src[raw["hotel"].eq(code).to_numpy()]
        part.to_csv(out, index=False)
        counts[code] = len(part)
        print(f"[fetch] wrote {out} ({len(part):,} bookings, {part.shape[1]} columns)")

    if counts["H1"] != EXPECTED_ROWS["H1"] or counts["H2"] != EXPECTED_ROWS["H2"]:
        raise ValueError(f"split counts {counts} do not match {EXPECTED_ROWS}")

    meta = {
        "source_url": args.url,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": _sha256(cache),
        "rows": counts,
        "anomalies": anomalies,
        "license": "CC BY 4.0 -- Antonio, Almeida & Nunes (2019), Data in Brief 26:104412",
        "note": ("Combined public release split by property into the authors' H1/H2 "
                 "schema; reservation_status_date normalised to ISO (the mirror "
                 "publishes dd-mm-yy)."),
    }
    (data_dir / "SOURCE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[fetch] provenance -> {data_dir / 'SOURCE.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
