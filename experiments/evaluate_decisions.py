"""
EV2 -- "follow the app" against the usual way, on real data the app had
not seen (PLAN 0.12, D17).

We stand on 31 Dec 2016: everything the app uses (forecast, regular rates,
the share of bookings and of group rooms that really arrive) is measured on
nights up to that day only. Each decision is then applied to Jan-Aug 2017
and scored against what really happened.

  M4  booking limit: replay every 2017 booking and cancellation in time
      order under three policies (no overbooking / the app's limit / take
      every booking); a limit counts the bookings on the books at that
      moment, so a cancelled booking frees its place. At the estimated
      capacity and at 90% and 80% of it.
  M2  group quote: every 2017 night with real group rooms. The app's lowest
      rate for that many rooms (forecast made a month ahead) against the
      habit "groups get 20% off the regular rate". Scored against the
      rate the app would have quoted had its forecast been exactly right
      (the regular rooms really sold that night), and against which nights
      turned out full.
  M3  week allocation: real 2017 weeks with three or more group requests
      (5+ rooms, same arrival and length). The app's choice against "first
      come, first served" and "highest rate first".
  M5  rate needed: no price experiments in the data, so only the reality
      check: does the rate needed stay within rates the hotel has reached?

Run:  .venv/bin/python experiments/evaluate_decisions.py
Writes experiments/results/evaluate_decisions.json and prints the tables.
"""

import itertools
import json
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import duckdb
import numpy as np
import pandas as pd

import models.m1_forecast as m1
import models.m2_littlewood as m2
import models.m4_overbooking as m4
import models.m5_pricing as m5

OUT = ROOT / "experiments" / "results"
STAND = pd.Timestamp("2016-12-31")          # the day we pretend it is
TEST_FROM, TEST_TO = date(2017, 1, 1), date(2017, 8, 31)
LEAD_DAYS = 31                               # group and week decisions: a month ahead
BUSY = 0.95                                  # a night is "full" at 95% of rooms
RULE_DISCOUNT = 0.20                         # the habit: groups get 20% off


def dkey(d) -> int:
    return int(pd.Timestamp(d).strftime("%Y%m%d"))


# ---------------------------------------------------------------- inputs
def capacity(con, hotel):
    return int(con.execute("SELECT CapacityEstimate FROM dim_hotel WHERE HotelCode = ?",
                           [hotel]).fetchone()[0])


def train_month_inputs(con, hotel):
    """Regular rate and regular share per month-of-year, nights up to STAND."""
    rate = dict(con.execute("""
        SELECT d.Month, AVG(f.ADR) FROM fact_room_night f
        JOIN dim_hotel h USING (HotelKey) JOIN dim_date d ON d.DateKey = f.DateKey
        JOIN dim_market_segment s ON s.MarketSegmentKey = f.MarketSegmentKey
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND s.MarketSegment <> 'Groups'
          AND d.Date <= ? GROUP BY 1""", [hotel, STAND.date()]).fetchall())
    share = dict(con.execute("""
        SELECT ad.Month, AVG(CASE WHEN s.MarketSegment <> 'Groups' THEN 1.0 ELSE 0.0 END)
        FROM v_booking b JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        JOIN dim_date ad ON ad.DateKey = b.ArrivalDateKey
        WHERE h.HotelCode = ? AND b.IsCanceled = 0 AND ad.Date <= ? GROUP BY 1""",
        [hotel, STAND.date()]).fetchall())
    return rate, share


def train_group_pickup(con, hotel, ahead):
    row = con.execute("""
        SELECT COUNT(*), SUM(CASE WHEN b.IsCanceled = 0 THEN 1 ELSE 0 END)
        FROM v_booking b JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND s.MarketSegment = 'Groups' AND b.ArrivalDate <= ?
          AND b.LeadTime >= ?
          AND (b.IsCanceled = 0 OR date_diff('day', b.CancelDate, b.ArrivalDate) < ?)""",
        [hotel, STAND.date(), ahead, ahead]).fetchone()
    return row[1] / row[0]


def train_showup(con, hotel, month, cutoff=7):
    row = con.execute("""
        SELECT COUNT(*), SUM(CASE WHEN b.IsCanceled = 0 THEN 1 ELSE 0 END)
        FROM v_booking b JOIN dim_hotel h USING (HotelKey)
        JOIN dim_date ad ON ad.DateKey = b.ArrivalDateKey
        WHERE h.HotelCode = ? AND ad.Month = ? AND ad.Date <= ? AND b.LeadTime >= ?
          AND (b.IsCanceled = 0 OR date_diff('day', b.CancelDate, ad.Date) < ?)""",
        [hotel, month, STAND.date(), cutoff, cutoff]).fetchone()
    return row[1] / row[0]


def forecasts_month_ahead(con, hotel):
    """Rooms forecast for every test night, made LEAD_DAYS before its month
    starts with the hotel's winning method, plus that method's error spread
    measured the same way on 2016 (so nothing from 2017 leaks in)."""
    series = m1.read_series(con, hotel)
    fc = m1.winning_forecaster(con, hotel)
    f = fc["forecast"]

    def month_forecast(first):
        cut = first - pd.Timedelta(days=LEAD_DAYS)
        train = series[series.index <= np.datetime64(cut)]
        last = pd.Timestamp(train.index[-1])
        end = first + pd.offsets.MonthEnd(0)
        horizon = (end - last).days
        out = np.asarray(f(train, horizon))
        idx = pd.date_range(last + pd.Timedelta(days=1), periods=horizon)
        return pd.Series(out, idx)[first:end]

    errors = []
    for m in pd.date_range("2016-03-01", "2016-12-01", freq="MS"):
        pred = month_forecast(m)
        act = series[pred.index]
        errors.extend((act.values - pred.values).tolist())
    sigma = float(np.std(errors))
    mu = pd.concat([month_forecast(m) for m in
                    pd.date_range(TEST_FROM, TEST_TO, freq="MS")])
    return mu, sigma, fc["method"]


def actual_nights(con, hotel):
    """Per test night: kept regular rooms, their rate, kept group rooms, total."""
    rows = con.execute("""
        SELECT f.DateKey,
               SUM(CASE WHEN s.MarketSegment <> 'Groups' THEN 1 ELSE 0 END),
               AVG(CASE WHEN s.MarketSegment <> 'Groups' THEN f.ADR END),
               SUM(CASE WHEN s.MarketSegment = 'Groups' THEN 1 ELSE 0 END),
               AVG(CASE WHEN s.MarketSegment = 'Groups' THEN f.ADR END),
               COUNT(*)
        FROM fact_room_night f JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s ON s.MarketSegmentKey = f.MarketSegmentKey
        WHERE h.HotelCode = ? AND f.IsCanceled = 0 AND f.DateKey BETWEEN ? AND ?
        GROUP BY 1""", [hotel, dkey(TEST_FROM), dkey(TEST_TO)]).fetchall()
    return {r[0]: {"reg": r[1], "reg_rate": r[2], "grp": r[3], "grp_rate": r[4],
                   "total": r[5]} for r in rows}


# ---------------------------------------------------------------- M4
def replay_events(bookings, limit_of, C, r_of_night, c_w, window):
    """Bookings and cancellations in time order. A booking is taken only if
    every night it covers has fewer than limit_of(arrival) bookings on the
    books right now; a cancellation frees its place. Then each night: the
    kept bookings fill the rooms, the rest are moved to another hotel."""
    events = []
    for bid, arr, n, canceled, adr, bdate, cdate in bookings:
        nights = [dkey(arr + timedelta(days=i)) for i in range(n)]
        events.append((bdate, 1, bid, nights, canceled, dkey(arr)))
        if canceled and cdate is not None:
            events.append((max(cdate, bdate), 2, bid, nights, canceled, dkey(arr)))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    on_books, kept, taken = defaultdict(int), defaultdict(int), set()
    for when, kind, bid, nights, canceled, arr in events:
        if kind == 1:
            lim = limit_of(arr)
            if lim is not None and any(on_books[d] >= lim for d in nights):
                continue
            taken.add(bid)
            for d in nights:
                on_books[d] += 1
                if not canceled:
                    kept[d] += 1
        elif bid in taken:
            for d in nights:
                on_books[d] -= 1
    rev = wc = 0.0
    occupied = walked = 0
    for d in window:
        s = kept.get(d, 0)
        occ, wlk = min(s, C), max(s - C, 0)
        rev += r_of_night.get(d, 100.0) * occ
        wc += c_w * wlk
        occupied += occ
        walked += wlk
    return {"net_revenue": round(rev - wc, 0), "revenue": round(rev, 0),
            "walk_cost": round(wc, 0), "occupied_room_nights": occupied,
            "walked_guests": walked, "nights_with_moves": None}


def recent_showup(con, hotel, month, cutoff=7):
    """Share measured on the 12 months of arrivals that ended a month before
    the planned month: what a monthly data refresh would show."""
    first = pd.Timestamp(2017, month, 1)
    lo, hi = first - pd.DateOffset(months=13), first - pd.DateOffset(months=1)
    row = con.execute("""
        SELECT COUNT(*), SUM(CASE WHEN b.IsCanceled = 0 THEN 1 ELSE 0 END)
        FROM v_booking b JOIN dim_hotel h USING (HotelKey)
        WHERE h.HotelCode = ? AND b.ArrivalDate >= ? AND b.ArrivalDate < ? AND b.LeadTime >= ?
          AND (b.IsCanceled = 0 OR date_diff('day', b.CancelDate, b.ArrivalDate) < ?)""",
        [hotel, lo.date(), hi.date(), cutoff, cutoff]).fetchone()
    return row[1] / row[0]


def evaluate_m4(con, hotel):
    C = capacity(con, hotel)
    rate, _ = train_month_inputs(con, hotel)
    adr_all = float(np.mean(list(rate.values())))
    c_w = 1.5 * adr_all
    p = {m: train_showup(con, hotel, m) for m in range(1, 9)}
    p_recent = {m: recent_showup(con, hotel, m) for m in range(1, 9)}
    bookings = con.execute("""
        SELECT b.BookingId, b.ArrivalDate, b.Nights, b.IsCanceled, b.ADR,
               CAST(b.ArrivalDate - b.LeadTime * INTERVAL 1 DAY AS DATE) AS bdate,
               b.CancelDate
        FROM v_booking b JOIN dim_hotel h USING (HotelKey)
        WHERE h.HotelCode = ? AND b.ArrivalDate BETWEEN ? AND ? AND b.Nights > 0
        ORDER BY bdate, b.BookingId""",
        [hotel, TEST_FROM - timedelta(days=31), TEST_TO]).fetchall()
    window = [dkey(TEST_FROM + timedelta(days=i))
              for i in range((TEST_TO - TEST_FROM).days + 1)]
    month_of = {k: int(str(k)[4:6]) for k in window}
    r_of_night = {k: v["reg_rate"] or rate[month_of[k]]
                  for k, v in actual_nights(con, hotel).items()}
    out = {"capacity": C, "walk_cost": round(c_w, 2),
           "arrive_share_train": {m: round(v, 4) for m, v in p.items()},
           "arrive_share_recent": {m: round(v, 4) for m, v in p_recent.items()}, "levels": {}}
    for stress in (1.0, 0.9, 0.8):
        Cs = int(round(C * stress))
        B = {m: m4.optimal_booking_limit(Cs, p[m], rate[m], 1.5 * rate[m])[0]
             for m in range(1, 9)}

        B2 = {m: m4.optimal_booking_limit(Cs, p_recent[m], rate[m], 1.5 * rate[m])[0]
              for m in range(1, 9)}

        def lim(d, B=B):
            m = int(str(d)[4:6])
            return B.get(m, Cs) if d >= dkey(TEST_FROM) else Cs
        res = {
            "no_overbooking": replay_events(bookings, lambda d: Cs, Cs, r_of_night, c_w, window),
            "app_limit": replay_events(bookings, lim, Cs, r_of_night, c_w, window),
            "app_limit_monthly_refresh": replay_events(
                bookings, lambda d: lim(d, B2), Cs, r_of_night, c_w, window),
            "take_all": replay_events(bookings, lambda d: None, Cs, r_of_night, c_w, window),
            "limits": B, "limits_monthly_refresh": B2,
        }
        out["levels"][f"{int(stress * 100)}%"] = res
    return out


# ---------------------------------------------------------------- M2
def evaluate_m2(con, hotel, mu, sigma, nights):
    C = capacity(con, hotel)
    rate, share = train_month_inputs(con, hotel)
    rows = []
    for k, n in sorted(nights.items()):
        if not n["grp"]:
            continue
        d = pd.Timestamp(str(k))
        si = {"capacity": C, "sigma": sigma,
              "nights": [{"date": d.strftime("%Y-%m-%d"), "mu": float(mu[d]) * share[d.month],
                          "p_H": rate[d.month]}]}
        floor = m2.quote(si, n["grp"], 1.0)["floor_rate"]
        hind = dict(si, nights=[dict(si["nights"][0], mu=float(n["reg"]))])
        floor_h = m2.quote(hind, n["grp"], 1.0)["floor_rate"]
        regular = rate[d.month]
        rows.append({"date": d.strftime("%Y-%m-%d"), "group_rooms": n["grp"],
                     "group_rate": round(n["grp_rate"], 2), "app_floor": floor,
                     "hindsight_floor": floor_h, "regular_rooms_forecast": round(float(mu[d]) * share[d.month], 1),
                     "regular_rooms_sold": n["reg"],
                     "rule_floor": round((1 - RULE_DISCOUNT) * regular, 2),
                     "full": n["total"] >= BUSY * C,
                     "regular_rate_that_night": round(n["reg_rate"] or regular, 2)})

    def score(key):
        right = lambda r: r["group_rate"] >= r["hindsight_floor"]       # worth taking, in hindsight
        says = lambda r: r["group_rate"] >= r[key]
        wrong = [r for r in rows if says(r) != right(r)]
        cost = sum(r["group_rooms"] * abs(r["group_rate"] - r["hindsight_floor"]) for r in wrong)
        flagged = [r for r in rows if r["group_rate"] < r[key]]
        passed = [r for r in rows if r["group_rate"] >= r[key]]
        money = lambda rs: sum(r["group_rooms"] * max(0.0, r["regular_rate_that_night"] - r["group_rate"])
                               for r in rs if r["full"])
        return {
            "agrees_with_hindsight": len(rows) - len(wrong),
            "wrong_calls": len(wrong),
            "wrong_calls_turned_away_good_group": sum(right(r) and not says(r) for r in wrong),
            "wrong_calls_let_in_cheap_group": sum(says(r) and not right(r) for r in wrong),
            "money_of_wrong_calls": round(cost, 0),
            "mean_gap_to_hindsight_floor": round(float(np.mean([abs(r[key] - r["hindsight_floor"]) for r in rows])), 2),
            "nights_flagged": len(flagged),
            "flagged_and_full": sum(r["full"] for r in flagged),
            "flagged_but_not_full": sum(not r["full"] for r in flagged),
            "passed_but_full": sum(r["full"] for r in passed),
            "money_on_full_flagged_nights": round(money(flagged), 0),
            "money_on_full_missed_nights": round(money(passed), 0),
            "group_revenue_on_quiet_flagged_nights": round(sum(
                r["group_rooms"] * r["group_rate"] for r in flagged if not r["full"]), 0),
        }
    full = sum(r["full"] for r in rows)
    fc = np.array([r["regular_rooms_forecast"] for r in rows])
    act = np.array([r["regular_rooms_sold"] for r in rows])
    return {"group_nights": len(rows), "full_group_nights": full, "sigma": round(sigma, 1),
            "worth_taking_in_hindsight": sum(r["group_rate"] >= r["hindsight_floor"] for r in rows),
            "regular_forecast_mean": round(float(fc.mean()), 1),
            "regular_sold_mean": round(float(act.mean()), 1),
            "app": score("app_floor"), "rule_20pct": score("rule_floor"), "nights": rows}


# ---------------------------------------------------------------- M3
def week_offers(con, hotel):
    rows = con.execute("""
        SELECT b.ArrivalDate, b.Nights, COUNT(*) AS rooms,
               SUM(CASE WHEN b.IsCanceled = 0 THEN 1 ELSE 0 END) AS kept,
               AVG(b.ADR) AS rate, MIN(b.ArrivalDate - b.LeadTime * INTERVAL 1 DAY) AS asked
        FROM v_booking b JOIN dim_hotel h USING (HotelKey)
        JOIN dim_market_segment s USING (MarketSegmentKey)
        WHERE h.HotelCode = ? AND s.MarketSegment = 'Groups'
          AND b.ArrivalDate BETWEEN ? AND ? AND b.Nights > 0
        GROUP BY 1, 2 HAVING COUNT(*) >= 5""", [hotel, TEST_FROM, TEST_TO]).fetchall()
    weeks = defaultdict(list)
    for a, n, rooms, kept, rate, asked in rows:
        a = pd.Timestamp(a)
        weeks[a - pd.Timedelta(days=a.weekday())].append(
            {"arrival": a, "nights": int(n), "rooms": int(rooms), "kept": int(kept),
             "rate": float(rate), "asked": pd.Timestamp(asked)})
    return {w: o for w, o in weeks.items() if len(o) >= 3}


def evaluate_m3(con, hotel, mu, sigma, nights):
    C = capacity(con, hotel)
    rate, share = train_month_inputs(con, hotel)
    pick = train_group_pickup(con, hotel, LEAD_DAYS)
    weeks = week_offers(con, hotel)
    out_weeks = []
    for wk, offers in sorted(weeks.items()):
        offers = sorted(offers, key=lambda o: o["asked"])[:12]
        for o in offers:
            o["dates"] = [o["arrival"] + pd.Timedelta(days=i) for i in range(o["nights"])]
            o["used"] = o["rooms"] * pick
        dates = sorted({d for o in offers for d in o["dates"]})
        dates = [d for d in dates if TEST_FROM <= d.date() <= TEST_TO]
        # group rooms on those nights that belong to none of these offers
        background = {}
        for d in dates:
            n = nights.get(dkey(d), {"grp": 0})
            mine = sum(o["kept"] for o in offers if d in o["dates"])
            background[d] = max(0, n["grp"] - mine)

        def fits(sel, size="used"):
            return all(background[d] + sum(offers[i][size] for i in sel if d in offers[i]["dates"]) <= C
                       for d in dates)

        def expected(sel):
            g = sum(offers[i]["rate"] * offers[i]["used"] * len([d for d in offers[i]["dates"] if d in dates])
                    for i in sel)
            reg = sum(rate[d.month] * m2.expected_min_classic(
                float(mu[d]) * share[d.month], sigma,
                C - background[d] - sum(offers[i]["used"] for i in sel if d in offers[i]["dates"]))
                for d in dates)
            return g + reg

        def realised(sel):
            g = sum(offers[i]["rate"] * offers[i]["kept"] * len([d for d in offers[i]["dates"] if d in dates])
                    for i in sel)
            reg = 0.0
            for d in dates:
                n = nights.get(dkey(d), {"reg": 0, "reg_rate": None})
                free = C - background[d] - sum(offers[i]["kept"] for i in sel if d in offers[i]["dates"])
                reg += (n["reg_rate"] or rate[d.month]) * max(0, min(n["reg"], free))
            return g + reg

        def greedy(order):
            sel = []
            for i in order:
                if fits(sel + [i]):
                    sel.append(i)
            return sel
        idx = range(len(offers))
        subsets = [list(s) for r in range(len(offers) + 1)
                   for s in itertools.combinations(idx, r) if fits(list(s))]
        app = max(subsets, key=expected)
        fcfs = greedy(sorted(idx, key=lambda i: offers[i]["asked"]))
        high = greedy(sorted(idx, key=lambda i: -offers[i]["rate"]))
        took = list(idx)
        out_weeks.append({
            "week": wk.strftime("%Y-%m-%d"), "offers": len(offers),
            "app": sorted(app), "first_come": sorted(fcfs), "highest_rate": sorted(high),
            "expected": {k: round(float(expected(v)), 0) for k, v in
                         [("app", app), ("first_come", fcfs), ("highest_rate", high)]},
            "realised": {k: round(float(realised(v)), 0) for k, v in
                         [("app", app), ("first_come", fcfs), ("highest_rate", high),
                          ("hotel_took_all", took)]},
        })
    tot = lambda key, pol: round(sum(w[key][pol] for w in out_weeks), 0)
    differ = [w for w in out_weeks if not (w["app"] == w["first_come"] == w["highest_rate"])]
    return {"weeks": len(out_weeks), "weeks_where_choices_differ": len(differ),
            "group_pickup_used": round(pick, 3),
            "expected_total": {p: tot("expected", p) for p in ("app", "first_come", "highest_rate")},
            "realised_total": {p: tot("realised", p) for p in
                               ("app", "first_come", "highest_rate", "hotel_took_all")},
            "detail": out_weeks}


# ---------------------------------------------------------------- M5
def evaluate_m5(con, hotel):
    rows = []
    for month in (9, 10, 11, 12):
        for up in (0.05, 0.10, 0.15):
            r = m5.run(con, {"hotel": hotel, "month": month, "year": 2017, "target_uplift": up})
            normal = next(s for s in r["scenarios"] if s["key"] == "normal")
            rows.append({"month": month, "rise_wanted_pct": int(up * 100),
                         "rate_needed": normal.get("required_adr"),
                         "highest_rate_ever": r["reality_check"]["highest_adr"],
                         "beyond_history": bool(normal.get("beyond_history"))})
    return {"cases": len(rows), "beyond_history": sum(r["beyond_history"] for r in rows),
            "rows": rows}


def main():
    con = duckdb.connect(str(ROOT / "warehouse" / "hotel_rm.duckdb"), read_only=True)
    results = {"stand_on": str(STAND.date()), "test": [str(TEST_FROM), str(TEST_TO)]}
    for hotel in ("H1", "H2"):
        mu, sigma, method = forecasts_month_ahead(con, hotel)
        nights = actual_nights(con, hotel)
        results[hotel] = {
            "forecast_method": method,
            "M4": evaluate_m4(con, hotel),
            "M2": evaluate_m2(con, hotel, mu, sigma, nights),
            "M3": evaluate_m3(con, hotel, mu, sigma, nights),
            "M5": evaluate_m5(con, hotel),
        }
        r = results[hotel]
        print(f"\n=== {hotel} (forecast: {method}, spread {sigma:.1f} rooms) ===")
        for lvl, res in r["M4"]["levels"].items():
            print(f"  M4 {lvl:>4}: no-OB {res['no_overbooking']['net_revenue']:>11,.0f} | "
                  f"app {res['app_limit']['net_revenue']:>11,.0f} ({res['app_limit']['walked_guests']} moved) | "
                  f"app-refresh {res['app_limit_monthly_refresh']['net_revenue']:>11,.0f} "
                  f"({res['app_limit_monthly_refresh']['walked_guests']} moved) | "
                  f"take-all {res['take_all']['net_revenue']:>11,.0f} ({res['take_all']['walked_guests']} moved)")
        g = r["M2"]
        print(f"  M2: {g['group_nights']} group nights, {g['full_group_nights']} full")
        print(f"     worth taking in hindsight: {g['worth_taking_in_hindsight']}; regular rooms forecast "
              f"{g['regular_forecast_mean']} vs sold {g['regular_sold_mean']}")
        for k in ("app", "rule_20pct"):
            s = g[k]
            print(f"     {k:>10}: right {s['agrees_with_hindsight']}, wrong {s['wrong_calls']} "
                  f"(turned away good {s['wrong_calls_turned_away_good_group']}, let in cheap "
                  f"{s['wrong_calls_let_in_cheap_group']}), cost {s['money_of_wrong_calls']:,.0f}, "
                  f"gap {s['mean_gap_to_hindsight_floor']}")
            print(f"     {'':>10}  flagged {s['nights_flagged']:>3} (full {s['flagged_and_full']}, "
                  f"not full {s['flagged_but_not_full']}), missed full {s['passed_but_full']}, "
                  f"money on full flagged {s['money_on_full_flagged_nights']:,.0f}")
        w = r["M3"]
        print(f"  M3: {w['weeks']} weeks, choices differ in {w['weeks_where_choices_differ']}; "
              f"expected {w['expected_total']}; realised {w['realised_total']}")
        v = r["M5"]
        print(f"  M5: {v['beyond_history']} of {v['cases']} targets need a rate beyond the highest reached")
    OUT.mkdir(exist_ok=True)
    (OUT / "evaluate_decisions.json").write_text(json.dumps(results, indent=1, default=str))
    print("\n[ok] results/evaluate_decisions.json")


if __name__ == "__main__":
    main()
