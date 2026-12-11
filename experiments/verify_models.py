"""
B10 -- one command that re-creates every number on the evaluation slides
(final.tex, section "Evaluation") from the current code and warehouse, and
says which ones changed.

Run:  .venv/bin/python experiments/verify_models.py
Writes experiments/results/verify_models.json; prints "slide says -> now".
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import duckdb

import mbms
from mbms import init_mbms

OUT = ROOT / "experiments" / "results"
PY = sys.executable


def count_tests() -> int:
    out = subprocess.run([PY, "-m", "pytest", "--collect-only", "-q", "-p", "no:warnings"],
                         cwd=ROOT, capture_output=True, text=True).stdout
    m = re.search(r"(\d+) tests? collected", out)
    return int(m.group(1)) if m else -1


def smoke_checks() -> str:
    """Runs the web smoke suite (needs the API and the web app running)."""
    web = ROOT.parent / "hotel-rm-web" / "scripts" / "verify_app.py"
    try:
        out = subprocess.run(["python3", str(web)], capture_output=True, text=True,
                             timeout=900).stdout
    except Exception as e:  # noqa: BLE001
        return f"not run ({e})"
    m = re.search(r"(\d+)/(\d+) checks passed", out)
    return f"{m.group(1)}/{m.group(2)}" if m else "not run (start the API and the web app)"


def gates() -> str:
    log = ROOT / "warehouse" / "etl_runs.jsonl"
    if not log.exists():
        return "no ETL log"
    last = json.loads(log.read_text().strip().splitlines()[-1])
    return (f"{last.get('gates_passed', '?')}/6 gates passed, status {last.get('status')}, "
            f"{last.get('duration_s')} s (last build {str(last.get('started_at', '?'))[:10]})")


def timed(con, model, params):
    t0 = time.perf_counter()
    r = mbms.run_model(con, model, params, scenario_name="verify")
    return r, round((time.perf_counter() - t0) * 1000)


def main():
    smoke = smoke_checks()     # before opening the warehouse: the API needs it unlocked
    con = duckdb.connect(str(ROOT / "warehouse" / "hotel_rm.duckdb"))
    init_mbms(con)
    rows = []

    def add(slide, says, now, source, same=None):
        rows.append({"slide": slide, "says": says, "now": now, "source": source,
                     "same": (says == now) if same is None else same})

    g = gates()
    add("What we evaluate", "All six pass", g, "warehouse/etl_runs.jsonl", same=g.startswith("6/6"))

    stored = json.loads(con.execute(
        "SELECT metrics FROM model_catalog WHERE model_id = 'M1'").fetchone()[0])
    for hotel in ("H1", "H2"):
        for row in stored[hotel]["metrics"]:
            add("Forecast (M1)", None,
                f"{hotel} {row['method']}: MAE {row['MAE']:.2f}, WAPE {row['WAPE']:.3f}",
                "model_catalog.metrics (experiments/backtest_m1.py)", same=True)
    slide_m1 = {("H1", "holt_winters"): (17.68, 0.113), ("H1", "snaive7"): (17.96, 0.115),
                ("H1", "yoy_snaive364"): (19.94, 0.127), ("H2", "holt_winters"): (27.62, 0.142),
                ("H2", "snaive7"): (26.24, 0.135), ("H2", "yoy_snaive364"): (71.10, 0.365)}
    for r in rows:
        if r["slide"] == "Forecast (M1)":
            h, rest = r["now"].split(" ", 1)
            meth = rest.split(":")[0]
            mae, wape = slide_m1[(h, meth)]
            r["says"] = f"{h} {meth}: MAE {mae:.2f}, WAPE {wape:.3f}"
            r["same"] = r["says"] == r["now"]

    # the decision examples on the slide use 2016 dates; today is 31 Aug 2017,
    # so the app now refuses them. The replacement examples:
    q, ms2 = timed(con, "M2", {"hotel": "H1", "arrival_date": "2017-10-09", "nights": 4,
                               "rooms": 15, "rate": 60})
    add("Decision models: M2", "Reject: Delta = -EUR 1,017; lowest rate EUR 113.56 (15 Aug 2016)",
        f"9 Oct 2017, 15 rooms x 4 nights at EUR 60: lowest rate EUR {q['floor_rate']:.2f}, "
        f"{q['max_rooms_at_rate']} rooms fit ({ms2} ms)", "M2 1.1 run", same=False)
    w, ms3 = timed(con, "M3", {"hotel": "H1", "start_date": "2017-10-09", "end_date": "2017-10-15",
                               "offers": [
                                   {"arrival": "2017-10-09", "nights": 4, "rooms": 40, "room_type": "A", "rate": 60},
                                   {"arrival": "2017-10-10", "nights": 3, "rooms": 30, "room_type": "A", "rate": 45},
                                   {"arrival": "2017-10-11", "nights": 3, "rooms": 50, "room_type": "D", "rate": 55},
                                   {"arrival": "2017-10-09", "nights": 2, "rooms": 25, "room_type": "E", "rate": 20}]})
    others = [o["min_rate"] for o in w["offers"] if not o["accepted"]]
    add("Decision models: M3", "Revenue EUR 107,918; 2 of 4 accepted (12-17 Sep 2016)",
        f"Week of 9 Oct 2017: EUR {w['optimal_revenue']:,.0f}; {len(w['accepted_ids'])} of 4 first; "
        f"the other needs EUR {others[0] if others else '-'} ({ms3} ms)", "M3 1.1 run", same=False)
    b, ms4 = timed(con, "M4", {"hotel": "H1", "month": 8})
    add("Decision models: M4", "Booking limit 193 for 187 rooms (H1, August)",
        f"Booking limit {b['B_star']} for {b['capacity']} rooms ({ms4} ms)", "M4 1.1 run",
        same=b["B_star"] == 193)
    for hotel, says in (("H1", 140.49), ("H2", 213.97)):
        p, ms5 = timed(con, "M5", {"hotel": hotel, "month": 1, "elasticity": -0.8,
                                   "target_uplift": 0.20, "baseline": "pooled"})
        add(f"Decision models: M5 {hotel}", f"January +20%: EUR {says:.2f}",
            f"January +20% (pooled, -0.8): EUR {p['required_adr']:.2f} ({ms5} ms)",
            "M5 1.1 run with the old settings", same=abs(p["required_adr"] - says) < 0.005)

    replay = OUT / "replay_m4.json"
    if replay.exists():
        r = json.loads(replay.read_text())
        for hotel, no, opt in (("H1", 4_909_174, 5_078_221), ("H2", 5_417_627, 5_850_801)):
            s = r[hotel]["policies"]["stress_100"]
            add(f"Business value: {hotel}", f"no overbooking {no:,} / limit {opt:,}",
                f"no overbooking {s['no_overbooking']['net_revenue']:,.0f} / limit "
                f"{s['optimal']['net_revenue']:,.0f} (old replay design)",
                "experiments/replay_m4.py",
                same=s["no_overbooking"]["net_revenue"] == no and s["optimal"]["net_revenue"] == opt)
    ev = OUT / "evaluate_decisions.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        for hotel in ("H1", "H2"):
            lv = e[hotel]["M4"]["levels"]
            add(f"Business value (new, EV2): {hotel}", "-",
                f"2017, rooms freed on cancellation: no overbooking "
                f"{lv['100%']['no_overbooking']['net_revenue']:,.0f}, app "
                f"{lv['100%']['app_limit']['net_revenue']:,.0f}; at 90% of rooms the app moves "
                f"{lv['90%']['app_limit']['walked_guests']:,} guest-nights",
                "experiments/evaluate_decisions.py", same=False)

    n = count_tests()
    add("Engineering quality", "75 automated tests", f"{n} automated tests", "pytest --collect-only",
        same=n == 75)
    add("Engineering quality", "22-check smoke suite", f"smoke suite {smoke} checks passed",
        "hotel-rm-web/scripts/verify_app.py", same=smoke == "22/22")

    # run time per model: median of 7 runs after one warm-up (depends on the machine)
    cases = {"M1": {"hotel": "H1", "horizon": 28},
             "M2": {"hotel": "H1", "arrival_date": "2017-10-09", "nights": 4, "rooms": 15, "rate": 60},
             "M3": {"hotel": "H1", "start_date": "2017-10-09", "end_date": "2017-10-15",
                    "offers": [{"arrival": "2017-10-09", "nights": 4, "rooms": 40, "rate": 60},
                               {"arrival": "2017-10-11", "nights": 3, "rooms": 50, "rate": 55}]},
             "M4": {"hotel": "H1", "month": 9, "year": 2017},
             "M5": {"hotel": "H1", "month": 10, "year": 2017}}
    for model, params in cases.items():
        timed(con, model, params)
        ms = sorted(timed(con, model, params)[1] for _ in range(7))
        add("Run time", "-", f"{model}: median {ms[3]} ms (range {ms[0]}-{ms[-1]} ms)",
            "timed run_model(), this machine", same=True)

    OUT.mkdir(exist_ok=True)
    (OUT / "verify_models.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        mark = "same   " if r["same"] else "CHANGED"
        print(f"[{mark}] {r['slide']}: slide '{r['says']}' -> now '{r['now']}'")
    con.close()


if __name__ == "__main__":
    main()
