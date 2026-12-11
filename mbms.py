"""
Model Base Management Subsystem (MBMS) -- the course topic.

Implements the three relational organs declared in report Section 3.4:
  * model_catalog      -- the model directory (one row per model, carrying
                         the four-role variable declaration, the parameter
                         schema the registry validates against, the result
                         schema it validates every run's output against,
                         assumptions, limitations, method, version, metrics)
  * run_model()        -- the execution / integration / command processor
                         (single entry point for every caller: UI, experiments,
                         tests -- parameters validated against params_schema,
                         results validated against result_schema, every run
                         logged with its model version and duration)
  * fact_scenario_run  -- the transaction log (parameters + result + headline
                         KPI + model version + duration per execution --
                         the memory of every what-if)
"""

import importlib
import json
import time
from datetime import datetime, timezone

import duckdb

# ----------------------------------------------------------------------
# The model directory (design follows report Table 3.9: the theory fixes the
# directory's duties -- catalog, model definitions, availability & capability
# -- not the fields; this schema is our design, column by column).
# ----------------------------------------------------------------------
# Plain-language account of each model, stored beside the technical text
# (model_catalog.how_it_works / plain_assumptions / plain_limits). The Models
# screen shows these first; `method` / `assumptions` / `limitations` stay as
# the precise reference the report quotes.
PLAIN = {
    "M1": {
        "how": [
            "Looks at how many rooms were sold each night in the past.",
            "Learns two patterns: the overall trend and the weekly rhythm (weekends differ from weekdays).",
            "Projects both forward. It also tries simple rules such as \"same as last week\" and keeps whichever predicted best on past data.",
        ],
        "assumes": [
            "The weekly pattern keeps repeating.",
            "The method is chosen by testing on past data, not assumed.",
        ],
        "limits": "Based on rooms actually sold, so it can undershoot demand on nights that sold out.",
    },
    "M2": {
        "how": [
            "Looks at each night of the stay: how many rooms regular guests are expected to book, and what they usually pay that month.",
            "Counts the regular guests the group would push out on each night, and the money they would have brought.",
            "Gives the lowest rate worth quoting, the biggest discount from the regular rate, and, at the rate the group asks for, the most rooms worth giving.",
        ],
        "assumes": [
            "Groups that book early often end up using fewer rooms; the share they really use is taken from past groups at this hotel.",
            "Rooms the group gives back are sold to regular guests if there is demand.",
        ],
        "limits": "The rate is negotiated by people: the screen gives numbers to negotiate with, not a yes or no. Food, meeting rooms and service costs count only if you enter them.",
    },
    "M3": {
        "how": [
            "Lists the groups asking for rooms in the same week.",
            "Values every night like the group quote does: the regular guests a group would push out, and the rooms groups usually give back.",
            "Picks the groups that together bring the most money for the week, says what the others would need to pay, and what one room is worth each night.",
        ],
        "assumes": [
            "Regular demand and rates come from the same forecast and month averages as the group quote.",
            "A room type can hold at most the most rooms of that type ever sold in one night.",
        ],
        "limits": "One week at a time. No group allowance per night, room-holding contracts or minimum stays: it is a tool to try out next week, not the daily room plan.",
    },
    "M4": {
        "how": [
            "Checks, for the month, how many bookings still on the books a few days before arrival finally came.",
            "Compares what one more booking earns with the cost of moving a guest to another hotel if everyone comes.",
            "Gives the most bookings to take per night, and what that means over the month: extra revenue, nights and guests to move, fees.",
        ],
        "assumes": [
            "Each booking comes or cancels on its own, at the month's usual rate.",
            "Moving a guest costs 1.5 times the room rate: the team's assumption, which you can change.",
        ],
        "limits": "One limit for every night of the month, not per day or room type. Guests staying several nights are counted like one-night guests.",
    },
    "M5": {
        "how": [
            "Starts from the same month last year: its rate, rooms sold and revenue per room.",
            "Assumes fewer rooms sell as the rate rises; how many fewer depends on how much guests watch prices.",
            "Gives the rate needed to reach the target for three kinds of guests, and checks it against the rates and yearly rises the hotel has actually seen.",
        ],
        "assumes": [
            "How much guests react to price is not in the data: the three levels are the team's assumption.",
            "No more rooms can be sold than the hotel has.",
        ],
        "limits": "Ignores the economy and competitor prices, since the data has neither. If the target is out of reach, it says so.",
    },
}

# Model version history: one row per released version, real changes only.
VERSION_HISTORY = [
    ("M1", "1.0", "2026-11-05", "First release: Holt-Winters, same-night-last-week and same-night-last-year forecasts; the backtest winner is used."),
    ("M2", "1.0", "2026-11-05", "First release: accept or reject one group from the first night's forecast; the group uses every room."),
    ("M2", "1.1", "2026-12-11", "Group quote: every night of the stay counted separately; the share of the block groups really use; rooms given back resold; floor rate, maximum discount, decisive night and maximum rooms at the asking rate instead of accept or reject; optional extra spend and service cost; the hotel's winning forecast."),
    ("M3", "1.0", "2026-11-05", "First release: best mix of group offers and regular guests for one week."),
    ("M3", "1.1", "2026-12-12", "Values nights and groups exactly as the group quote does (regular demand with its forecast error, rooms groups really use, rooms given back resold); each group's lowest worthwhile rate given the others; value of one room per night; weeks after today only."),
    ("M4", "1.0", "2026-11-05", "First release: how many bookings to take for one night."),
    ("M4", "1.1", "2026-12-12", "Same limit; optional service cost per room; the month in hotel terms: extra revenue against no overbooking, nights with walked guests, guests walked and walk fees."),
    ("M5", "1.0", "2026-11-05", "First release: the room rate that reaches a revenue target."),
    ("M5", "1.1", "2026-12-12", "Answers for three levels of guest price sensitivity side by side; baseline is the same month last year; checked against the highest rate and yearly rises seen; occupancy capped at 100%; strong price sensitivity reported as not reachable by raising the rate."),
]

CATALOG = [
    {
        "model_id": "M1",
        "name": "Demand Forecasting",
        "purpose": "How many rooms will the hotel sell each night of the coming weeks?",
        "model_group": "predictive",
        "classification": "dynamic; risk; tactical",
        "variables": {
            "decision": "none (a predictive model informs decisions, it makes none)",
            "uncontrollable_random": "y_t = realised nightly rooms sold",
            "uncontrollable_parameter": "alpha,beta,gamma in (0,1) (estimated in fitting); s=7; calendar",
            "intermediate": "L_t level, b_t trend, S_t seasonal index",
            "result": "y_hat_{T+h} per future night; MAE/RMSE/WAPE from backtest",
        },
        "params_schema": {
            "hotel": {"type": "str", "values": ["H1", "H2"], "required": True},
            "horizon": {"type": "int", "min": 1, "max": 120, "default": 28},
            "method": {"type": "str", "values": ["auto", "holt_winters", "snaive7", "yoy_snaive364"],
                       "default": "auto"},
        },
        # the result contract: run_model() rejects any run whose keys are not
        # exactly these -- the frontend's TS types and the report's figures
        # are pinned to this set
        "result_schema": {
            "required": ["model_id", "hotel", "method", "horizon", "forecast",
                         "total_rooms", "headline_kpi", "warnings"],
        },
        "assumptions": {
            "A1": "additive Holt-Winters with weekly (s=7) seasonality",
            "A2": "smoothing constants estimated by minimising SSE in the fitting step",
            "A3": "baselines compete on the same backtest; the winner is used, not assumed",
        },
        "limitations": "forecasts based on realised bookings (conservative: no unconstraining)",
        "method": "statsmodels ExponentialSmoothing (additive trend, additive weekly seasonal) + seasonal-naive baselines",
        "module_path": "models.m1_forecast",
        "version": "1.0",
    },
    {
        "model_id": "M2",
        "name": "Group Quote",
        "purpose": "A group asks for rooms -- what is the lowest rate worth quoting, and how many rooms can it have at the rate it offers?",
        "model_group": "optimisation via analytic formula",
        "classification": "static; risk; tactical",
        "variables": {
            "decision": "the rate to quote (floor) and, at an asking rate, the block size g <= G whose expected net revenue is non-negative",
            "uncontrollable_random": "D_d ~ N(mu_d, sigma^2) transient demand of each night d; the share a of the block the group really uses",
            "uncontrollable_parameter": "p_d transient rate of night d's month; C capacity; G rooms; n nights; extra spend and service cost per room-night",
            "intermediate": "u = G*a rooms used; lost_d = E[min(D_d,C)] - E[min(D_d,C-u)] via normal-loss",
            "result": "floor rate, maximum discount, decisive night, maximum rooms at the asking rate, per-night detail",
        },
        "params_schema": {
            "hotel": {"type": "str", "values": ["H1", "H2"], "required": True},
            "arrival_date": {"type": "date", "required": True},
            "nights": {"type": "int", "min": 1, "max": 30, "required": True},
            "rooms": {"type": "int", "min": 1, "max": 226, "required": True},
            "rate": {"type": "float", "min": 1, "max": 1000, "default": None},
            "extra_spend": {"type": "float", "min": 0, "max": 1000, "default": 0},
            "service_cost": {"type": "float", "min": 0, "max": 1000, "default": 0},
            "pickup_override": {"type": "float", "min": 0.01, "max": 1, "default": None},
            "mu": {"type": "float", "min": 0, "default": None},
            "sigma": {"type": "float", "min": 0.01, "default": None},
            "p_H": {"type": "float", "min": 1, "max": 1000, "default": None},
        },
        "result_schema": {
            "required": ["model_id", "hotel", "arrival_date", "nights", "rooms",
                         "p_L", "p_H", "mu", "sigma", "capacity", "y_star",
                         "floor_rate", "breakeven_rate", "reference_rate",
                         "max_discount_pct", "decisive_night", "quiet_stay",
                         "max_rooms_at_rate", "all_rooms_fit", "delta_revenue",
                         "displaced_rooms", "expected_rooms_used", "pickup_share",
                         "pickup_basis", "extra_spend", "service_cost",
                         "nights_detail", "forecast_method", "transient_share",
                         "month", "month_name", "headline_kpi", "warnings"],
        },
        "assumptions": {
            "A1": "each night's transient demand is normal around the winning M1 forecast, with that method's pooled backtest error",
            "A2": "the group uses the share of its block that past group bookings still on the books that many days ahead finally used (Groups segment, same hotel)",
            "A3": "rooms the group gives back are resold to transient demand as it allows (only the used rooms displace)",
        },
        "limitations": "single property; one request at a time (M3 handles the competing week); no model of the group's acceptance of a rate; ancillary revenue and service cost only when entered",
        "method": "per-night displacement: floor = sum_d p_d (E[min(D_d,C)] - E[min(D_d,C-Ga)]) / (G a n) + cost - extra via the normal-loss function; maximum block by scan of the concave net revenue; Littlewood y* kept for analysts; scipy.stats.norm",
        "module_path": "models.m2_littlewood",
        "version": "1.1",
    },
    {
        "model_id": "M3",
        "name": "Week Allocation",
        "purpose": "Several groups compete for one week of rooms -- which should come first, what would the others need to pay, and what is one room worth each night?",
        "model_group": "optimisation via algorithm",
        "classification": "static; risk; tactical",
        "variables": {
            "decision": "z_g in {0,1}: give group g its rooms",
            "uncontrollable_random": "D_d ~ N(mu_d, sigma^2) individual demand of night d (M2's inputs); the share a_g of each block really used",
            "uncontrollable_parameter": "C capacity; K_t room-type cap; p_d individual rate of night d's month; rate_g, rooms_g, nights_g",
            "intermediate": "used_d = sum u_g z_g; f_d(used_d) = E[min(D_d, C - used_d)] via normal-loss (tangent cuts in the MILP)",
            "result": "groups to put first; each group's lowest worthwhile rate given the others; value of one room per night",
        },
        "params_schema": {
            "hotel": {"type": "str", "values": ["H1", "H2"], "required": True},
            "start_date": {"type": "date", "required": True},
            "end_date": {"type": "date", "required": True},
            "pickup_override": {"type": "float", "min": 0.01, "max": 1, "default": None},
            "offers": {"type": "list", "required": True, "items": {
                # a typo'd offer key would otherwise surface as a KeyError
                # (HTTP 500); validating the item shape here turns it into a
                # plain parameter error (HTTP 422)
                "arrival": {"type": "date", "required": True},
                "nights": {"type": "int", "min": 1, "max": 30, "required": True},
                "rooms": {"type": "int", "min": 1, "required": True},
                "room_type": {"type": "str"},
                "rate": {"type": "float", "min": 1, "required": True},
            }},
        },
        "result_schema": {
            "required": ["model_id", "hotel", "window", "optimal_revenue",
                         "group_revenue", "individual_revenue",
                         "offers", "accepted_ids", "nights_detail", "bid_prices",
                         "capacity", "forecast_method", "headline_kpi", "warnings"],
        },
        "assumptions": {
            "A1": "each night valued as in M2: normal individual demand around the winning forecast, month non-group rate, hotel level",
            "A2": "each group uses the share of its block that past groups booked that far ahead used; rooms given back are resold",
            "A3": "a group's room type is capped by the most rooms of that type sold in one night",
        },
        "limitations": "one week; no group allowance per night, room-holding contracts or minimum stays; room types only cap group blocks (individual demand is hotel level)",
        "method": "MILP (PuLP, CBC): binary group choice, concave expected individual revenue as tangent cuts at every whole room, exact re-valuation; per-group floor = M2 displacement given the other chosen groups; room value = p_d P(D_d > free rooms)",
        "module_path": "models.m3_allocation",
        "version": "1.1",
    },
    {
        "model_id": "M4",
        "name": "Overbooking",
        "purpose": "Given cancellations, how many bookings should we accept for a night?",
        "model_group": "optimisation via analytic formula, verified by simulation",
        "classification": "static; risk; tactical",
        "variables": {
            "decision": "B = booking limit (overbooking level B - C)",
            "uncontrollable_random": "S ~ Binomial(B, p) arrivals",
            "uncontrollable_parameter": "p show-up probability at cut-off h; C capacity; r room revenue; c_w walk cost (1.5x ADR default)",
            "intermediate": "O = min(S,C) occupied; W = (S-C)+ walked",
            "result": "pi(B) expected profit; B*; P(walk >= 1); E[walks]",
        },
        "params_schema": {
            "hotel": {"type": "str", "values": ["H1", "H2"], "required": True},
            "month": {"type": "int", "min": 1, "max": 12, "required": True},
            "year": {"type": "int", "min": 2015, "max": 2030, "default": None},
            "service_cost": {"type": "float", "min": 0, "max": 1000, "default": 0},
            "cutoff": {"type": "int", "min": 1, "max": 30, "default": 7},
            "showup_override": {"type": "float", "min": 0.05, "max": 1.0, "default": None},
            "walk_cost_multiple": {"type": "float", "min": 0.5, "max": 5.0, "default": 1.5},
            "mc_reps": {"type": "int", "min": 1000, "max": 100000, "default": 20000},
            "seed": {"type": "int", "default": 42},
        },
        "result_schema": {
            "required": ["model_id", "hotel", "month", "month_name", "cutoff_days",
                         "service_cost", "month_effect",
                         "showup_probability", "showup_override_used", "on_books",
                         "kept", "capacity", "adr", "walk_cost", "critical_ratio",
                         "B_star", "overbooking_level", "hit_scan_bound",
                         "expected_profit", "p_walk_at_least_one", "expected_walks",
                         "mc", "headline_kpi", "warnings"],
        },
        "assumptions": {
            "A1": "show-up probability estimated at a cut-off h days before arrival, from bookings still on the books",
            "A2": "walk cost is management-set (subjective per the literature); default 1.5x ADR",
            "A3": "S binomial: independent show-ups, common p",
        },
        "limitations": "single night; independence across nights and bookings; binomial is a simplification of the true mixture",
        "method": "newsvendor critical ratio: smallest B with P(S >= C) >= r/(r+c_w) (binary-search inversion on scipy.stats.binom.sf, with a scan-bound flag when no interior optimum exists) + Monte Carlo verification",
        "module_path": "models.m4_overbooking",
        "version": "1.1",
    },
    {
        "model_id": "M5",
        "name": "Pricing by Goal Seeking",
        "purpose": "What nightly ADR is needed to reach the target RevPAR in a given month of the year?",
        "model_group": "what-if by formula",
        "classification": "static; uncertainty; tactical",
        "variables": {
            "decision": "ADR = nightly average daily rate",
            "uncontrollable_random": "e = price elasticity of demand (value genuinely unknown)",
            "uncontrollable_parameter": "occ_0, ADR_0 month-of-year baselines; target RevPAR",
            "intermediate": "occ(ADR) = occ_0 (ADR/ADR_0)^e demand response",
            "result": "RevPAR(ADR) = ADR * occ(ADR); required ADR (goal seeking); tornado",
        },
        "params_schema": {
            "hotel": {"type": "str", "values": ["H1", "H2"], "required": True},
            "month": {"type": "int", "min": 1, "max": 12, "required": True},
            "year": {"type": "int", "min": 2015, "max": 2030, "default": None},
            "elasticity": {"type": "float", "min": -0.99, "max": -0.01, "default": -0.5},
            "target_uplift": {"type": "float", "min": 0.01, "max": 2.0, "default": 0.15},
            # the hotel's own three levels (little, normal, strong); default: the built-in ones
            "sensitivities": {"type": "list", "default": None},
            "baseline": {"type": "str", "values": ["last_year", "pooled"], "default": "last_year"},
        },
        # M5 answers in two shapes (reachable / unreachable): the required set
        # is the intersection, the conditional keys of each shape are optional
        "result_schema": {
            "required": ["model_id", "hotel", "month", "month_name", "elasticity",
                         "baseline", "target_revpar", "target_uplift", "reachable",
                         "baseline_basis", "baseline_year", "scenarios", "reality_check",
                         "headline_kpi", "warnings"],
            "optional": ["required_adr", "adr_increase_pct",
                         "occupancy_at_required_adr", "tornado", "sensitivity",
                         "reason", "message"],
        },
        "assumptions": {
            "A1": "constant-elasticity demand response occ(ADR) = occ_0 (ADR/ADR_0)^e",
            "A2": "elasticity NOT estimable from this data (no independent price variation) -- set by the manager, sensitivity shown by tornado",
            "A3": "goal seeking well posed for -1 < e < 0; e <= -1 means a higher rate lowers RevPAR (reported, not solved)",
            "A4": "answers for three stated sensitivities (-0.3 / -0.5 / -0.8, the team's assumption) side by side; occupancy never above 100%",
            "A5": "baseline = the same month of the most recent year (D16)",
        },
        "limitations": "no macro factors, no competitor pricing (dataset has neither); elasticity assumed",
        "method": "Brent root-finding on RevPAR(ADR) - target; tornado varies each parameter +/- 20%",
        "module_path": "models.m5_pricing",
        "version": "1.1",
    },
]


# ----------------------------------------------------------------------
# Initialisation
# ----------------------------------------------------------------------
def _add_column_if_missing(con: duckdb.DuckDBPyConnection,
                           table: str, column: str, ddl_type: str) -> None:
    """In-place schema migration for the MBMS tables (the same preservation
    policy the warehouse follows: existing rows are never dropped, new columns
    are added; inserts and reads name their columns so column order cannot
    matter)."""
    cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    if column not in cols:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")


def init_mbms(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS model_catalog (
            model_id       VARCHAR PRIMARY KEY,
            name           VARCHAR,
            purpose        VARCHAR,
            model_group    VARCHAR,
            classification VARCHAR,
            variables      VARCHAR,   -- JSON: the four-role declaration
            params_schema  VARCHAR,   -- JSON: what run_model() validates against
            result_schema  VARCHAR,   -- JSON: the keys every run's result must have
            assumptions    VARCHAR,   -- JSON
            limitations    VARCHAR,
            method         VARCHAR,
            module_path    VARCHAR,
            version        VARCHAR,
            metrics        VARCHAR,   -- JSON: evaluation results (updated by experiments)
            created_at     TIMESTAMP
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS fact_scenario_run (
            run_id        BIGINT,
            model_id      VARCHAR,
            scenario_name VARCHAR,
            params        VARCHAR,   -- JSON: the full parameter set
            result        VARCHAR,   -- JSON: structured result
            headline_kpi  DOUBLE,
            run_at        TIMESTAMP,
            model_version VARCHAR,   -- model_catalog.version of the code that ran
            duration_ms   DOUBLE     -- wall-clock duration of the model call
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS model_version_history (
            model_id   VARCHAR,
            version    VARCHAR,
            released   DATE,
            change     VARCHAR,
            PRIMARY KEY (model_id, version)
        )""")
    for row in VERSION_HISTORY:
        con.execute("INSERT OR REPLACE INTO model_version_history VALUES (?,?,?,?)", list(row))
    # migrate an existing warehouse in place (no rebuild required)
    _add_column_if_missing(con, "model_catalog", "result_schema", "VARCHAR")
    for col in ("how_it_works", "plain_assumptions", "plain_limits"):
        _add_column_if_missing(con, "model_catalog", col, "VARCHAR")
    _add_column_if_missing(con, "fact_scenario_run", "model_version", "VARCHAR")
    _add_column_if_missing(con, "fact_scenario_run", "duration_ms", "DOUBLE")
    now = datetime.now(timezone.utc)
    # preserve stored evaluation metrics across re-initialisation: every script
    # calls init_mbms(), and INSERT OR REPLACE would otherwise wipe the winners
    # the backtest stored (M1's auto mode reads them)
    existing = dict(con.execute(
        "SELECT model_id, metrics FROM model_catalog").fetchall())
    for m in CATALOG:
        con.execute(
            """INSERT OR REPLACE INTO model_catalog
               (model_id, name, purpose, model_group, classification, variables,
                params_schema, result_schema, assumptions, limitations, method,
                module_path, version, metrics, created_at,
                how_it_works, plain_assumptions, plain_limits)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [m["model_id"], m["name"], m["purpose"], m["model_group"],
             m["classification"], json.dumps(m["variables"]),
             json.dumps(m["params_schema"]), json.dumps(m["result_schema"]),
             json.dumps(m["assumptions"]),
             m["limitations"], m["method"], m["module_path"], m["version"],
             existing.get(m["model_id"]), now,
             json.dumps(PLAIN[m["model_id"]]["how"]),
             json.dumps(PLAIN[m["model_id"]]["assumes"]),
             PLAIN[m["model_id"]]["limits"]])
    # backfill stable run ids for legacy rows: early inserts used DuckDB's
    # DEFAULT (NULL) for run_id, which surfaced as "#--" in the history UI.
    # Idempotent: only touches NULL rows, continuing from the current maximum.
    con.execute("""
        UPDATE fact_scenario_run SET run_id = t.new_id FROM (
            SELECT rowid AS rid,
                   (SELECT COALESCE(MAX(run_id), 0) FROM fact_scenario_run)
                   + ROW_NUMBER() OVER (ORDER BY run_at, rowid) AS new_id
            FROM fact_scenario_run WHERE run_id IS NULL
        ) t
        WHERE fact_scenario_run.rowid = t.rid""")

    # Older schema versions inserted DEFAULT into run_id, which DuckDB resolves
    # to NULL for a column without a default -- backfill those rows so the run
    # history stays ordered and addressable.
    backfill_run_ids(con)


def backfill_run_ids(con: duckdb.DuckDBPyConnection) -> int:
    """Give every logged run a usable id (old schema left run_id NULL)."""
    n_null = con.execute(
        "SELECT COUNT(*) FROM fact_scenario_run WHERE run_id IS NULL").fetchone()[0]
    if not n_null:
        return 0
    con.execute("""
        UPDATE fact_scenario_run
        SET run_id = t.new_id
        FROM (
            SELECT rowid AS rid,
                   COALESCE((SELECT MAX(run_id) FROM fact_scenario_run), 0)
                   + ROW_NUMBER() OVER (ORDER BY run_at NULLS FIRST, model_id) AS new_id
            FROM fact_scenario_run
            WHERE run_id IS NULL) t
        WHERE fact_scenario_run.rowid = t.rid""")
    return int(n_null)


# ----------------------------------------------------------------------
# run_model: the execution, integration, and command processor
# ----------------------------------------------------------------------
def _validate_value(model: dict, key: str, spec: dict, val) -> None:
    """Validate one parameter value against its catalog spec."""
    t = spec["type"]
    if t == "str":
        if not isinstance(val, str):
            raise ValueError(f"[{model['model_id']}] {key} must be a string")
        if "values" in spec and val not in spec["values"]:
            raise ValueError(f"[{model['model_id']}] {key}={val!r} not in {spec['values']}")
    elif t == "date":
        if not isinstance(val, str):
            raise ValueError(f"[{model['model_id']}] {key} must be an ISO date string (YYYY-MM-DD)")
        try:
            datetime.strptime(val, "%Y-%m-%d")
        except ValueError:
            raise ValueError(
                f"[{model['model_id']}] {key}={val!r} is not a valid ISO date (YYYY-MM-DD)")
    elif t in ("int", "float"):
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError(f"[{model['model_id']}] {key} must be numeric")
        if t == "int" and not float(val).is_integer():
            # e.g. horizon=2.5 used to be silently truncated to 2
            raise ValueError(f"[{model['model_id']}] {key} must be a whole number, got {val}")
        if "min" in spec and val < spec["min"]:
            raise ValueError(f"[{model['model_id']}] {key}={val} < min {spec['min']}")
        if "max" in spec and val > spec["max"]:
            raise ValueError(f"[{model['model_id']}] {key}={val} > max {spec['max']}")
    elif t == "list":
        if not isinstance(val, list):
            raise ValueError(f"[{model['model_id']}] {key} must be a list")
        items_spec = spec.get("items")
        if not items_spec:
            return
        for i, item in enumerate(val):
            if not isinstance(item, dict):
                raise ValueError(f"[{model['model_id']}] {key}[{i}] must be an object")
            for sub_key, sub_spec in items_spec.items():
                if sub_spec.get("required") and item.get(sub_key) is None:
                    raise ValueError(
                        f"[{model['model_id']}] {key}[{i}] is missing required field: {sub_key}")
            for sub_key in item:
                if sub_key not in items_spec:
                    raise ValueError(
                        f"[{model['model_id']}] {key}[{i}] has unknown field: {sub_key}")
            for sub_key, sub_spec in items_spec.items():
                sub_val = item.get(sub_key)
                if sub_val is not None:
                    _validate_value(model, f"{key}[{i}].{sub_key}", sub_spec, sub_val)


def _validate(model: dict, params: dict) -> None:
    schema = model["params_schema"]
    for key, spec in schema.items():
        if spec.get("required") and (params.get(key) is None):
            raise ValueError(f"[{model['model_id']}] missing required parameter: {key}")
    for key, val in params.items():
        if key not in schema:
            raise ValueError(f"[{model['model_id']}] unknown parameter: {key}")
        if val is None:
            continue
        _validate_value(model, key, schema[key], val)


def _validate_result(model_id: str, result_schema: dict, result: dict) -> None:
    """The result contract: every declared key present, no undeclared keys.
    A model that renames or drops a field the interface reads fails here,
    loudly, instead of rendering as undefined downstream."""
    required = result_schema["required"]
    optional = result_schema.get("optional", [])
    allowed = set(required) | set(optional)
    missing = [k for k in required if k not in result]
    if missing:
        raise ValueError(
            f"[{model_id}] result contract violation: missing keys {missing}")
    unknown = sorted(k for k in result if k not in allowed)
    if unknown:
        raise ValueError(
            f"[{model_id}] result contract violation: undeclared keys {unknown} "
            f"(add them to model_catalog.result_schema or remove them)")


def run_model(con: duckdb.DuckDBPyConnection, model_id: str, params: dict,
              scenario_name: str | None = None,
              trace: list | None = None) -> dict:
    """The single entry point every caller goes through (UI, experiments, tests).

    If `trace` is a list, each stage appends {step, status, detail, ms}; a stage
    that fails appends status "failed" before the error propagates (used by the
    Models page to show how the MBMS works)."""
    def mark(step, status, detail, t_start, **data):
        if trace is not None:
            trace.append({"step": step, "status": status, "detail": detail,
                          "ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                          "data": data})

    t = time.perf_counter()
    row = con.execute(
        """SELECT module_path, params_schema, result_schema, version
           FROM model_catalog WHERE model_id = ?""", [model_id]).fetchone()
    if row is None:
        mark("registry", "failed", f"{model_id} is not in the catalog", t)
        raise ValueError(f"unknown model: {model_id} (not in model_catalog)")
    module_path, schema_json, result_schema_json, version = row
    mark("registry", "ok", f"found {model_id} v{version} -> {module_path}", t,
         version=version, module=module_path)

    t = time.perf_counter()
    schema = json.loads(schema_json)
    try:
        _validate({"model_id": model_id, "params_schema": schema}, params)
    except ValueError as e:
        mark("check inputs", "failed", str(e), t)
        raise
    mark("check inputs", "ok",
         f"{len(params)} of {len(schema)} declared parameters valid", t,
         given=sorted(params), declared=len(schema))

    module = importlib.import_module(module_path)
    t0 = time.perf_counter()
    result = module.run(con, params)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    mark("run model", "ok", f"{module_path}.run()", t0)

    t = time.perf_counter()
    result_schema = json.loads(result_schema_json)
    try:
        _validate_result(model_id, result_schema, result)
    except ValueError as e:
        mark("check result", "failed", str(e), t)
        raise
    mark("check result", "ok",
         f"{len(result)} keys, all declared in the result contract", t,
         keys=len(result), allowed=len(set(result_schema["required"])
                                       | set(result_schema.get("optional", []))))

    t = time.perf_counter()
    headline = result.get("headline_kpi")
    # stable pseudo-id: DuckDB has no identity column and DEFAULT would be
    # NULL, so the id is generated at insert as max+1 (single-writer registry;
    # the history UI shows it directly)
    run_id = con.execute(
        "SELECT COALESCE(MAX(run_id), 0) + 1 FROM fact_scenario_run").fetchone()[0]
    con.execute(
        """INSERT INTO fact_scenario_run
           (run_id, model_id, scenario_name, params, result, headline_kpi,
            run_at, model_version, duration_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [run_id, model_id, scenario_name, json.dumps(params, default=str),
         json.dumps(result, default=str), headline, datetime.now(timezone.utc).replace(tzinfo=None),
         version, duration_ms])
    mark("log the run", "ok", f"saved as run #{run_id} in fact_scenario_run", t,
         run_id=int(run_id))
    return result


def load_params(con: duckdb.DuckDBPyConnection, model_id: str, params: dict) -> dict:
    """Fill in the catalog's declared defaults for omitted parameters."""
    schema = json.loads(con.execute(
        "SELECT params_schema FROM model_catalog WHERE model_id = ?",
        [model_id]).fetchone()[0])
    out = dict(params)
    for key, spec in schema.items():
        if key not in out or out[key] is None:
            if "default" in spec and spec["default"] is not None:
                out[key] = spec["default"]
    return out
