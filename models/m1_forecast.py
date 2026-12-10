"""
M1 -- demand forecasting (dynamic, risk; predictive model).

Holt-Winters exponential smoothing with additive trend and weekly seasonality
(s = 7), competing against two seasonal-naive baselines on the same rolling
backtest. All methods forecast the same dense nightly rooms-sold series read
from fact_daily_occupancy.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

HOTEL_KEY = {"H1": 1, "H2": 2}


DATA_END = 20170831  # canonical analysis window (paper arrival dates end 2017-08-31)


def read_series(con, hotel: str) -> pd.Series:
    """Dense nightly rooms-sold series (kept bookings) for one hotel,
    within the canonical analysis window, from the shared warehouse view."""
    df = con.execute("""
        SELECT v.DateKey, v.RoomsSold AS rooms
        FROM v_daily_hotel v JOIN dim_hotel h USING (HotelKey)
        WHERE h.HotelCode = ? AND v.DateKey <= ?
        ORDER BY v.DateKey""",
        [hotel, DATA_END]).fetch_df()
    idx = pd.to_datetime(df["DateKey"].astype(str), format="%Y%m%d")
    return pd.Series(df["rooms"].to_numpy(dtype=float), index=idx)


def forecast_hw(train: pd.Series, horizon: int) -> np.ndarray:
    fit = ExponentialSmoothing(
        train.to_numpy(), trend="add", seasonal="add", seasonal_periods=7).fit(optimized=True)
    return np.asarray(fit.forecast(horizon))


def forecast_snaive7(train: pd.Series, horizon: int) -> np.ndarray:
    last7 = train.iloc[-7:].to_numpy()
    reps = int(np.ceil(horizon / 7))
    return np.tile(last7, reps)[:horizon]


def forecast_yoy(train: pd.Series, horizon: int) -> np.ndarray:
    """Same weekday one year (364 days) ago, scaled by recent growth."""
    n = len(train)
    out = np.empty(horizon)
    recent = train.iloc[-28:].mean()
    prev = train.iloc[-28 - 364: -364].mean() if n >= 392 else train.iloc[:28].mean()
    growth = recent / prev if prev > 0 else 1.0
    for h in range(horizon):
        lag = n + h - 364
        out[h] = (train.iloc[lag] if lag >= 0 else train.iloc[0]) * growth
    return out


METHODS = {
    "holt_winters": forecast_hw,
    "snaive7": forecast_snaive7,
    "yoy_snaive364": forecast_yoy,
}


def run(con, params: dict) -> dict:
    hotel = params["hotel"]
    horizon = int(params.get("horizon") or 28)
    method = params.get("method") or "auto"
    series = read_series(con, hotel)

    warnings: list[str] = []
    # 'auto' = the method that won the last full backtest for this hotel
    if method == "auto":
        method, warning = best_method(con, hotel)
        if warning:
            warnings.append(warning)
    fc = METHODS[method](series, horizon)
    future = pd.date_range(series.index[-1] + pd.offsets.Day(1), periods=horizon)

    return {
        "model_id": "M1",
        "hotel": hotel,
        "method": method,
        "horizon": horizon,
        "forecast": [
            {"date": d.strftime("%Y-%m-%d"), "rooms": float(round(v, 1))}
            for d, v in zip(future, fc)],
        "total_rooms": float(round(fc.sum(), 0)),
        "headline_kpi": float(round(fc.sum(), 0)),
        "warnings": warnings,
    }


def best_method(con, hotel: str) -> tuple[str, str | None]:
    """Cached winner from the rolling backtest (falls back to Holt-Winters).

    Returns (method, warning): the warning is set whenever the fallback was
    used (no stored backtest for this hotel), so 'auto' never silently
    degrades -- the run reports it in result.warnings."""
    try:
        import json as _json
        metrics = con.execute(
            "SELECT metrics FROM model_catalog WHERE model_id = 'M1'").fetchone()[0]
        if metrics:
            m = _json.loads(metrics)
            if hotel in m and "winner" in m[hotel]:
                return m[hotel]["winner"], None
            return "holt_winters", (
                f"no stored backtest winner for {hotel} -- defaulted to "
                f"Holt-Winters (run experiments/backtest_m1.py to store one)")
    except Exception:
        pass
    return "holt_winters", (
        "no stored backtest winner for "
        f"{hotel} -- defaulted to Holt-Winters "
        "(run experiments/backtest_m1.py to store one)")


FALLBACK_SIGMA = 26.0   # rooms; used only when no backtest is stored (warned)


def winning_forecaster(con, hotel: str) -> dict:
    """The forecasting method every downstream model must use for this hotel:
    the stored backtest winner, with the pooled error of THAT method.

    Returns {"method", "forecast" (callable train, horizon -> array),
    "sigma", "source" ("backtest" | "fallback"), "warning" (str | None)}.
    One method end to end: the Forecast screen, M2 and M3 agree (D8)."""
    method, warning = best_method(con, hotel)
    sigma, source = None, "backtest"
    try:
        import json as _json
        raw = con.execute(
            "SELECT metrics FROM model_catalog WHERE model_id = 'M1'").fetchone()
        stored = _json.loads(raw[0]) if raw and raw[0] else {}
        row = next((r for r in stored.get(hotel, {}).get("metrics", [])
                    if r["method"] == method), None)
        if row:
            sigma = float(row["sigma_pooled"])
    except Exception:
        pass
    if sigma is None:
        sigma, source = FALLBACK_SIGMA, "fallback"
        warning = warning or (
            f"no stored forecast error for {hotel} -- used {FALLBACK_SIGMA:.0f} rooms "
            "(run experiments/backtest_m1.py to store one)")
    return {"method": method, "forecast": METHODS[method], "sigma": sigma,
            "source": source, "warning": warning}


def backtest(con, hotel: str, horizon: int = 28, n_cutoffs: int = 12,
             methods: tuple[str, ...] | None = None) -> dict:
    """Rolling monthly cut-offs: at each, train on data up to the cut-off,
    forecast the next `horizon` days, score against the realised demand.

    `methods` defaults to every entry of METHODS, so a newly registered
    forecasting method enters the backtest without touching this function.
    """
    methods = methods or tuple(METHODS)
    series = read_series(con, hotel)
    cutoffs = pd.date_range(series.index[-1] - pd.offsets.Day(horizon * n_cutoffs + 30),
                            series.index[-1] - pd.offsets.Day(horizon), freq="30D")[-n_cutoffs:]
    cutoffs = [c for c in cutoffs if len(series[:c]) >= 400]

    rows = []
    for method in methods:
        errs = []
        for c in cutoffs:
            train, test = series[:c], series[c + pd.offsets.Day(1): c + pd.offsets.Day(horizon)]
            if len(test) < horizon:
                continue
            fc = METHODS[method](train, horizon)
            e = fc - test.to_numpy()
            for lead, (err, act) in enumerate(zip(e, test.to_numpy()), start=1):
                errs.append({"lead": lead, "err": err, "actual": act})
        df = pd.DataFrame(errs)
        ae = df["err"].abs()
        rows.append({
            "method": method,
            "MAE": float(round(ae.mean(), 2)),
            "RMSE": float(round(np.sqrt((df["err"] ** 2).mean()), 2)),
            "WAPE": float(round(ae.sum() / df["actual"].abs().sum(), 4)),
            "sigma_pooled": float(round(df["err"].std(), 2)),
        })
    winner = min(rows, key=lambda r: r["WAPE"])["method"]
    return {"hotel": hotel, "n_cutoffs": len(cutoffs), "metrics": rows, "winner": winner}
