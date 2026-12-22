"""Leakage-safe, named features for next-market-day NSW demand.

The same function accepts the two objects supplied to Forecaster.predict and
the historical inputs produced by harness.dayahead.make_inputs.
"""

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

from harness import dayahead as da


FEATURE_NAMES = (
    "nsw_demand_d_same_period",
    "nsw_demand_d_minus_1_same_period",
    "nsw_demand_d_minus_6_same_period",
    "nsw_demand_same_period_mean_7d",
    "nsw_demand_same_period_mean_28d",
    "nsw_demand_d_mean",
    "nsw_demand_d_max",
    "nsw_demand_d_last_period",
    "target_halfhour",
    "day_of_week",
    "is_weekend",
    "halfhour_sin",
    "halfhour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_nsw_public_holiday",
    *da.WEATHER_COLS,
    "syd_temp_squared",
    "syd_cooling_degrees_25",
    "syd_heating_degrees_18",
    "syd_temp_t_minus_d_same_period",
    "vic_demand_d_same_period",
    "qld_demand_d_same_period",
)


def _period(index: pd.DatetimeIndex) -> np.ndarray:
    """Zero-based interval number, using the interval start in AEST."""
    starts = index - pd.Timedelta("30min")
    return np.asarray(starts.hour * 2 + starts.minute // 30, dtype=int)


@lru_cache(maxsize=None)
def _nsw_holidays(year: int):
    return holidays.country_holidays("AU", subdiv="NSW", years=[year])


def build_demand_features(
    history: pd.DataFrame, weather_next: pd.DataFrame
) -> pd.DataFrame:
    """Return 48 features rows for target market day T, using market data before T.

    D is T-1. Missing early lags fall back to D at the same period, while
    rolling means use only the complete historical days currently available.
    """
    if len(weather_next) != da.N_PERIODS or not weather_next.index.is_unique:
        raise ValueError("weather_next must have 48 unique half-hourly rows")
    target_days = da.market_day(weather_next.index)
    target_day = target_days[0]
    if not np.all(target_days == target_day):
        raise ValueError("weather_next must contain one market day")
    periods = _period(weather_next.index)
    if not np.array_equal(periods, np.arange(da.N_PERIODS)):
        raise ValueError("weather_next must be ordered from half-hour 0 to 47")

    day_d = target_day - pd.Timedelta(days=1)
    history_days = da.market_day(history.index)
    recent = history.loc[
        (history_days < target_day)
        & (history_days >= target_day - pd.Timedelta(days=28))
    ].copy()
    recent_days = da.market_day(recent.index)
    recent["_market_day"] = recent_days
    recent["_period"] = _period(recent.index)
    d = recent.loc[recent["_market_day"] == day_d].set_index("_period").sort_index()
    if not np.array_equal(d.index.to_numpy(), np.arange(da.N_PERIODS)):
        raise ValueError("a complete day D is required")

    demand = recent.pivot(index="_market_day", columns="_period", values="nsw_demand")
    demand = demand.reindex(columns=range(da.N_PERIODS))
    # The released CSV has complete days. If an incomplete day is supplied,
    # omit it from rolling means rather than introducing partial-day leakage.
    demand = demand.dropna(axis=0)
    d_demand = d.loc[periods, "nsw_demand"].to_numpy(dtype=float)

    def lag(days_back: int) -> np.ndarray:
        source_day = target_day - pd.Timedelta(days=days_back)
        if source_day in demand.index:
            return demand.loc[source_day, periods].to_numpy(dtype=float)
        return d_demand.copy()

    def trailing_mean(days_back: int) -> np.ndarray:
        lower = target_day - pd.Timedelta(days=days_back)
        available = demand.loc[(demand.index >= lower) & (demand.index < target_day)]
        return available.loc[:, periods].mean(axis=0).to_numpy(dtype=float)

    x = pd.DataFrame(index=weather_next.index)
    x["nsw_demand_d_same_period"] = d_demand
    x["nsw_demand_d_minus_1_same_period"] = lag(2)
    x["nsw_demand_d_minus_6_same_period"] = lag(7)
    x["nsw_demand_same_period_mean_7d"] = trailing_mean(7)
    x["nsw_demand_same_period_mean_28d"] = trailing_mean(28)
    x["nsw_demand_d_mean"] = float(d["nsw_demand"].mean())
    x["nsw_demand_d_max"] = float(d["nsw_demand"].max())
    x["nsw_demand_d_last_period"] = float(d.loc[47, "nsw_demand"])
    x["target_halfhour"] = periods
    x["day_of_week"] = target_day.day_of_week
    x["is_weekend"] = int(target_day.day_of_week >= 5)
    x["halfhour_sin"] = np.sin(2 * np.pi * periods / da.N_PERIODS)
    x["halfhour_cos"] = np.cos(2 * np.pi * periods / da.N_PERIODS)
    angle = 2 * np.pi * (target_day.day_of_year - 1) / (366 if target_day.is_leap_year else 365)
    x["day_of_year_sin"] = np.sin(angle)
    x["day_of_year_cos"] = np.cos(angle)
    x["is_nsw_public_holiday"] = int(target_day.to_pydatetime() in _nsw_holidays(target_day.year))

    for name in da.WEATHER_COLS:
        x[name] = weather_next[name].to_numpy(dtype=float)
    temp = x["syd_temp"].to_numpy(dtype=float)
    x["syd_temp_squared"] = temp**2
    x["syd_cooling_degrees_25"] = np.maximum(temp - 25.0, 0.0)
    x["syd_heating_degrees_18"] = np.maximum(18.0 - temp, 0.0)
    x["syd_temp_t_minus_d_same_period"] = temp - d.loc[periods, "syd_temp"].to_numpy(dtype=float)
    x["vic_demand_d_same_period"] = d.loc[periods, "vic_demand"].to_numpy(dtype=float)
    x["qld_demand_d_same_period"] = d.loc[periods, "qld_demand"].to_numpy(dtype=float)
    return x.loc[:, FEATURE_NAMES]
