"""Boundary, leakage and feature-path tests for day-ahead demand."""

import unittest

import numpy as np
import pandas as pd

from harness import dayahead as da
from src.demand_features import FEATURE_NAMES, build_demand_features
from src.stage1_demand import make_day_example


def synthetic_data(days=35):
    index = pd.date_range("2010-01-01 00:30", periods=days * 48, freq="30min")
    market_days = da.market_day(index)
    ordinal = np.asarray((market_days - market_days[0]).days, dtype=float)
    period = np.asarray((index - pd.Timedelta("30min")).hour * 2
                        + (index - pd.Timedelta("30min")).minute // 30, dtype=float)
    df = pd.DataFrame(index=index)
    df["nsw_demand"] = 7000.0 + 11.0 * ordinal + period
    df["nsw_price"] = 40.0 + period / 10.0
    df["vic_demand"] = 5000.0 + 7.0 * ordinal + period
    df["vic_price"] = 35.0 + period / 10.0
    df["qld_demand"] = 5500.0 + 8.0 * ordinal + period
    df["qld_price"] = 38.0 + period / 10.0
    for j, name in enumerate(da.WEATHER_COLS):
        df[name] = 15.0 + j + ordinal / 10.0 + period / 48.0
    return df


class DemandLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic_data()

    def test_midnight_belongs_to_day_d(self):
        target = pd.Timestamp("2010-01-03")
        history, weather = da.make_inputs(self.df, target)
        self.assertEqual(history.index.max(), target)
        self.assertEqual(da.market_day(pd.DatetimeIndex([target]))[0], target - pd.Timedelta(days=1))
        self.assertEqual(weather.index.min(), target + pd.Timedelta(minutes=30))
        x = build_demand_features(history, weather)
        self.assertEqual(x.iloc[-1]["target_halfhour"], 47)
        self.assertEqual(x.iloc[-1]["nsw_demand_d_last_period"], self.df.loc[target, "nsw_demand"])

    def test_target_market_mutation_does_not_change_features(self):
        target = pd.Timestamp("2010-01-30")
        history, weather = da.make_inputs(self.df, target)
        original = build_demand_features(history, weather)
        changed = self.df.copy()
        on_target = da.market_day(changed.index) == target
        changed.loc[on_target, da.MARKET_COLS] += 100000.0
        changed_history, changed_weather = da.make_inputs(changed, target)
        pd.testing.assert_frame_equal(original, build_demand_features(changed_history, changed_weather))
        # The feature function also rejects future market rows if a caller
        # inadvertently passes the full table instead of official history.
        pd.testing.assert_frame_equal(original, build_demand_features(changed, changed_weather))

    def test_training_and_prediction_features_match(self):
        target = pd.Timestamp("2010-01-30")
        training_x, truth, _, _ = make_day_example(self.df, target)
        history, weather = da.make_inputs(self.df, target)
        prediction_x = build_demand_features(history, weather)
        pd.testing.assert_frame_equal(training_x, prediction_x)
        self.assertEqual(tuple(training_x.columns), FEATURE_NAMES)
        pd.testing.assert_series_equal(truth, da.targets(self.df, target)["nsw_demand_mw"])

    def test_early_days_use_available_history(self):
        target = pd.Timestamp("2010-01-02")
        history, weather = da.make_inputs(self.df, target)
        x = build_demand_features(history, weather)
        self.assertEqual(len(x), 48)
        for name in (
            "nsw_demand_d_minus_1_same_period",
            "nsw_demand_d_minus_6_same_period",
            "nsw_demand_same_period_mean_7d",
            "nsw_demand_same_period_mean_28d",
        ):
            np.testing.assert_allclose(x[name], x["nsw_demand_d_same_period"])
        self.assertTrue(np.isfinite(x.to_numpy()).all())

    def test_lags_and_rolling_window_use_the_named_market_days(self):
        target = pd.Timestamp("2010-01-30")
        history, weather = da.make_inputs(self.df, target)
        first = build_demand_features(history, weather).iloc[0]
        self.assertEqual(first["nsw_demand_d_same_period"], 7000 + 11 * 28)
        self.assertEqual(first["nsw_demand_d_minus_1_same_period"], 7000 + 11 * 27)
        self.assertEqual(first["nsw_demand_d_minus_6_same_period"], 7000 + 11 * 22)
        self.assertAlmostEqual(first["nsw_demand_same_period_mean_7d"], 7000 + 11 * 25)
        self.assertAlmostEqual(first["nsw_demand_same_period_mean_28d"], 7000 + 11 * 14.5)


if __name__ == "__main__":
    unittest.main()
