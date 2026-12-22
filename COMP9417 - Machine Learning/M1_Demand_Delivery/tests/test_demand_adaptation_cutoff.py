"""Check the historical training boundary used by scheduled demand retraining."""

import unittest

import pandas as pd

from src.evaluate_demand_adaptation import RETRAIN_DATES, training_mask


class DemandAdaptationCutoffTests(unittest.TestCase):
    def test_effective_day_is_never_a_training_target(self):
        days = pd.date_range("2010-01-02", "2017-01-02", freq="D")
        effective = RETRAIN_DATES[0]
        for years in (None, 2, 4, 6):
            selected = days[training_mask(days, effective, years)]
            self.assertEqual(selected.max(), pd.Timestamp("2016-12-31"))
            self.assertTrue((selected < effective).all())

    def test_recent_window_starts_on_fixed_calendar_date(self):
        days = pd.date_range("2010-01-02", "2017-01-02", freq="D")
        effective = RETRAIN_DATES[0]
        expected = {2: "2015-01-01", 4: "2013-01-01", 6: "2011-01-01"}
        for years, first in expected.items():
            selected = days[training_mask(days, effective, years)]
            self.assertEqual(selected.min(), pd.Timestamp(first))


if __name__ == "__main__":
    unittest.main()
