# 12 checks that the data is prepared correctly

import unittest

import numpy as np

from src.classification.config import (
    DIRECT_LEAKAGE, INDIRECT_LEAKAGE, BORDERLINE, FEATURES, TARGET, EXPECTED_COLUMNS,
)
from src.classification.data import (
    load_raw, remove_exact_duplicates, split_train_test, clean, prepare_data, to_xy,
)
from src.classification.preprocess import build_preprocessor


class TestClassificationData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw()
        cls.dedup, cls.n_dup = remove_exact_duplicates(cls.raw)
        cls.train_raw, cls.test_raw = split_train_test(cls.dedup)
        cls.train, cls.test, cls.params = prepare_data(verbose=False)

    def test_raw_file_matches_h2(self):
        self.assertEqual(len(self.raw), 79330)
        self.assertTrue(set(EXPECTED_COLUMNS).issubset(self.raw.columns))

    def test_no_duplicates_left(self):
        self.assertEqual(self.dedup.duplicated().sum(), 0)
        self.assertEqual(len(self.dedup) + self.n_dup, len(self.raw))

    def test_train_and_test_do_not_share_rows(self):
        cols = list(self.train_raw.columns)
        both = self.train_raw.merge(self.test_raw, on=cols, how="inner")
        self.assertEqual(len(both), 0)

    def test_split_keeps_cancel_rate(self):
        diff = abs(self.train_raw[TARGET].mean() - self.test_raw[TARGET].mean())
        self.assertLess(diff, 0.01)

    def test_no_leaky_columns_after_cleaning(self):
        for col in DIRECT_LEAKAGE + INDIRECT_LEAKAGE + BORDERLINE:
            self.assertNotIn(col, self.train.columns)
            self.assertNotIn(col, self.test.columns)

    def test_only_agreed_features_are_kept(self):
        self.assertEqual(list(self.train.columns), FEATURES + [TARGET])

    def test_test_rows_are_never_dropped(self):
        self.assertEqual(len(self.test), len(self.test_raw))

    def test_no_missing_values_after_cleaning(self):
        self.assertEqual(int(self.train.isna().sum().sum()), 0)
        self.assertEqual(int(self.test.isna().sum().sum()), 0)

    def test_modes_come_from_train(self):
        rows = self.train_raw[self.train_raw["MarketSegment"] != "Undefined"]
        self.assertEqual(self.params["mode_MarketSegment"], rows["MarketSegment"].mode().iloc[0])

    def test_cleaning_test_needs_train_params(self):
        with self.assertRaises(ValueError):
            clean(self.test_raw, params=None, is_train=False)

    def test_new_booking_without_target_can_be_cleaned(self):
        booking = self.test_raw.drop(columns=[TARGET]).head(1)
        out, _, _ = clean(booking, params=self.params, is_train=False)
        self.assertEqual(list(out.columns), FEATURES)

    def test_preprocessor_handles_unseen_category(self):
        X_train, _ = to_xy(self.train)
        prep = build_preprocessor(scale=True).fit(X_train)
        row = X_train.head(1).copy()
        row["Agent"] = "999999"
        out = prep.transform(row)
        self.assertFalse(np.isnan(out).any())


if __name__ == "__main__":
    unittest.main()
