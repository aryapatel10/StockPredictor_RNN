"""Run with: python -m unittest discover -s tests -t ."""

import unittest

import numpy as np

import stock_predictor as sp


class StockPredictorTest(unittest.TestCase):
    def setUp(self):
        self.data = sp.load_data()
        self.train_end, self.val_end = sp.split_points(len(self.data))

    def test_later_prices_do_not_change_the_scaling(self):
        changed = self.data.copy()
        changed.loc[self.train_end :, sp.PRICES] *= 2
        before = sp.fit_scaler(sp.make_features(self.data), self.train_end)
        after = sp.fit_scaler(sp.make_features(changed), self.train_end)
        np.testing.assert_array_equal(before, after)

    def test_window_ends_just_before_its_target(self):
        rows = np.arange(100.0).repeat(len(sp.PRICES)).reshape(100, -1)
        x, y = sp.make_windows(rows, 60, 80)
        self.assertEqual(len(y), 20)
        self.assertEqual(y[0], 60)
        self.assertEqual(x[0, -1, 0], 59)
        self.assertEqual(x[0, 0, 0], 60 - sp.SEQ_LENGTH)

    def test_first_training_window_skips_the_row_without_a_previous_close(self):
        rows = np.arange(100.0).repeat(len(sp.PRICES)).reshape(100, -1)
        x, _ = sp.make_windows(rows, 0, 60)
        self.assertEqual(x[0, 0, 0], 1)

    def test_five_percent_tolerance_cannot_tell_a_constant_guess_from_a_model(self):
        close = self.data["Close"].to_numpy()
        guess = np.full(len(close) - self.val_end, close[: self.train_end].mean())
        self.assertEqual(sp.score(guess, close[self.val_end :])["Within 5%"], 100)

    def test_predictions_do_not_use_the_price_being_predicted(self):
        changed = self.data.copy()
        last = len(changed) - 1
        changed.loc[last, sp.PRICES] += 50
        _, _, before = sp.run(self.data, seeds=1)
        _, _, after = sp.run(changed, seeds=1)
        np.testing.assert_array_equal(before, after)


if __name__ == "__main__":
    unittest.main()
