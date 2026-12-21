import os
import tempfile
import unittest

from forecast import (
    evaluate, forecast_all, holt, load_series, moving_average, naive, drift,
    seasonal_naive,
)


def trend_with_noise(n=60):
    import random
    r = random.Random(11)
    return [10 + 0.5 * i + r.uniform(-1, 1) for i in range(n)]


class TestForecasters(unittest.TestCase):
    def test_naive_repeats_last(self):
        self.assertEqual(naive([1, 2, 3], 2), [3, 3])

    def test_drift_continues_trend(self):
        self.assertAlmostEqual(drift([0, 1, 2, 3], 1)[0], 4.0)

    def test_moving_average_window(self):
        preds = moving_average([1, 2, 3, 4, 10], 1, window=5)
        self.assertAlmostEqual(preds[0], 4.0)

    def test_holt_follows_linear(self):
        fc = holt(list(range(20)), 2)
        self.assertGreater(fc[0], 18)
        self.assertGreater(fc[1], fc[0])

    def test_seasonal_naive(self):
        hist = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7]
        # next period repeats the last complete season: 1,2,3,...
        self.assertEqual(seasonal_naive(hist, 3, season=7), [1, 2, 3])

    def test_seasonal_naive_fallback_when_too_short(self):
        self.assertEqual(seasonal_naive([1, 2], 2, season=7), [2, 2])


class TestEvaluate(unittest.TestCase):
    def test_trend_prefers_trend_methods(self):
        scores = evaluate(trend_with_noise(), horizon=1)
        best = scores[0].method
        self.assertIn(best, ("drift", "holt"))

    def test_flat_series_any_method_small_error(self):
        scores = evaluate([5.0] * 30, horizon=1)
        self.assertLess(scores[0].mae, 0.01)

    def test_scores_sorted(self):
        scores = evaluate(trend_with_noise(40), horizon=1)
        maes = [s.mae for s in scores]
        self.assertEqual(maes, sorted(maes))

    def test_too_short_raises(self):
        with self.assertRaises(ValueError):
            evaluate([1, 2], horizon=1)

    def test_seasonal_method_included(self):
        series = ([10, 20, 30] * 10) + [1.0] * 5
        scores = evaluate(series, horizon=1, season=3)
        self.assertIn("seasonal_naive", {s.method for s in scores})


class TestForecastAll(unittest.TestCase):
    def test_all_methods_return_horizon_points(self):
        series = trend_with_noise(30)
        out = forecast_all(series, 4)
        self.assertEqual(len(out), 4)
        for preds in out.values():
            self.assertEqual(len(preds), 4)

    def test_forecast_all_with_season(self):
        series = ([1, 2, 3] * 8)
        out = forecast_all(series, 2, season=3)
        self.assertEqual(out["seasonal_naive"], [1, 2])


class TestLoad(unittest.TestCase):
    def test_load_column(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            fh.write("x,value\n1,10\n2,20\n")
            path = fh.name
        try:
            self.assertEqual(load_series(path), [10.0, 20.0])
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
