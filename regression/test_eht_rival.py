"""Checks of the search-free regression heads and saved score-panel alignment."""
import unittest

import numpy as np

from regression.eht_rival import anchors, chart_fit, chart_predict, kernel_fit, kernel_predict


class SearchFreeTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(45, 5))
        self.y = self.x[:, :2] * [.4, .7] + [.1, -.2]
        scaled = (self.y - self.y.min(0)) / np.ptp(self.y, axis=0)
        self.refs = anchors(scaled)

    def test_affine_chart_recovers_offsets(self):
        for tied in (True, False):
            slopes = chart_fit(self.x, self.y, self.refs, tied, 1e-12)
            if tied:
                np.testing.assert_array_equal(slopes[0], slopes[-1])
            pred = chart_predict(self.x, self.x[self.refs], self.y[self.refs], slopes)
            np.testing.assert_allclose(pred, self.y, atol=1e-9)

    def test_kernel_affine_tail_generalizes(self):
        query = 3 * self.x[:3]
        model = kernel_fit(self.x, self.y, 5, .001)
        np.testing.assert_allclose(kernel_predict(query, **model), query[:, :2] * [.4, .7] + [.1, -.2], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
