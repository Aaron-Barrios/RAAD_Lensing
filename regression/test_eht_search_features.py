import unittest

import numpy as np

from regression.eht_rival import multiscale_features
from regression.eht_search_features import correction_geometry, one_correction


class SearchFeatureTest(unittest.TestCase):
    def test_multiscale_pool_preserves_sign_and_both_spatial_scales(self):
        image = np.full((1, 64, 64), -2., dtype=np.float32)
        image[0, 12:52, 12:52] = 3.
        features = multiscale_features(image)
        self.assertEqual(features.shape, (1, 656))
        self.assertEqual(features[0, 0], -2.)
        np.testing.assert_array_equal(features[0, 256:], 3.)

    def test_single_step_handles_physical_edge_and_does_not_move_exact_solution(self):
        def forward(q):
            return q[:, None]

        initial = np.array([[0., .4], [.3, .4]])
        observed = np.array([[.1, .5], [.3, .4]])
        local = correction_geometry(forward, initial, observed, np.ones(2), np.zeros(2), np.ones(2))
        corrected, accepted, before, after = one_correction(local, .001, 1.)
        np.testing.assert_array_equal(accepted, [True, False])
        np.testing.assert_allclose(corrected[0], observed[0], atol=.001)
        np.testing.assert_array_equal(corrected[1], initial[1])
        self.assertLess(after[0], before[0])
        self.assertEqual(after[1], before[1])
