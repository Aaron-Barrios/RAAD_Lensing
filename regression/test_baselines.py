import unittest

import numpy as np

from regression.baselines import CORNERS, _features, fit_predict


class BaselineTest(unittest.TestCase):
    def test_median_and_nearest_preserve_target_order(self):
        train = np.stack([np.full((64, 64), value) for value in [-1., 1., 4.]])
        targets = np.array([[.2, 80.], [.9, 10.], [.4, 45.]])
        test = np.stack([np.zeros((64, 64)), np.full((64, 64), 4.)])

        median = fit_predict("median", train, targets, test)
        nearest = fit_predict("nearest", train, targets, test, train_ids=[9, 1, 4])

        np.testing.assert_array_equal(median, targets[[2, 2]])
        np.testing.assert_array_equal(nearest, targets[[1, 2]])

    def test_six_moments_use_centered_coordinates_and_positive_weights(self):
        images = np.zeros((2, 64, 64))
        images[0, 32, 33] = 2
        images[0, 20, 20] = -10

        expected = [1.5, .5, 2.25, .25, .75, np.hypot(1.5, .5)]
        np.testing.assert_allclose(_features("moments", images), [expected, np.zeros(6)])

    def test_corner_model_uses_pooled_nine_pixel_corners_and_signed_pixels(self):
        images = np.zeros((4, 64, 64))
        images[:, CORNERS] = np.exp(np.arange(4))[:, None] * np.tile([-1, 1], 162)
        images[:, 31, 31] = 999
        targets = np.array([[.2, 10.], [.3, 20.], [.4, 30.], [.5, 40.]])

        self.assertEqual(CORNERS.sum(), 4 * 9**2)
        np.testing.assert_allclose(_features("corners", images).ravel(), np.arange(4), atol=1e-14)
        np.testing.assert_allclose(fit_predict("corners", images[:3], targets[:3], images[3:]), targets[3:])

    def test_eht_shape_features_cover_asymmetry_elongation_and_zero_flux(self):
        images = np.zeros((4, 64, 64))
        images[0, 32, 32] = 1
        images[1, 31, 31] = images[1, 32, 32] = 1
        images[2, 31:33, 31:33] = 1
        images[:, 0, 0] = 20

        features = _features("shape", images)
        expected = [[1, 0, 0], [0, 1, np.sqrt(.5)], [0, 0, np.sqrt(.5)], [0, 0, 0]]
        np.testing.assert_allclose(features, expected)
        np.testing.assert_allclose(_features("asymmetry", images), features[:, :1])

    def test_rejects_invalid_inputs(self):
        images = np.zeros((1, 64, 64))
        targets = [[.5, 45.]]
        with self.assertRaisesRegex(ValueError, "64, 64"):
            fit_predict("median", images, targets, images[:, :63])
        with self.assertRaisesRegex(ValueError, "training targets"):
            fit_predict("median", images, [[.5]], images)
        with self.assertRaisesRegex(ValueError, "training IDs"):
            fit_predict("nearest", images, targets, images, train_ids=[])
        with self.assertRaisesRegex(ValueError, "Unknown regression baseline"):
            fit_predict("other", images, targets, images)


if __name__ == "__main__":
    unittest.main()
