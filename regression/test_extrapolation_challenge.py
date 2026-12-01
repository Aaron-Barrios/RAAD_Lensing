"""Check forward-search pairing and the extrapolation controls."""

from types import SimpleNamespace
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch required")
class ExtrapolationTest(unittest.TestCase):
    def test_shifted_split_keeps_perimeter_and_every_far_quadrant(self):
        from regression.extrapolation_challenge import OFFSETS, central_split, exterior_groups

        grid = np.column_stack(np.divmod(np.arange(625), 25)) - OFFSETS["shifted"]
        split = central_split(SimpleNamespace(grid=grid))
        inside = ((grid >= 6) & (grid <= 18)).all(axis=1)
        perimeter = inside & ((grid == 6) | (grid == 18)).any(axis=1)
        self.assertEqual(len(split["train"]), 129)
        self.assertEqual(len(split["validation"]), 20)
        self.assertTrue(set(np.flatnonzero(perimeter)) <= set(split["train"]))
        groups = exterior_groups(grid[split["test"]])
        outside = grid[split["test"]][groups == "far_both"]
        self.assertEqual(len(outside), 64)
        self.assertEqual(len(np.unique(outside > 18, axis=0)), 4)

    def test_forward_search_selects_beam_and_parameter_jointly(self):
        from regression.extrapolation_models import search

        grid = np.array([[.1, .2], [.3, .4]])
        templates = np.array([[[0.], [8.]], [[2.], [11.]]])
        features = np.array([[7.9], [2.1], [11.3]])
        np.testing.assert_array_equal(search(grid, templates, features), grid[[0, 1, 1]])

    def test_tangent_extends_affine_model_at_each_corner(self):
        from regression.extrapolation_models import tangent_extension

        rows = np.array([[.5, .5], [-.8, 1.5], [2., -.5], [-.8, -.5], [2., 1.5]])

        def affine(inputs):
            return (2 * inputs[:, 0] - 3 * inputs[:, 1] + .3)[:, None, None]

        np.testing.assert_allclose(tangent_extension(affine, rows), affine(rows), rtol=0, atol=1e-11)

    def test_tangent_uses_same_corner_for_both_derivatives(self):
        from regression.extrapolation_models import tangent_extension

        def mixed(x):
            return (x[:, 0] * x[:, 1])[:, None, None]

        np.testing.assert_allclose(tangent_extension(mixed, np.array([[2., 2.], [-1., -1.], [.2, .7]])).ravel(),
                                   [3., 0., .14], rtol=0, atol=1e-11)

    def test_quadratic_recovers_known_forward_feature(self):
        from regression.extrapolation_models import polynomial_models

        s, i = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4))
        rows = np.column_stack((s.ravel(), i.ravel()))

        def expected(x):
            return np.broadcast_to((1 + 2 * x[:, 0] * x[:, 1] + x[:, 1] ** 2)[:, None, None], (len(x), 3, 24))

        _, model = next(polynomial_models(rows, expected(rows).transpose(1, 0, 2)))
        new = np.array([[.1, .4], [-.3, 1.2], [2., .8]])
        np.testing.assert_allclose(model(new), expected(new), rtol=0, atol=1e-11)
