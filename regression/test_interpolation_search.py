import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from regression.extrapolation_models import neural_forward
from regression.interpolation_search import indexed_search, reference_predictions, save_scores


class InterpolationSearchTest(unittest.TestCase):
    def test_index_weights_apply_to_templates_and_queries(self):
        grid = np.array([[0., 0.], [1., 1.]])
        features = np.array([[0., 2.], [3., 0.]])
        query = np.array([[0., 0.], [3., 0.]])
        np.testing.assert_array_equal(indexed_search(grid, features, [1., 1.])(query), grid)
        np.testing.assert_array_equal(indexed_search(grid, features, [1., 2.])(query), grid[[1, 1]])

    def test_forward_head_handles_one_archive_condition(self):
        coordinates = np.array([[0., 0.], [.5, .5], [1., 1.]])
        features = np.array([[[1., 2.], [2., 4.], [3., 6.]]])
        result = list(neural_forward(coordinates, features, 0, torch.device("cpu"), width=4, checkpoints=(1, 2)))
        self.assertEqual([step for step, _ in result], [1, 2])
        for _, model in result:
            predictions = model(coordinates)
            self.assertEqual(predictions.shape, (3, 1, 2))
            self.assertTrue(np.isfinite(predictions).all())

    def test_reference_uses_selected_condition_and_validates_test_ids(self):
        truth = np.array([[.2, 20.]])
        rows = [dict(condition=condition, arm="long_control", seed=seed, simulation_id=12, spin=.2,
                     inclination_deg=20., spin_pred=.3 if condition == "eht" else .1, inclination_pred_deg=21.)
                for condition in ("gaussian", "eht") for seed in range(3)]
        result = reference_predictions(rows, "eht", [12], truth)
        self.assertEqual(result, {(seed, 12): (.3, 21.) for seed in range(3)})
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            reference_predictions(rows, "eht", [13], truth)

    def test_direct_contrast_uses_thin_plate_as_reference(self):
        truth = np.array([[.2, 20.], [.4, 40.]])
        predictions = {("thin_plate", None): truth + .5}
        predictions.update({(method, seed): truth + error
                            for method, error in (("cnn", 1.), ("neural_forward", .25)) for seed in range(3)})
        with TemporaryDirectory() as folder:
            path = Path(folder)
            save_scores(path, truth, [1, 2], predictions)
            with (path / "paired_gains.csv").open(newline="", encoding="utf-8") as stream:
                contrasts = list(csv.DictReader(stream))
        rows = [row for row in contrasts if row["reference"] == "thin_plate"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["method"] == "neural_forward" for row in rows))
        np.testing.assert_allclose([float(row["gain"]) for row in rows], .25)
