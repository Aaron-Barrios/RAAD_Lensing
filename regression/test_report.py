import unittest

import numpy as np

from regression.publication import head_contrasts, metric_rows
from regression.report import CONDITIONS
from regression.report import metrics


class MetricsTest(unittest.TestCase):
    def test_r2_is_undefined_when_target_has_only_one_level(self):
        angle = np.repeat(89.42703265514285, 25)
        spin = np.linspace(0, 1, 25)
        actual = np.column_stack((spin, angle))
        predicted = np.column_stack((spin, angle - 1))

        mae, r2 = metrics(actual, predicted)

        np.testing.assert_allclose(mae, [0, 1])
        self.assertEqual(r2[0], 1)
        self.assertTrue(np.isnan(r2[1]))

    def test_publication_metrics_keep_bias_and_error_units(self):
        truth = {"random": np.array([[0.2, 20.0], [0.4, 40.0]])}
        key = ("cnn", "random", "clean", "clean", 0)
        _, summary = metric_rows({key: truth["random"] + [[0, 0], [0.2, -4]]}, truth)
        inclination = summary[(*key[:-1], "inclination_deg")]
        self.assertEqual(inclination["mae"], 2)
        self.assertEqual(inclination["rmse"], np.sqrt(8))
        self.assertEqual(inclination["bias"], -2)
        self.assertAlmostEqual(inclination["p90_ae"], 3.6)

    def test_head_contrast_positive_means_shared_head_has_higher_error(self):
        labels = np.array([[0.0, 20.0], [1.0, 40.0]])
        predictions = {(head, "random", train, test, seed): labels + error
                       for head, error in (("cnn", 0), ("cnn_shared", 1))
                       for train in CONDITIONS for test in CONDITIONS for seed in range(3)}

        rows = head_contrasts(predictions, {"random": labels})

        self.assertEqual(len(rows), 18)
        for row in rows:
            self.assertEqual(row["shared_minus_dual_mae"], 1)
            self.assertEqual((row["lo95"], row["hi95"]), (1, 1))
