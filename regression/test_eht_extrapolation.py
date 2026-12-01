import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from regression.eht_extrapolation import region_masks, report


class EHTExtrapolationTest(unittest.TestCase):
    def test_outside_aggregate_excludes_interpolation_ids(self):
        masks = region_masks(np.array(["in_range", "far_spin", "far_both", "near_both"]))
        np.testing.assert_array_equal(masks["outside_any"], [False, True, True, True])
        np.testing.assert_array_equal(masks["far_both"], [False, False, True, False])

    def test_extended_contrast_pairs_with_bounded_and_reports_face_crossing(self):
        truth = np.array([[.5, 45.], [.1, 15.]])
        low, high = np.array([.4, 40.]), np.array([.6, 50.])
        bounded = truth.clip(low, high)
        predictions = {("thin_plate", None): truth, ("thin_plate_bounded", None): bounded}
        for name in ("cnn", "neural_forward", "neural_tangent", "neural_forward_bounded"):
            for seed in range(3):
                predictions[name, seed] = bounded if name.endswith("_bounded") else truth
        with TemporaryDirectory() as path:
            out = Path(path)
            report(out, truth, [0, 1], [[12, 12], [0, 0]], low, high,
                   np.array(["in_range", "far_both"]), predictions)
            with (out / "paired_gains.csv").open(newline="", encoding="utf-8") as stream:
                pairs = list(csv.DictReader(stream))
            with (out / "scores.csv").open(newline="", encoding="utf-8") as stream:
                scores = list(csv.DictReader(stream))
        pair = next(row for row in pairs if row["method"] == "thin_plate" and row["reference"] == "thin_plate_bounded"
                    and row["region"] == "far_both" and row["target"] == "inclination_deg")
        self.assertEqual(float(pair["gain"]), 25.)
        self.assertEqual(float(pair["lo95"]), 25.)
        primary = [row for row in scores if row["region"] == "far_both" and row["target"] == "inclination_deg"]
        self.assertEqual(next(row for row in primary if row["method"] == "thin_plate")["correct_face_rate"], "1.0")
        self.assertEqual(next(row for row in primary if row["method"] == "thin_plate_bounded")["correct_face_rate"], "0.0")
