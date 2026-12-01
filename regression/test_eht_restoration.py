"""Check pairing and domain selection in the EHT restoration comparison."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch required")
class EHTRestorationTest(unittest.TestCase):
    def test_paired_deltas_keep_both_target_directions(self):
        from regression.eht_restoration_report import paired_changes

        raw = np.full((3, 5, 2), 5.)
        offset = np.array([[[-1., 2.]], [[-2., 3.]], [[-3., 4.]]])
        mean, low, high, seed = paired_changes(raw, raw + offset)
        for values in (mean, low, high):
            np.testing.assert_array_equal(values, [-2., 3.])
        np.testing.assert_array_equal(seed, offset[:, 0])

    def test_primary_comparison_uses_each_cnns_matching_test_view(self):
        from regression.alignment import alignment, save_arrays
        from regression.eht_restoration_report import score_split
        from regression.run import json_write

        y = np.array([[.1, 20.], [.2, 40.], [.3, 60.]])
        pixels = np.ones((3, 64, 64))
        specs = [("eht", 0), ("restored", 0)]
        keys = alignment([0, 1, 2], [3, 4, 5], specs, specs)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            config = dict(split="random", seeds=[0], test_specs=specs, validation_specs=specs)
            json_write(path / "config.json", config)
            with (path / "split.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["partition", "id", "spin", "inc_deg"])
                for partition, start in (("test", 0), ("validation", 3)):
                    writer.writerows([partition, start + j, *target] for j, target in enumerate(y))
            save_arrays(path / "observations.npz", keys, ids=np.arange(3), targets=y, validation_targets=y,
                        inputs=np.stack((pixels, .8 * pixels)), clean=pixels)
            save_arrays(path / "eht_0.npz", keys, predictions=np.stack((y + [.1, 1], y + 5)),
                        validation_predictions=np.stack((y, y)))
            save_arrays(path / "restored_0.npz", keys, predictions=np.stack((y + 9, y + [.2, .5])),
                        validation_predictions=np.stack((y, y)))
            scores, _, changes, quality, _, _ = score_split(path)
        self.assertEqual(len(scores), 8)
        self.assertEqual(len(quality), 6)
        np.testing.assert_allclose([r["delta_mae"] for r in changes], [.1, -.5])
