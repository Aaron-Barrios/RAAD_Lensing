"""Frozen study partitions, paired initialization, and scoring integrity."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from regression.alignment import alignment, load_arrays, save_arrays
from regression.catalog import candidate_grid

try:
    import torch
except ImportError:
    torch = None


class IntegrityTest(unittest.TestCase):
    def test_rejects_numeric_reorder_with_ids_intact(self):
        keys = alignment([10, 20], [11], [("20-mid", 3), ("20-mid", 4)], [("20-mid", 2)])
        pred = np.arange(8).reshape(2, 2, 2)
        with TemporaryDirectory() as folder:
            output = Path(folder) / "predictions.npz"
            save_arrays(output, keys, predictions=pred)
            np.testing.assert_array_equal(load_arrays(output, keys)["predictions"], pred)
            for reordered in (pred[:, ::-1], pred[::-1]):
                np.savez_compressed(output, **keys, predictions=reordered)
                with self.assertRaisesRegex(ValueError, "integrity record"):
                    load_arrays(output, keys)

    def test_rejects_resealed_output_with_reordered_identity_keys(self):
        keys = alignment([10, 20], [11], [("20-mid", 3), ("20-mid", 4)], [("20-mid", 2)])
        with TemporaryDirectory() as folder:
            output = Path(folder) / "predictions.npz"
            for name in ("test_ids", "test_observations"):
                changed = {**keys, name: keys[name][::-1]}
                save_arrays(output, changed, predictions=np.zeros((2, 2, 2)))
                with self.assertRaisesRegex(ValueError, f"Misaligned {name}"):
                    load_arrays(output, keys)

    def test_catalog_searches_share_exact_in_range_candidates(self):
        low, high = np.array([.42, 37.]), np.array([.93, 75.])
        bounded, extended = candidate_grid(low, high)
        self.assertEqual(len(bounded), 141**2)
        np.testing.assert_array_equal(extended[((extended >= 0) & (extended <= 1)).all(axis=1)], bounded)
        physical = extended * (high - low) + low
        self.assertTrue(np.all((physical >= 0) & (physical <= [1, 90])))


@unittest.skipIf(torch is None, "PyTorch required")
class StudyDesignTest(unittest.TestCase):
    def test_central_grid_membership_and_outside_strata(self):
        from regression.autoencoder_studies import central_split, exterior_groups

        grid = np.column_stack(np.divmod(np.arange(625), 25))
        split = central_split(SimpleNamespace(grid=grid))
        self.assertEqual([len(split[k]) for k in ("train", "validation", "test", "buffer")], [129, 20, 476, 0])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(625))
        inside = ((grid >= 6) & (grid <= 18)).all(axis=1)
        perimeter = inside & ((grid == 6) | (grid == 18)).any(axis=1)
        self.assertTrue(set(np.flatnonzero(perimeter)).issubset(split["train"]))
        self.assertEqual(Counter(exterior_groups(grid[split["test"]])),
                         {"in_range": 20, "near_spin": 52, "near_inclination": 52,
                          "far_spin": 104, "far_inclination": 104, "near_both": 16,
                          "mixed_both": 64, "far_both": 64})

    def test_head_swap_preserves_shared_initialization_and_count(self):
        from regression.autoencoder import make_model
        from regression.autoencoder_studies import check_matched_heads

        shared = make_model("joint_01", 7, "cpu")
        separate = make_model("joint_01_separate", 7, "cpu")
        check_matched_heads(shared, separate)
        self.assertEqual(sum(x.numel() for x in shared.parameters()), 149547)
        self.assertEqual(sum(x.numel() for x in separate.parameters()), 149515)
        with torch.no_grad():
            separate.decoder[0]["up"].bias.add_(.1)
        with self.assertRaisesRegex(RuntimeError, "decoder"):
            check_matched_heads(shared, separate)
