import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from regression.data import load_dataset, make_split, write_split


class SplitTests(unittest.TestCase):
    def setUp(self):
        ids = np.arange(625)
        grid = np.column_stack(np.divmod(ids, 25))
        self.dataset = SimpleNamespace(
            ids=ids, grid=grid, files=[f"img_{index:06}.npz" for index in ids], targets=grid * 0.1
        )

    def test_random_split_reproduces_audit_and_preserves_all_ids(self):
        split = make_split(self.dataset, "random")
        self.assertEqual([len(partition) for partition in split.values()], [437, 94, 94, 0])
        joined = np.concatenate(list(split.values()))
        np.testing.assert_array_equal(joined, np.random.default_rng(2026).permutation(625))
        np.testing.assert_array_equal(np.sort(joined), self.dataset.ids)

    def test_gap_splits_leave_one_buffer_level_around_both_bands(self):
        for axis, name in enumerate(("spin_gap", "inclination_gap")):
            with self.subTest(name=name):
                split = make_split(self.dataset, name)
                self.assertEqual([len(partition) for partition in split.values()], [375, 75, 75, 100])
                joined = np.concatenate(list(split.values()))
                np.testing.assert_array_equal(np.sort(joined), self.dataset.ids)
                levels = self.dataset.grid[:, axis]
                train_levels = np.unique(levels[split["train"]])
                for partition, expected in (("validation", [5, 6, 7]), ("test", [15, 16, 17])):
                    holdout_levels = np.unique(levels[split[partition]])
                    np.testing.assert_array_equal(holdout_levels, expected)
                    self.assertEqual(np.abs(train_levels[:, None] - holdout_levels).min(), 2)

    def test_manifest_records_order_labels_and_simulation_ids(self):
        split = make_split(self.dataset, "random")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.csv"
            write_split(path, self.dataset, split)
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
        for partition, indices in split.items():
            partition_rows = [row for row in rows if row["partition"] == partition]
            self.assertEqual([int(row["id"]) for row in partition_rows], indices.tolist())
            self.assertEqual([int(row["partition_order"]) for row in partition_rows], list(range(len(indices))))
        first = rows[0]
        simulation_id = int(first["id"])
        self.assertEqual(first["file"], self.dataset.files[simulation_id])
        self.assertEqual((int(first["j_a"]), int(first["j_inc"])), tuple(self.dataset.grid[simulation_id]))

    def test_unknown_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            make_split(self.dataset, "unknown")


class DatasetValidationTests(unittest.TestCase):
    def test_archive_requires_a_single_label_index(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ambiguous.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("dataset1/clean_imgs/index.csv", "")
                archive.writestr("dataset2/clean_imgs/index.csv", "")
            with self.assertRaisesRegex(ValueError, "Expected one clean_imgs/index.csv.*found 2"):
                load_dataset(path)

    def test_loader_rejects_incomplete_image_pairing(self):
        header = "id,file,j_a,j_inc,spin,inc_deg\n"
        index = header + "".join(
            f"{image_id},img_{image_id:06}.npz,{image_id // 25},{image_id % 25},0.5,45\n"
            for image_id in range(625)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("dataset/clean_imgs/index.csv", index)
            with self.assertRaisesRegex(ValueError, "Image files do not match the index .*missing=1875"):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
