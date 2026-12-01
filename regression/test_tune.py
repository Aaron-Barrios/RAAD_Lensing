import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from regression.model import epoch_learning_rate
from regression.report import CONDITIONS
from regression.tune import Candidate, best_by_budget, compare_predictions, validation_rank


class TuneTests(unittest.TestCase):
    def test_schedules_reach_floor_and_warmup_reaches_peak(self):
        peak = .003
        self.assertEqual(epoch_learning_rate(1, peak, "constant"), peak)
        self.assertAlmostEqual(epoch_learning_rate(26, peak, "step"), .2 * peak)
        self.assertAlmostEqual(epoch_learning_rate(141, peak, "step"), .008 * peak)
        self.assertAlmostEqual(epoch_learning_rate(1, peak, "warm_cosine"), .2 * peak)
        self.assertAlmostEqual(epoch_learning_rate(5, peak, "warm_cosine"), peak)
        self.assertAlmostEqual(epoch_learning_rate(120, peak, "warm_cosine"), .02 * peak)
        self.assertAlmostEqual(epoch_learning_rate(450, peak, "cosine"), .02 * peak)

    def test_budget_keeps_earliest_minimum_and_identifies_early_stop(self):
        history = [dict(epoch=epoch, validation_loss=loss)
                   for epoch, loss in enumerate((5., 2., 2., 3., 1.), 1)]
        points = list(best_by_budget(history, (3, 6)))
        self.assertEqual([point["epoch"] for point in points], [2, 5])
        self.assertEqual([point["reached"] for point in points], [True, False])

    def test_promotion_uses_mean_over_validation_seeds(self):
        strong = Candidate("cosine", .003)
        variable = Candidate("constant", .001)
        scores = {("clean", strong): [.01, .014], ("clean", variable): [.005, .025]}
        self.assertEqual(validation_rank("clean", [variable, strong], scores), [strong, variable])

    def test_scoring_pairs_archive_ids_and_reports_positive_gain_for_smaller_errors(self):
        truth = np.array([[0.2, 20.], [0.4, 30.]])
        ids = [12, 11]
        archived = [dict(method="cnn", train_on=condition, test_on=condition, model_seed=seed,
                         simulation_id=sid, spin_pred=label[0] + 1, inclination_pred_deg=label[1] + 1)
                    for condition in CONDITIONS for seed in range(3) for sid, label in zip(ids, truth)]
        trials = {(condition, arm, seed): truth + error for condition in CONDITIONS
                  for arm, error in (("long_control", .5), ("tuned", .25)) for seed in range(3)}
        with TemporaryDirectory() as folder:
            path = Path(folder)
            compare_predictions(path, trials=trials, archived=archived, test_ids=ids, truth=truth)
            with (path / "test_paired_gains.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 18)
            row = next(r for r in rows if r["condition"] == "eht" and r["arm"] == "tuned"
                       and r["reference"] == "long_control" and r["target"] == "inclination_deg")
            self.assertEqual(float(row["gain"]), .25)
