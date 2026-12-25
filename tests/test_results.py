import csv
import unittest

from reproduce import outcomes
from src.sampling import DATA, STAGES, paired_draws, read_index, replay


class ReplayTests(unittest.TestCase):
    def test_training_stream(self):
        uniform, focus, changed = replay()
        keys = (
            *STAGES,
            "press",
            "contact_first5",
            "fold_first5",
            "lateral_first5",
            "forward_first5",
            "retract",
            "fold_motion",
        )
        self.assertEqual(
            [uniform[k] for k in keys],
            [10435, 10771, 10794, 303, 55, 54, 54, 56, 527, 987],
        )
        self.assertEqual(
            [focus[k] for k in keys],
            [10435, 10771, 10794, 2793, 428, 33, 1304, 1323, 267, 481],
        )
        self.assertEqual(changed, 5203)

    def test_resuming_does_not_change_a_draw(self):
        groups = read_index()
        batch = list(paired_draws(groups, 4931))
        list(paired_draws(groups, 4088))
        self.assertEqual(batch, list(paired_draws(groups, 4931)))
        for stage, ep, start, focus in batch:
            self.assertTrue(ep.start <= focus < ep.end)
            if stage != "boarding":
                self.assertEqual(start, focus)

    def test_calls_are_counted_per_trial(self):
        results = outcomes()
        self.assertEqual(
            results["uniform"], dict(trials=6, calls=0, boarded=0, mean_min_cm=2.108)
        )
        self.assertEqual(
            results["focus"], dict(trials=6, calls=3, boarded=0, mean_min_cm=7.109)
        )

    def test_replanning(self):
        with (DATA / "chunk.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 25)
        self.assertEqual(
            [r["executed_from_chunk"] for r in rows], ["1"] * 5 + ["0"] * 20
        )
        for r in rows[:5]:
            self.assertAlmostEqual(
                float(r["applied_elbow_deg"]), float(r["pred_elbow_deg"]), places=4
            )
        self.assertNotEqual(rows[-1]["pred_elbow_deg"], rows[-1]["applied_elbow_deg"])
