import unittest
from collections import Counter

import numpy as np

from experiments.evaluate_tasks import GROUPS, STACK_CASES, N, Task, completed, schedule
from experiments.loaded_motion import METHODS, matched, metrics


class EvaluationTests(unittest.TestCase):
    def test_plan(self):
        jobs = list(schedule("tasks"))
        self.assertEqual(len({s for s, _, _ in jobs}), N * len(GROUPS))
        self.assertEqual(Counter(k for _, k, _ in jobs), {k: N for k in GROUPS})
        stack = Counter((t.pick, t.destination) for _, k, t in jobs if k == "stack")
        self.assertEqual(stack, {pair: N // 6 for pair in STACK_CASES})
        seeds = [{s for s, _, _ in schedule(key)} for key in ("tasks", "sources", "check")]
        self.assertEqual(len(set.union(*seeds)), sum(map(len, seeds)))

    def test_return_and_placement_required(self):
        info = dict(success=True, lifted=True, stage="held_return", placed=False, final_home=False)
        self.assertTrue(completed(Task("apple"), info))
        for task in (Task("apple", "blue_zone"), Task("cube_blue", "cube_red")):
            self.assertFalse(completed(task, info))
            placed = dict(info, stage="empty_return", placed=True)
            self.assertFalse(completed(task, placed))
            self.assertTrue(completed(task, dict(placed, final_home=True)))
            self.assertFalse(completed(task, dict(placed, success=False, final_home=True)))

    def test_window_and_collision(self):
        trace = np.tile([1.0, 0.4, 0.3, 0.2, 1.0, 0.02], (60, 1))
        trace[-10, 1] = 0.6
        row = metrics(trace, "")
        self.assertFalse(row["pass_0.5mm"])
        self.assertTrue(row["pass_1mm"])
        self.assertFalse(metrics(trace, "collision")["pass_5mm"])
        trace[-1, 4] = 0.0
        self.assertFalse(metrics(trace, "")["held"])

    def test_pairing(self):
        sources = [dict(seed="1", pick="apple", success="1")]
        rows = [
            dict(seed="1", pick="apple", method=m, start_sha256="shared", held="1") for m in METHODS
        ]
        self.assertEqual(matched(sources, rows), {"1"})
        rows[1]["held"] = "0"
        self.assertFalse(matched(sources, rows))
        rows[1]["start_sha256"] = "different"
        with self.assertRaises(ValueError):
            matched(sources, rows)
