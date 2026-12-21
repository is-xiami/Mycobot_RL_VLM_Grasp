"""验证 Gymnasium 首个观测与可复现的随机场景对应。"""

import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np

from mycobot_rl_grasp import load_config
from mycobot_rl_grasp.env.scene_reset import SceneReset


class ResetLayoutTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.env = SceneReset(self.cfg)

    def test_seeded_reset_changes_objects_and_replays(self):
        records = []
        for seed in (*range(10), 0):
            info = self.env.reset(seed=seed)
            records.append((self.env.target_pose.copy(), info))
        blue_positions = []
        region = self.cfg["target"]["spawn_region_m"]
        bounds = np.array([region["x"], region["y"]])
        clearance = self.cfg["target"]["spawn_clearance_m"]
        for target_pose, info in records:
            np.testing.assert_allclose(target_pose[:3, 3], info["target_pos"], atol=1e-7)
            for name, sampled in info["sampled_positions"].items():
                self.assertTrue(np.all(bounds[:, 0] <= sampled[:2]))
                self.assertTrue(np.all(bounds[:, 1] >= sampled[:2]))
                np.testing.assert_allclose(info["observed_positions"][name], sampled, atol=0.001)
            samples = info["sampled_positions"]
            for first, second in combinations(samples, 2):
                radii = [0.018 if name == "apple" else np.hypot(0.015, 0.015)
                         for name in (first, second)]
                distance = np.linalg.norm(np.subtract(samples[first][:2], samples[second][:2]))
                self.assertGreaterEqual(distance, sum(radii) + clearance)
            blue_positions.append(info["observed_positions"]["cube_blue"])
        self.assertEqual(len({tuple(position) for position in blue_positions[:10]}), 10)
        np.testing.assert_array_equal(records[0][0], records[-1][0])
        np.testing.assert_array_equal(blue_positions[0], blue_positions[-1])

    def test_last_attempt_cannot_return_an_unreachable_target(self):
        self.cfg["env"]["reset_reachability_tries"] = 1
        with patch.object(self.env, "_unreachable_stage", return_value="grasp"):
            with self.assertRaisesRegex(RuntimeError, "grasp"):
                self.env.reset(seed=0)


if __name__ == "__main__":
    unittest.main()
