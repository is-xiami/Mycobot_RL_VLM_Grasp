import tempfile
import unittest
from pathlib import Path

import numpy as np

from mycobot_rl_grasp import load_config
from mycobot_rl_grasp.env.reach_pose import (
    DT, GRIP_TOL_RAD, OBS_FIELDS, POSE_TOL_M, ROT_TOL_RAD, STABLE_STEPS,
    ReachPoseEnv, create_empty_scene,
)


class ReachPoseTest(unittest.TestCase):
    def test_expert_reaches_pose_and_measured_aperture(self):
        cfg = load_config()
        source = Path(__file__).resolve().parents[1] / cfg["scene"]["model_path"]
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "empty.xml"
            create_empty_scene(source, scene)
            env = ReachPoseEnv(cfg, scene)
            target, grip, q = env.sample_goal(np.random.default_rng(12000))
            obs, reachable = env.reset(target, grip, q)
            self.assertTrue(reachable)
            self.assertEqual(len(obs), sum(OBS_FIELDS.values()))
            self.assertEqual(env.mj.object_names(), [])
            first_time = env.mj.data.time
            done = False
            while not done:
                action = env.expert()
                self.assertEqual(action.shape, (7,))
                obs, done, info = env.step(action)
                self.assertTrue(np.isfinite(obs).all())
            self.assertTrue(info["success"], info)
            self.assertEqual(info["stable_steps"], STABLE_STEPS)
            self.assertLess(info["position_error_m"], POSE_TOL_M)
            self.assertLess(info["rotation_error_rad"], ROT_TOL_RAD)
            self.assertLess(info["gripper_error_rad"], GRIP_TOL_RAD)
            self.assertAlmostEqual(env.mj.data.time - first_time, info["steps"] * DT)
