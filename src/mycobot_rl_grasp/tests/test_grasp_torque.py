import unittest
import numpy as np
from mycobot_rl_grasp import load_config
from mycobot_rl_grasp.env.curriculum import CurriculumEnv, Task
from mycobot_rl_grasp.env.controlled import ControlledEnv
from mycobot_rl_grasp.control.torque import DIM, SmoothReference


class GraspTorqueTests(unittest.TestCase):
    def test_causal_reference(self):
        start = np.zeros(6)
        ref = SmoothReference(start, 0.002, 25)
        goal = np.linspace(-0.09, 0.09, 6)
        pos, vel, acc = (np.vstack(blocks) for blocks in zip(*(ref.next(goal) for _ in range(4))))
        np.testing.assert_allclose(pos[74:], np.tile(goal, (26, 1)))
        np.testing.assert_allclose(vel[74:], 0.0)
        np.testing.assert_allclose(acc[74:], 0.0)
        self.assertLess(np.abs(np.diff(pos, axis=0)).max(), 0.003)

    def test_prior_torque_and_reset(self):
        w = np.zeros((DIM, 6))
        w[36] = [0.1, 0.2, 0.3, 0.1, 0.01, 0.02]
        env = ControlledEnv(load_config(), servo="torque", weights=w)
        for i in range(2):
            obs, _ = env.reset(seed=23, options={"task": Task("cube_green", "cube_blue")})
            self.assertEqual(len(obs), 56)
            np.testing.assert_allclose(env.servo.prev, 0.0)
            np.testing.assert_allclose(env.servo.avg, 0.0)
            seen = []
            env.servo.record = lambda x, *a: seen.append(x.copy())
            env.step(np.zeros(7))
            np.testing.assert_allclose(seen[0][37:43], 0.0)
            np.testing.assert_allclose(seen[1][37:43], w[36])
            self.assertEqual(seen[0].shape, (DIM,))
            np.testing.assert_array_equal(env.mj.model.actuator_biasprm[:6], 0.0)
            self.assertEqual(env.mj.model.actuator_gainprm[6, 0], 6.0)

    def test_hold_feedback_requires_contact_and_slow_reference(self):
        env = ControlledEnv(load_config(), servo="torque", weights=np.zeros((DIM, 6)))
        env.reset(seed=19, options={"task": Task("cube_red")})
        servo = env.servo
        servo.hold = np.array([[0.5], [0.0], [0.0]])
        refs = np.tile(servo.q + .001, (env.physics_steps, 1))
        zeros = np.zeros_like(refs)
        servo.track(env, env.grip_command, refs, zeros, zeros)
        np.testing.assert_array_equal(servo.integral, 0.)
        env.bilateral_contact = lambda: True
        servo.track(env, env.grip_command, refs, zeros, zeros)
        self.assertGreater(np.linalg.norm(servo.correction), 0.)
        self.assertLessEqual(np.max(abs(servo.correction)), .045)
        servo.track(env, env.grip_command, refs, zeros + .1, zeros)
        np.testing.assert_array_equal(servo.integral, 0.)
        servo.begin(env.physics_steps)
        np.testing.assert_array_equal(servo.correction, 0.)

    def test_pd_is_original(self):
        env = ControlledEnv(load_config(), servo="pd")
        original = CurriculumEnv(load_config(), course="place")
        for e in (env, original):
            e.reset(seed=17, options={"task": Task("cube_red")})
        for _ in range(3):
            a = np.array([0.1, -0.03, 0.1, 0.01, 0.02, 0.03, -0.1])
            np.testing.assert_array_equal(env.step(a)[0], original.step(a)[0])
            np.testing.assert_array_equal(env.mj.data.qpos, original.mj.data.qpos)
