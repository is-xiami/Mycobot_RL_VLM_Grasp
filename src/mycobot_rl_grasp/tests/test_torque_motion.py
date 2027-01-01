import unittest

import numpy as np

from experiments import torque_motion as tm


class TorqueMotionTest(unittest.TestCase):
    def test_reference_holds_after_two_seconds(self):
        start = np.linspace(-1., 1., 6)
        goal = -start
        ref, vel = tm.trajectory(start, goal)
        np.testing.assert_allclose(ref[999:], np.broadcast_to(goal, ref[999:].shape))
        np.testing.assert_allclose(vel[999:], 0.)
        np.testing.assert_allclose(vel[499], (goal - start) * 15 / 16)

    def test_torque_mode_and_restoration(self):
        p = tm.Plant()
        p.reset(50002, True)
        initial = p.initial.copy()
        np.testing.assert_array_equal(p.m.actuator_biasprm[:6], 0.)
        # Even at nonzero angles, zero command means zero actuator torque.
        for command in (np.zeros(6), np.array([4., -4., .5, -.6, .07, -.05])):
            p.advance(command)
            np.testing.assert_allclose(p.d.actuator_force[:6], command.clip(-3, 3))
        p.reset(50002, False)
        np.testing.assert_allclose(initial, p.initial, atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(p.m.actuator_gainprm[:6, 0], 120.)
        np.testing.assert_allclose(p.m.actuator_biasprm[:6, 2], -6.)

    def test_held_out_layouts(self):
        self.assertFalse(set(tm.TEST) & (set(tm.VALID) | set(tm.DEMO)))
