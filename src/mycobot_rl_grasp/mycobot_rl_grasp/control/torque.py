"""Simulation-only controller for the six arm actuators. The jaw remains position driven."""

import mujoco as mj
import numpy as np

from .. import ARTIFACTS

OUT = ARTIFACTS / "experiments/grasp_torque"
PRIOR = ARTIFACTS / "experiments/torque_motion/ppo_actor.npy"
MODEL = OUT / "ppo_actor.npy"
HOLD = OUT / "hold_ppo.npy"
DIM = 37 + 6 + 6 + 6 + 3
# Standard deviation of the six Gaussian torques during on-policy training, N m.
SIGMA = np.array([0.010, 0.006, 0.005, 0.003, 0.003, 0.002])


def inputs(q, v, ref, vel):
    # Joint Fourier features plus bounded tracking features. No dynamics query.
    a, b, c = q[1], q[1] + q[2], q[1] + q[2] + q[3]
    angles = np.array([a, b, c, q[4], q[5], c + q[4], c - q[4], c + q[5], c - q[5]])
    return np.concatenate(
        (
            np.sin(angles),
            np.cos(angles),
            np.tanh((ref - q) * 45),
            np.tanh((vel - v) * 2),
            vel,
            [1.0],
        )
    )


def prior_weights():
    # Preserve the entire previous motion actor at initialization.
    return np.pad(np.load(PRIOR), ((0, DIM - 37), (0, 0)))


class SmoothReference:
    """Superpose causal quintic steps. No preview of future policy actions."""

    def __init__(self, start, dt, steps, periods=3):
        self.history = np.tile(start, (periods + 1, 1))
        horizon = periods * steps * dt
        u = (np.arange(steps)[:, None] + 1 + np.arange(periods)[::-1] * steps) / (steps * periods)
        self.pos = u**3 * (10 - 15 * u + 6 * u**2)
        self.vel = 30 * u**2 * (1 - u) ** 2 / horizon
        self.acc = 60 * u * (1 - u) * (1 - 2 * u) / horizon**2

    def next(self, command):
        self.history[:-1] = self.history[1:]
        self.history[-1] = command
        dq = np.diff(self.history, axis=0)
        return self.history[0] + self.pos @ dq, self.vel @ dq, self.acc @ dq


class ArmServo:
    def __init__(self, sim, mode, weights=None):
        if mode not in ("pd", "pd_g", "torque"):
            raise ValueError(mode)
        self.sim, self.mode = sim, mode
        m, d = sim.model, sim.data
        for ids in (sim.arm_act_ids, sim.arm_qpos_adr, sim.arm_dof_adr):
            np.testing.assert_array_equal(ids, np.arange(6))
        self.kp = m.actuator_gainprm[:6, 0].copy()
        np.testing.assert_allclose(m.actuator_biasprm[:6, 1], -self.kp)
        np.testing.assert_allclose(m.actuator_gear[:6, 0], 1.0)
        np.testing.assert_allclose(m.actuator_forcerange[:6], np.tile([-3.0, 3.0], (6, 1)))
        assert m.actuator_forcelimited[:6].all() and not m.body_gravcomp.any()
        self.original = [
            (field, field[:6].copy())
            for field in (
                m.actuator_gainprm,
                m.actuator_biasprm,
                m.actuator_biastype,
                m.actuator_ctrlrange,
            )
        ]
        self.scratch = mj.MjData(m)
        self.q, self.v = d.qpos[:6], d.qvel[:6]
        self.hold = None
        self.w = weights
        if mode == "torque" and weights is None:
            self.w = np.load(MODEL)
            if HOLD.is_file():
                self.hold = np.load(HOLD)
                if self.hold.shape != (3, 1) or not np.isfinite(self.hold).all():
                    raise ValueError("Invalid holding policy")
        self.record = None
        self.rng = None

    def restore(self):
        for field, value in self.original:
            field[:6] = value

    def begin(self, steps):
        m, d = self.sim.model, self.sim.data
        self.integral = np.zeros(6)
        self.correction = np.zeros(6)
        self.prev = np.zeros(6)
        self.avg = np.zeros(6)
        self.plan = SmoothReference(self.q.copy(), m.opt.timestep, steps)
        if self.mode == "torque":
            if steps != 25 or m.opt.timestep != 0.002:
                raise ValueError("The torque policy needs 500 Hz physics and 20 Hz commands")
            if self.w.shape != (DIM, 6) or not np.isfinite(self.w).all():
                raise ValueError("Invalid grasp torque weights")
            m.actuator_gainprm[:6, 0] = 1
            m.actuator_biasprm[:6] = 0
            m.actuator_biastype[:6] = mj.mjtBias.mjBIAS_NONE
            m.actuator_ctrlrange[:6] = m.actuator_forcerange[:6]
            d.ctrl[:6] = 0
            mj.mj_forward(m, d)

    def state(self, ref, vel, acc, grip):
        return np.concatenate(
            (inputs(self.q, self.v, ref, vel), self.prev, np.tanh(self.avg * 100), acc / 50, grip)
        )

    def execute(self, env, old_q, old_grip):
        if self.mode == "torque":
            refs, vels, accs = self.plan.next(env.command)
        else:
            ratio = np.arange(1, env.physics_steps + 1)[:, None] / env.physics_steps
            refs = old_q + ratio * (env.command - old_q)
            vels = accs = None
        self.track(env, old_grip, refs, vels, accs)

    def hold_state(self, ref):
        return np.array(
            [
                1.0,
                np.tanh(1000 * np.linalg.norm(ref - self.q)),
                np.tanh(1.0e4 * np.linalg.norm(self.integral)),
            ]
        )

    def track(self, env, old_grip, refs, vels, accs, hold_action=None):
        """Run one command period on a shared sequence of physics-rate references."""
        m, d = self.sim.model, self.sim.data
        n = env.physics_steps
        torque = self.mode == "torque"
        if torque:
            grip = [
                self.sim.get_gripper_qpos(),
                env.grip_command - self.sim.get_gripper_qpos(),
                float(env.bilateral_contact()),
            ]
            if self.hold is not None:
                active = grip[2] and np.max(np.abs(vels)) < 0.015
                if not active:
                    self.integral.fill(0.0)
                if hold_action is None:
                    hold_action = (self.hold_state(refs[0]) @ self.hold).item()
                gain = 1000 * np.tanh(hold_action)
            if self.rng is not None:
                noise = self.rng.normal(size=(n, 6)) * SIGMA
        for i in range(n):
            ratio = (i + 1) / n
            if torque:
                ref, vel = refs[i], vels[i]
                x = self.state(ref, vel, accs[i], grip)
                cmd = x @ self.w
                if self.hold is not None:
                    if active:
                        self.integral += m.opt.timestep * (ref - self.q)
                        np.clip(self.integral, -0.00015, 0.00015, out=self.integral)
                    # Bounded, rate-limited projection of the learned action onto error history.
                    self.correction += 0.2 * (
                        np.clip(gain * self.integral, -0.045, 0.045) - self.correction
                    )
                    cmd += self.correction
                if self.rng is not None:
                    cmd += noise[i]
                self.avg = 0.97 * self.avg + 0.03 * (ref - self.q)
            elif self.mode == "pd_g":
                self.scratch.qpos[:] = d.qpos
                mj.mj_fwdPosition(m, self.scratch)
                mj.mj_fwdVelocity(m, self.scratch)
                cmd = refs[i] + self.scratch.qfrc_bias[:6] / self.kp
            else:
                cmd = refs[i]
            d.ctrl[:6] = cmd
            self.sim.set_gripper_target(old_grip + ratio * (env.grip_command - old_grip))
            self.sim.step()
            if torque:
                actual = d.actuator_force[:6]
                if self.record is not None:
                    self.record(x, cmd, ref - self.q, vel - self.v, actual - self.prev)
                self.prev[:] = actual
            if env._has_collision():
                env.collision = True
                break
