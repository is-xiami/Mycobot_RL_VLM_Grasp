"""Fork an actual successful grasp into three identical-start payload motions."""

import hashlib
from collections import Counter

import mujoco as mj
import numpy as np

from experiments.torque_motion import DT, STEPS, trajectory
from mycobot_rl_grasp.env.curriculum import CONTACT_GRACE

METHODS = ("pd", "pd_g", "torque")
LIMITS = (0.5, 1, 2, 5)
STATE = mj.mjtState.mjSTATE_INTEGRATION


def target(home, index):
    # Match target joint angles across all four objects within a layout block.
    rng = np.random.default_rng(610000 + index)
    a, b, c = rng.uniform([-0.98, -0.28, 0.04], [-0.50, 0.18, 0.24])
    return home + np.array([a, b, c, -b - c, 0, 0])


def metrics(trace, failure):
    if not np.isfinite(trace).all():
        raise ValueError("Non-finite motion trace")
    tail = trace[-10:]
    held = not failure and len(tail) == 10 and bool(tail[:, 4].all())
    stable = held and (tail[:, 2:4] <= 5).all()
    return dict(
        held=int(held),
        failure=failure or ("" if held else "unstable_grip"),
        tcp_mm=float(tail[:, 1].mean()) if held else "",
        **{f"pass_{mm}mm": int(stable and (tail[:, 1] <= mm).all()) for mm in LIMITS},
    )


def transfer(env, path, goal_pos, goal_rot):
    m, d = env.mj.model, env.mj.data
    start_time = d.time
    trace = []
    missing = 0
    failure = ""
    n = env.physics_steps
    for i in range(0, len(path[0]), n):
        env.servo.track(env, env.grip_command, *(x[i : i + n] for x in path))
        mj.mj_forward(m, d)
        pose = env.mj.tcp_pose()
        error = np.linalg.norm(pose[:3, 3] - goal_pos) * 1000
        angle = np.arccos(np.clip((np.trace(goal_rot.T @ pose[:3, :3]) - 1) / 2, -1, 1))
        contact = env.bilateral_contact()
        missing = 0 if contact else missing + 1
        height = env._lift_height()
        trace.append(
            [
                d.time - start_time,
                error,
                np.degrees(angle),
                np.degrees(abs(env.servo.v).max()),
                float(contact),
                height,
            ]
        )
        if env.collision:
            failure = "collision"
            break
        if height < 0.012 or missing >= CONTACT_GRACE:
            failure = "dropped"
            break
    trace = np.array(trace)
    return metrics(trace, failure), trace


def reference(env, goal_index):
    m, d = env.mj.model, env.mj.data
    start = env.servo.q.copy()
    goal = target(env.home_q, goal_index)
    refs, vels = trajectory(start, goal)
    u = np.minimum((np.arange(STEPS) + 1) * DT / 2, 1)[:, None]
    accs = (goal - start) * 15 * u * (1 - u) * (1 - 2 * u)
    fk = mj.MjData(m)
    fk.qpos[:] = d.qpos
    fk.qpos[:6] = goal
    mj.mj_forward(m, fk)
    site = env.mj.tcp_site_id
    pos = fk.site_xpos[site]
    rot = fk.site_xmat[site].reshape(3, 3)
    return (refs, vels, accs), pos, rot


def compare(env, seed, goal_index):
    m, d = env.mj.model, env.mj.data
    servo = env.servo
    if not env.bilateral_contact() or env._lift_height() < 0.012:
        raise RuntimeError("Cannot start loaded motion without a held object")
    state = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, state, STATE)
    prev, avg = servo.prev.copy(), servo.avg.copy()
    path, pos, rot = reference(env, goal_index)
    goal = path[0][-1]
    initial = np.concatenate((d.qpos, d.qvel, d.qacc_warmstart, d.ctrl[6:], goal))
    trials = []
    for mode in METHODS:
        servo.restore()
        servo.mode = mode
        mj.mj_setState(m, d, state, STATE)
        servo.begin(env.physics_steps)
        servo.prev[:], servo.avg[:] = prev, avg
        # Restore the solver warm start even after begin() called mj_forward.
        mj.mj_setState(m, d, state, STATE)
        d.ctrl[:6] = prev if mode == "torque" else servo.q
        mj.mj_fwdPosition(m, d)
        env.collision = False
        actual = np.concatenate((d.qpos, d.qvel, d.qacc_warmstart, d.ctrl[6:], goal))
        np.testing.assert_array_equal(initial, actual)
        row, trace = transfer(env, path, pos, rot)
        trials.append(
            (
                dict(
                    seed=seed,
                    pick=env.task.pick,
                    method=mode,
                    start_sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                    **{f"goal_q{j+1}": q for j, q in enumerate(goal)},
                    **row,
                ),
                trace,
            )
        )
    return trials


def matched(sources, rows):
    starts = {r["seed"]: r["pick"] for r in sources if int(r["success"])}
    if len(rows) != len(starts) * len(METHODS):
        raise ValueError("Incomplete motion evaluation")
    paired = set()
    for seed, obj in starts.items():
        trial = [r for r in rows if r["seed"] == seed]
        if (
            Counter(r["method"] for r in trial) != Counter(METHODS)
            or len({r["start_sha256"] for r in trial}) != 1
            or any(r["pick"] != obj for r in trial)
        ):
            raise ValueError(f"Unmatched controllers at seed {seed}")
        if all(int(r["held"]) for r in trial):
            paired.add(seed)
    return paired
