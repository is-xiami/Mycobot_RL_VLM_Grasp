"""Simulation-only six-axis torque tracking. The gripper stays open."""

import hashlib
import json

import mujoco as mj
import numpy as np

from experiments import write_csv
from mycobot_rl_grasp import ARTIFACTS, load_config
from mycobot_rl_grasp.control.torque import inputs
from mycobot_rl_grasp.env.curriculum import CurriculumEnv, Task

OUT = ARTIFACTS / "experiments/torque_motion"
IMAGES = OUT
STEPS = 1500
DT = 0.002
MODES = ("pd", "pd_g", "ppo_torque")
# Training, validation and final test layouts have disjoint seeds.
DEMO = range(40001, 40097)
VALID = range(50001, 50009)
TEST = range(60001, 60065)
STD = np.array([0.014, 0.009, 0.008, 0.005, 0.005, 0.003])
_env = None


def init_worker():
    global _env
    if mj.__version__ != "3.3.1":
        raise RuntimeError("Use MuJoCo 3.3.1 as pinned in requirements.txt")
    _env = Plant()


def trajectory(start, goal):
    u = np.minimum((np.arange(STEPS) + 1) * DT / 2, 1)[:, None]
    return (
        start + (goal - start) * u**3 * (10 - 15 * u + 6 * u * u),
        (goal - start) * 15 * u**2 * (1 - u) ** 2,
    )


class Plant:
    def __init__(self):
        self.env = CurriculumEnv(load_config())
        self.s = self.env.mj
        self.m, self.d = self.s.model, self.s.data
        m = self.m
        for ids in (self.s.arm_act_ids, self.s.arm_qpos_adr, self.s.arm_dof_adr):
            np.testing.assert_array_equal(ids, np.arange(6))
        assert m.opt.timestep == DT and not m.body_gravcomp.any()
        np.testing.assert_allclose(m.actuator_forcerange[:6], np.tile([-3.0, 3.0], (6, 1)))
        np.testing.assert_allclose(m.actuator_gear[:6, 0], 1.0)
        self.original = [
            (p, p[:6].copy())
            for p in (
                m.actuator_gainprm,
                m.actuator_biasprm,
                m.actuator_biastype,
                m.actuator_ctrlrange,
            )
        ]
        self.scratch = mj.MjData(m)
        self.q = self.d.qpos[:6]
        self.v = self.d.qvel[:6]

    def reset(self, seed, torque, single=False):
        m = self.m
        for p, orig in self.original:
            p[:6] = orig
        self.env.reset(seed=seed, options={"task": Task("cube_red")})
        if single:
            pose = np.array([0.61, 0.68, -1.53, -0.71, 0.0, 2.18])
            self.s.reset(qpos=pose, settle_steps=600)
            mj.mj_forward(m, self.d)
            self.env.static_contacts = self.env._contact_pairs()
            self.env.goal_q = pose.copy()
            self.env.goal_q[1] = np.pi / 6
            tmp = mj.MjData(m)
            tmp.qpos[:] = self.d.qpos
            tmp.qpos[:6] = self.env.goal_q
            mj.mj_forward(m, tmp)
            site = self.s.tcp_site_id
            self.env.goal_pose = np.eye(4)
            self.env.goal_pose[:3, 3] = tmp.site_xpos[site]
            self.env.goal_pose[:3, :3] = tmp.site_xmat[site].reshape(3, 3)
        self.initial = np.concatenate(
            (self.d.qpos, self.d.qvel, self.d.ctrl, self.env.goal_q, self.env.goal_pose.ravel())
        )
        if torque:
            # Unit gain, no position or velocity bias, no external applied torque.
            m.actuator_gainprm[:6, 0] = 1.0
            m.actuator_biasprm[:6] = 0.0
            m.actuator_biastype[:6] = mj.mjtBias.mjBIAS_NONE
            m.actuator_ctrlrange[:6] = [-3.0, 3.0]
            self.d.ctrl[:6] = 0
            assert not np.any(self.d.qfrc_applied)
        return trajectory(self.q.copy(), self.env.goal_q)

    def gravity(self):
        self.scratch.qpos[:] = self.d.qpos
        mj.mj_fwdPosition(self.m, self.scratch)
        mj.mj_fwdVelocity(self.m, self.scratch)
        return self.scratch.qfrc_bias[:6]

    def advance(self, cmd):
        self.d.ctrl[:6] = cmd
        mj.mj_step(self.m, self.d)
        return self.env._has_collision()


def demo(seed):
    p = _env
    refs, vels = p.reset(seed, True)
    rng = np.random.default_rng(seed)
    x = []
    y = []
    for i, (ref, vel) in enumerate(zip(refs, vels)):
        # Offline expert only. Perturbed states improve coverage for feedback learning.
        if i % 5 == 0:
            for scale in (0.0, 1.0):
                q = p.q + rng.normal(size=6) * 0.002 * scale
                v = p.v + rng.normal(size=6) * 0.048 * scale
                x.append(inputs(q, v, ref, vel))
                y.append(
                    p.d.qfrc_bias[:6]
                    + [80, 60, 60, 50, 40, 25] * (ref - q)
                    + [0.65, 0.35, 0.30, 0.22, 0.25, 0.12] * (vel - v)
                )
        cmd = (
            p.d.qfrc_bias[:6]
            + [80, 60, 60, 50, 40, 25] * (ref - p.q)
            + [0.65, 0.35, 0.30, 0.22, 0.25, 0.12] * (vel - p.v)
        )
        if p.advance(cmd):
            raise RuntimeError(f"Expert collision on seed {seed}")
    return np.array(x), np.array(y), p.initial


def collect(pool):
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, initial = map(np.stack, zip(*pool.map(demo, DEMO, chunksize=1)))
    np.savez_compressed(OUT / "demos.npz", x=x, y=y, initial=initial, seeds=list(DEMO))
    print("expert samples", x.shape, y.shape, flush=True)


def behavior_clone():
    with np.load(OUT / "demos.npz") as data:
        x = data["x"].reshape(-1, 37)
        y = data["y"].reshape(-1, 6)
    # Least-squares BC of a Fourier-feature Gaussian actor's mean.
    w = np.linalg.solve(x.T @ x + 1.0e-4 * np.eye(x.shape[1]), x.T @ y)
    np.save(OUT / "bc.npy", w)
    print("BC torque RMSE", np.sqrt(((x @ w - y) ** 2).mean(0)), flush=True)
    return w


def rollout(args):
    seed, w, noisy = args
    p = _env
    refs, vels = p.reset(seed, True)
    noise = (
        np.random.default_rng(seed).normal(size=(STEPS, 6)) * STD if noisy else np.zeros((STEPS, 6))
    )
    x = np.empty((STEPS, len(w)))
    actions = np.empty((STEPS, 6))
    rewards = np.empty(STEPS)
    for i, (ref, vel) in enumerate(zip(refs, vels)):
        x[i] = inputs(p.q, p.v, ref, vel)
        actions[i] = x[i] @ w + noise[i]
        collision = p.advance(actions[i])
        err = p.q - ref
        dv = p.v - vel
        cost = 4.0e4 * (err @ err) + 2.0 * (dv @ dv) + 0.02 * (actions[i] @ actions[i])
        if i >= 1000:
            delta = p.d.site_xpos[p.s.tcp_site_id] - p.env.goal_pose[:3, 3]
            cost += 1.0e6 * (delta @ delta)
        rewards[i] = -min(cost, 10.0)
        if collision:
            rewards[i] -= 50
            break
    return x[: i + 1], actions[: i + 1], rewards[: i + 1], collision


def trial(seed, mode, w, single=False):
    p = _env
    torque = mode in ("ppo_torque", "bc_torque")
    refs, vels = p.reset(seed, torque, single)
    trace = []
    peak_speed = 0.0
    for i, (ref, vel) in enumerate(zip(refs, vels)):
        if torque:
            cmd = inputs(p.q, p.v, ref, vel) @ w
        elif mode == "pd_g":
            cmd = ref + p.gravity() / 120
        else:
            cmd = ref
        collision = p.advance(cmd)
        if torque and np.max(abs(p.d.actuator_force[:6] - cmd.clip(-3, 3))) > 1.0e-10:
            raise RuntimeError("Torque actuator mismatch")
        peak_speed = max(peak_speed, np.abs(p.v).max())
        if (i + 1) % 25 == 0 or collision:
            mj.mj_forward(p.m, p.d)
            pos, rot = p.env._errors()
            trace.append(
                np.r_[
                    (i + 1) * DT,
                    pos * 1000,
                    np.degrees(rot),
                    np.degrees(abs(p.v).max()),
                    p.q,
                    p.v,
                    cmd,
                ]
            )
        if collision:
            break
    trace = np.array(trace)
    if not np.isfinite(trace).all():
        raise ValueError("non-finite trace")
    tail = trace[-10:]
    ok = not collision and (tail[:, 2:4] <= 5).all()
    row = dict(
        seed=seed,
        method=mode,
        j2_deg_end=float(np.degrees(p.q[1])) if not collision else "",
        collision=int(collision),
        peak_deg_s=np.degrees(peak_speed),
        tcp_mm=tail[:, 1].mean() if not collision else "",
        rot_deg=tail[:, 2].mean() if not collision else "",
    )
    for mm in (0.5, 1, 2, 5):
        row[f"pass_{mm}mm"] = int(ok and (tail[:, 1] <= mm).all())
    return row, trace, p.initial.copy()


def paired(args):
    seed, w, bc, single = args
    results = [trial(seed, m, w, single) for m in MODES]
    results.append(trial(seed, "bc_torque", bc, single))
    for _, _, state in results[1:]:
        np.testing.assert_allclose(state, results[0][2], atol=1.0e-12, rtol=0)
    return results


def test(pool):
    w = np.load(OUT / "ppo_actor.npy")
    bc = np.load(OUT / "bc.npy")
    assert not np.array_equal(w, bc)
    rows = []
    traces = {}
    tasks = [(seed, w, bc, False) for seed in TEST] + [(31201, w, bc, True)]
    for k, result in enumerate(pool.imap(paired, tasks, chunksize=1)):
        for row, trace, initial in result:
            key = str(row["seed"])
            traces[key + "_initial"] = initial
            traces[key + "_" + row["method"]] = trace
            if k < len(TEST):
                rows.append(row)
        if k == len(TEST):
            write_csv(OUT / "j2_example.csv", [r[0] for r in result])
        elif (k + 1) % 8 == 0:
            print("paired tests", k + 1, flush=True)
    write_csv(OUT / "cases.csv", rows)
    np.savez_compressed(OUT / "test_traces.npz", **traces)
    hashes = {
        name: hashlib.sha256((OUT / name).read_bytes()).hexdigest()
        for name in ["bc.npy", "ppo_actor.npy", "demos.npz"]
    }
    (OUT / "test.json").write_text(
        json.dumps(
            dict(
                mujoco=mj.__version__,
                numpy=np.__version__,
                dt=DT,
                steps=STEPS,
                seeds=list(TEST),
                sha256=hashes,
            ),
            indent=2,
        )
    )
    shared = [s for s in TEST if not any(r["collision"] for r in rows if r["seed"] == s)]
    summary = []
    for mode in (*MODES, "bc_torque"):
        sub = [r for r in rows if r["method"] == mode]
        paired_rows = [r for r in sub if r["seed"] in shared]
        err = [r["tcp_mm"] for r in paired_rows]
        summary.append(
            dict(
                method=mode,
                n=len(sub),
                paired_n=len(shared),
                collisions=sum(r["collision"] for r in sub),
                **{f"pass_{mm}mm": sum(r[f"pass_{mm}mm"] for r in sub) for mm in (0.5, 1, 2, 5)},
                mean_mm=np.mean(err) if err else "",
                median_mm=np.median(err) if err else "",
                p95_mm=np.percentile(err, 95) if err else "",
                mean_deg=np.mean([r["rot_deg"] for r in paired_rows]) if err else "",
            )
        )
        print(summary[-1], flush=True)
    write_csv(OUT / "summary.csv", summary)
