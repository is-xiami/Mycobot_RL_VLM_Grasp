from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml
from stable_baselines3.common.logger import configure
from stable_baselines3 import PPO

from mycobot_rl_grasp import load_config
from mycobot_rl_grasp.training_common import make_model, reward_to_go
from mycobot_rl_grasp.task_commands import match_box, parse_command, scene_rgbd, stack_top_from_depth
from mycobot_rl_grasp.ppo_training import checkpoint_rank, optimize_episode, reward_spread, validation_plateau
from mycobot_rl_grasp.env.curriculum import GAMMA, RELEASE_GRACE, CurriculumEnv, Phase, Task
from mycobot_rl_grasp.env.reach_pose import ARM_SCALE, GRIP_GOAL, OBS_FIELDS as REACH_FIELDS


class CurriculumTest(unittest.TestCase):
    def environment(self, course="grasp"):
        env = CurriculumEnv(load_config(), course=course)
        self.addCleanup(env.close)
        return env

    def test_legacy_grasp_config_inherits_missing_placement_rewards(self):
        cfg = load_config()
        default_reward = cfg["curriculum_reward"].copy()
        for key in ("aligned_hold_cost", "aligned_hold_cost_cap", "placement_gamma", "placement_step_penalty"):
            del cfg["curriculum_reward"][key]
        cfg["curriculum_reward"]["aligned_release_scale"] = 0.0
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            reward = load_config(path)["curriculum_reward"]
        self.assertEqual(reward, {**default_reward, "aligned_release_scale": 0.0})

    def test_reward_plateau_uses_five_trained_validation_batches(self):
        history = [{"iteration": i * 20, "mean_return": value}
                   for i, value in enumerate([-12., 2., 3., 2., 3., 2., 6.])]
        self.assertIsNone(reward_spread(history[:5]))
        self.assertEqual(reward_spread(history[:6]), 1.)
        self.assertEqual(reward_spread(history), 4.)

    def test_grasp_reward_plateau_requires_success_in_all_five_batches(self):
        history = [{"iteration": i * 20, "mean_return": -8., "success_rate": 0.}
                   for i in range(1, 6)]
        self.assertFalse(validation_plateau(history, "grasp", 0.5))
        for row in history:
            row.update(mean_return=7., success_rate=0.9)
        self.assertTrue(validation_plateau(history, "grasp", 0.5))
        history[0]["success_rate"] = 0.75
        self.assertFalse(validation_plateau(history, "grasp", 0.5))

    def test_command_distinguishes_the_blue_zone_from_the_blue_cube(self):
        self.assertEqual(parse_command("把红色方块放到蓝色区域"), Task("cube_red", "blue_zone"))
        self.assertEqual(parse_command("把红色方块放到蓝色方块上"), Task("cube_red", "cube_blue"))
        self.assertEqual(parse_command("夹取红色方块到绿色方块上"), Task("cube_red", "cube_green"))
        self.assertEqual(parse_command("把绿色方块叠到蓝色方块顶面"), Task("cube_green", "cube_blue"))
        with self.assertRaises(ValueError):
            parse_command("把红色方块放到红色方块上")

    def test_returns_do_not_cross_trajectory_boundaries(self):
        values = reward_to_go({"reward": [1, 2, 3], "terminated": [False, True, False],
                               "truncated": [False, False, True]})
        np.testing.assert_allclose(values[:, 0], [1 + GAMMA * 2, 2, 3])

    def test_random_scenario_changes_task_and_is_reproducible(self):
        env = self.environment("place")
        obs, first = env.reset(seed=12003)
        task = env.task
        _, second = env.reset(seed=12004, options={"exclude_task": task})
        self.assertNotEqual(env.task.pick, task.pick)
        self.assertNotEqual(env.task.destination, task.destination)
        self.assertNotEqual(first["observed_positions"], second["observed_positions"])
        replay, info = env.reset(seed=12003)
        self.assertEqual(task, env.task)
        self.assertEqual(first["observed_positions"], info["observed_positions"])
        np.testing.assert_array_equal(obs, replay)
        kinds = set()
        for _ in range(30):
            next_task = env.sample_task(task)
            self.assertNotEqual(next_task.pick, task.pick)
            self.assertNotEqual(next_task.destination, task.destination)
            kinds.add(next_task.kind)
            task = next_task
        self.assertEqual(kinds, {"zone", "stack"})

    def test_placement_checkpoint_rank_preserves_both_targets(self):
        def result(zone, stack):
            return {"by_task": {"zone": {"success": zone, "episodes": 4},
                                "stack": {"success": stack, "episodes": 8}},
                    "success_rate": (zone + stack) / 12, "mean_return": 0.}

        self.assertGreater(checkpoint_rank(result(2, 2), "place"), checkpoint_rank(result(0, 7), "place"))

    def test_placement_updates_preserve_grasp_and_use_consistent_log_probs(self):
        from mycobot_rl_grasp.placement_policy import PLACE, PICK, GAP, MARGIN, PlacementPolicy

        torch.set_num_threads(1)
        grasp = self.environment()
        place = self.environment("place")
        old = make_model(grasp, 41).policy
        new = make_model(place, 42, policy=PlacementPolicy,
                         policy_options={"support_conditioned_gripper": True}).policy
        missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(all(k.startswith("placement_") for k in missing))
        obs, _ = place.reset(seed=58230, options={"task": Task("cube_red", "blue_zone")})
        x = torch.as_tensor(obs).unsqueeze(0)
        held = x.clone()
        held[:, PICK], held[:, PLACE], held[:, GAP], held[:, MARGIN] = 0., 1., 0.07, 0.02
        aligned = held.clone()
        aligned[:, GAP] = 0.04
        self.assertLess(new.get_distribution(held).distribution.stddev[0, -1],
                        new.get_distribution(aligned).distribution.stddev[0, -1])
        actions, _, sampled_log_prob = new(held)
        _, evaluated_log_prob, entropy = new.evaluate_actions(held, actions)
        torch.testing.assert_close(sampled_log_prob, evaluated_log_prob)
        self.assertTrue(torch.isfinite(entropy).all())
        arm_before = new.action_net.weight.detach().clone()
        grasp_before = old.get_distribution(x).distribution.mean.detach().clone()
        new.optimizer.zero_grad()
        loss = -evaluated_log_prob.mean()
        loss.backward()
        new.optimizer.step()
        torch.testing.assert_close(new.action_net.weight, arm_before, rtol=0, atol=0)
        torch.testing.assert_close(new.get_distribution(x).distribution.mean, grasp_before, rtol=0, atol=0)

    def test_gripper_authority_follows_the_placement_tolerance(self):
        from mycobot_rl_grasp.placement_policy import GAP, GRIP, MARGIN, PICK, PLACE, PlacementPolicy

        place = self.environment("place")
        model = make_model(place, 42, policy=PlacementPolicy,
                           policy_options={"support_conditioned_gripper": True})
        obs, _ = place.reset(seed=58230, options={"task": Task("cube_red", "cube_green")})
        base = torch.as_tensor(obs).unsqueeze(0).clone()
        base[:, PICK], base[:, PLACE], base[:, GAP], base[:, GRIP] = 0., 1., 0.04, 0.2
        near = base.clone()
        near[:, MARGIN] = -0.015  # 1.5 mm 边沿错位，仍应允许完全张开
        far = base.clone()
        far[:, MARGIN] = -0.08
        self.assertGreater(model.policy.get_distribution(near).distribution.stddev[0, -1],
                           model.policy.get_distribution(far).distribution.stddev[0, -1])

    def test_destination_does_not_change_grasp_observations(self):
        grasp = self.environment()
        place = self.environment("place")
        a, _ = grasp.reset(seed=58230, options={"task": Task("cube_red")})
        b, _ = place.reset(seed=58230, options={"task": Task("cube_red", "cube_green")})
        np.testing.assert_array_equal(a, b)

    def test_residual_actor_checkpoint_transfers_to_placement(self):
        from mycobot_rl_grasp.placement_policy import ResidualPlacementPolicy
        from mycobot_rl_grasp.residual_actor import ResidualActorPolicy, ResidualBlock

        torch.set_num_threads(1)
        env = self.environment()
        obs, _ = env.reset(seed=58230, options={"task": Task("cube_red")})
        for options, value_width in (({}, 128), ({"residual_critic": True}, 256)):
            with self.subTest(value_width=value_width):
                model = make_model(env, 41, policy=ResidualActorPolicy, policy_options=options)
                self.assertEqual(model.policy.action_net.in_features, 256)
                self.assertEqual(model.policy.value_net.in_features, value_width)
                if value_width == 256:
                    self.assertIsInstance(model.policy.mlp_extractor.value_net[-1], ResidualBlock)
                with TemporaryDirectory() as directory:
                    checkpoint = Path(directory) / "checkpoint.zip"
                    model.save(checkpoint)
                    reloaded = PPO.load(checkpoint, device="cpu")
                placement = make_model(self.environment("place"), 42, policy=ResidualPlacementPolicy,
                                       policy_options=reloaded.policy_kwargs)
                missing, unexpected = placement.policy.load_state_dict(reloaded.policy.state_dict(), strict=False)
                self.assertFalse(unexpected)
                self.assertTrue(all(name.startswith("placement_") for name in missing))
                np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0],
                                              placement.predict(obs, deterministic=True)[0])

    def test_goal_switch_has_no_progress_credit_and_closes_gripper_goal(self):
        env = self.environment()
        before, _ = env.reset(seed=78234, options={"task": Task("cube_red")})
        goal = env.goal_pose.copy()

        def switch(_):
            env._set_goal(Phase.HELD_RETURN, env.home_pose, env.home_q)
            return False, "", 0.

        with patch.object(env, "_apply_action"), patch.object(env, "_advance", side_effect=switch):
            after, _, done, _, info = env.step(np.zeros(7))
        self.assertFalse(done)
        self.assertFalse(np.array_equal(goal, env.goal_pose))
        self.assertLessEqual(info["reward_terms"]["progress"], 0)
        # 阶段切换本身不产生进度奖励，但搬运阶段的夹爪目标必须是闭合。
        self.assertEqual(after[GRIP_GOAL], np.float32(-1.))

    def test_opening_cost_is_bounded_and_allows_aligned_release(self):
        env = self.environment("place")
        env.reset(seed=58230, options={"task": Task("cube_red", "blue_zone")})
        opening = np.r_[np.zeros(6), 1.]
        with patch.object(env, "_support_geometry", return_value=(0.002, 0.005)):
            self.assertEqual(env._opening_cost(Phase.PLACE, opening), 0.)
            total = sum(env._opening_cost(Phase.ABOVE_SUPPORT, opening) for _ in range(20))
        self.assertAlmostEqual(total, -env.reward_config["unsupported_open_cost_cap"])

    def test_placement_time_cost_does_not_reward_delaying_an_identical_failure(self):
        env = self.environment("place")
        cost = env.reward_config["placement_step_penalty"]
        gamma = env.gamma
        penalty = env.reward_config["failure_penalty"]
        delay = 100
        delayed_return = -sum(cost * gamma ** t for t in range(delay)) - gamma ** delay * penalty
        self.assertLess(delayed_return, -penalty)

    def test_terminal_failure_penalties(self):
        env = self.environment("place")
        env.reset(seed=58230, options={"task": Task("cube_red", "blue_zone")})
        env.collision = True
        with patch.object(env, "_apply_action"):
            _, _, done, truncated, info = env.step(np.zeros(7))
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertEqual(info["failure"], "collision")
        self.assertEqual(info["reward_terms"]["outcome"], -env.reward_config["collision_penalty"])
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(7))
        for phase, reason in ((Phase.HELD_RETURN, "dropped_in_transport"),
                              (Phase.EMPTY_RETURN, "dropped_after_placement")):
            env.reset(seed=58230, options={"task": Task("cube_red", "blue_zone")})
            env._set_goal(phase, env.home_pose, env.home_q)
            with patch.object(env, "_apply_action"), \
                    patch.object(env, "_supported", return_value=False), \
                    patch.object(env, "_support_geometry", return_value=(-0.02, 0.03)):
                for _ in range(RELEASE_GRACE):
                    _, _, done, _, info = env.step(np.zeros(7))
                    if done:
                        break
            self.assertTrue(done)
            self.assertEqual(info["failure"], reason)
            self.assertEqual(info["reward_terms"]["outcome"], -env.reward_config["failure_penalty"])

    def test_fingers_do_not_break_support_contact(self):
        env = self.environment("place")
        env.reset(seed=58230, options={"task": Task("cube_red", "blue_zone")})
        finger = next(iter(env.fingers))
        with patch.object(env, "_support_geometry", return_value=(0.004, 0.001)):
            # 松爪瞬间手指仍贴着方块，这不应被当成“没有支撑”。
            self.assertTrue(env._supported({env.support_geom, finger}))
            self.assertFalse(env._supported({env.support_geom, env.object_geoms["cube_green"]}))
            self.assertFalse(env._supported({finger}))

    def test_placement_tolerance_accepts_a_small_overhang(self):
        env = self.environment("place")
        env.reset(seed=58230, options={"task": Task("cube_red", "cube_green")})
        opening = np.r_[np.zeros(6), 1.]
        with patch.object(env, "_support_geometry", return_value=(-0.003, 0.004)):
            env.best_aligned_release = 0.
            self.assertTrue(env._supported({env.support_geom}))
            self.assertEqual(env._opening_cost(Phase.PLACE, opening), 0.)
            self.assertGreater(env._aligned_release_progress(), 0.)
            self.assertLess(env._late_hold_cost(Phase.PLACE, -opening), 0.)
        with patch.object(env, "_support_geometry", return_value=(-0.02, 0.004)):
            self.assertFalse(env._supported({env.support_geom}))
            self.assertLess(env._opening_cost(Phase.PLACE, opening), 0.)

    def test_retreat_tolerates_a_small_nudge_before_failing(self):
        env = self.environment("place")
        env.reset(seed=58230, options={"task": Task("cube_red", "blue_zone")})
        env._set_goal(Phase.RETREAT, env.home_pose, env.home_q)
        with patch.object(env, "_apply_action"), \
                patch.object(env, "_supported", return_value=True), \
                patch.object(env, "_support_geometry", return_value=(-0.001, 0.001)):
            _, _, done, _, _ = env.step(np.zeros(7))
            self.assertFalse(done)
        with patch.object(env, "_apply_action"), \
                patch.object(env, "_supported", return_value=False), \
                patch.object(env, "_support_geometry", return_value=(-0.02, 0.03)):
            for _ in range(RELEASE_GRACE):
                _, _, done, _, info = env.step(np.zeros(7))
                if done:
                    break
        self.assertTrue(done)
        self.assertEqual(info["failure"], "dropped_after_placement")

    def test_stack_placement_ignores_finger_contact_with_support_cube(self):
        env = self.environment("place")
        env.reset(seed=58230, options={"task": Task("cube_red", "cube_green")})
        finger = next(iter(env.fingers))
        pair = tuple(sorted((finger, env.support_geom)))
        env.static_contacts.discard(pair)
        env._set_goal(Phase.PLACE, env.goal_pose, env.goal_q)
        with patch.object(env, "_contact_pairs", return_value={pair}):
            self.assertFalse(env._has_collision())
        env._set_goal(Phase.LIFT, env.goal_pose, env.goal_q)
        with patch.object(env, "_contact_pairs", return_value={pair}):
            self.assertTrue(env._has_collision())

    def test_one_scenario_per_optimization_including_short_episode(self):
        torch.set_num_threads(1)
        env = self.environment()
        model = make_model(env, 41, update_epochs=1)
        model.set_logger(configure(format_strings=[]))
        arm_weight = model.policy.action_net.weight[:6].detach().clone()
        arm_bias = model.policy.action_net.bias[:6].detach().clone()
        std = model.policy.log_std[:6].detach().clone()
        with patch.object(env, "reset", wraps=env.reset) as reset, \
                patch.object(env, "_advance", return_value=(False, "collision", 0.)), \
                patch.object(model, "train", wraps=model.train) as update:
            result = optimize_episode(model, env, 12003, warmup=True)
        torch.testing.assert_close(model.policy.action_net.weight[:6], arm_weight, rtol=0, atol=0)
        torch.testing.assert_close(model.policy.action_net.bias[:6], arm_bias, rtol=0, atol=0)
        torch.testing.assert_close(model.policy.log_std[:6], std, rtol=0, atol=0)
        self.assertEqual((reset.call_count, update.call_count, result["length"], model.num_timesteps), (1, 1, 1, 1))
        self.assertEqual(result["layout_seed"], 12003)
        self.assertAlmostEqual(sum(result["reward_terms"].values()), result["return"])
        self.assertEqual(model.rollout_buffer.buffer_size, 1)

    def test_table_collision_is_not_exempted_near_pick_target(self):
        env = self.environment()
        env.reset(seed=58230, options={"task": Task("cube_red")})
        finger = next(iter(env.fingers))
        pair = tuple(sorted((finger, env.table_geom)))
        env.static_contacts.add(pair)
        with patch.object(env, "_contact_pairs", return_value={pair}):
            self.assertTrue(env._has_collision())
        intended = tuple(sorted((finger, env.target_geom)))
        with patch.object(env, "_contact_pairs", return_value={intended}):
            self.assertFalse(env._has_collision())

    def test_unified_place_accepts_table_zone_and_stack_then_empty_return(self):
        for destination in ("blue_zone", "cube_green"):
            with self.subTest(destination=destination):
                env = self.environment("place")
                env.reset(seed=58230, options={"task": Task("cube_red", destination)})
                closing = release = False
                while True:
                    phase = env.phase
                    _, q = env.tracking_target()
                    if phase == Phase.PICK:
                        closing = closing or env._errors()[0] < 0.009
                    if phase == Phase.PLACE:
                        release = release or env._errors()[0] < 0.004
                    grip = 1.
                    if phase == Phase.PICK and closing:
                        grip = -0.9
                    elif phase in (Phase.LIFT, Phase.HELD_RETURN, Phase.ABOVE_SUPPORT):
                        grip = -0.5
                    elif phase == Phase.PLACE and not release:
                        grip = -0.3
                    action = np.r_[np.clip((q - env.command) / ARM_SCALE, -0.6, 0.6), grip]
                    _, _, done, _, info = env.step(action)
                    if done:
                        break
                self.assertTrue(info["success"] and info["placed"] and info["final_home"], info)
                self.assertEqual(info["reward_terms"]["outcome"], env.reward_config["place_home_success"])

    def test_stack_rgbd_target_binds_same_scene(self):
        env = self.environment("place")
        env.reset(seed=58230, options={"task": Task("cube_red")})
        _, depth, seg = scene_rgbd(env, "overview_cam")
        target = "cube_green"
        geom = env.object_geoms[target]
        ys, xs = np.where(seg[..., 0] == geom)
        bbox = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        self.assertEqual(match_box(seg, bbox, {i: n for n, i in env.object_geoms.items()}), target)
        estimate = stack_top_from_depth(env, depth, seg, target, "overview_cam")
        q = env.mj.get_arm_qpos()
        obs = env.assign_task(Task("cube_red", target), support_estimate=estimate)
        np.testing.assert_array_equal(q, env.mj.get_arm_qpos())
        _, top, _ = env._support_frame()
        np.testing.assert_allclose(estimate[1], top, atol=0.002)
        offset = sum(REACH_FIELDS.values())
        np.testing.assert_array_equal(obs[offset:offset + 2], [1, 0])
