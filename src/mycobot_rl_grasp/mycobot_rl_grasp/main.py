"""Load a trained PPO policy and watch it execute a command in MuJoCo."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time


WORKSPACE = Path(__file__).resolve().parents[3]
IMAGES = Path(__file__).resolve().parents[1] / "images"
DEFAULT_COMMAND = "夹取绿色方块到蓝色方块上"
DEFAULT_MODEL = WORKSPACE / "artifacts/ppo_place/checkpoint.zip"
DEFAULT_SEED = 17817793431980481810
# 阶段结束时的过程图，命名沿用 vlm_grasp 的“序号_含义.png”习惯。
STAGE_SHOTS = {
    "approach": "02_above_target.png",
    "pick": "03_grasped.png",
    "lift": "04_lifted.png",
    "held_return": "05_carry_home.png",
    "above_support": "06_above_support.png",
    "place": "07_released.png",
    "retreat": "08_retreated.png",
}

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def save_frame(env, directory, name):
    """保存一张过程图，返回写入路径。"""
    from PIL import Image
    from mycobot_rl_grasp.task_commands import scene_rgbd

    rgb, _, _ = scene_rgbd(env, "overview_cam")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    Image.fromarray(rgb).save(path)
    print(f"[图片] {path}", flush=True)
    return path


def play(viewer, env, model, obs, grounding, args):
    from mycobot_rl_grasp.task_commands import policy_steps

    images = args.images_dir if args.images else None
    phase = None
    wall_start = time.monotonic()
    sim_start = env.mj.data.time
    steps = policy_steps(env, model, obs)
    if images is not None:
        save_frame(env, images, "01_scene.png")
    while viewer is None or viewer.is_running():
        terminal, info = next(steps)
        if info["next_stage"] != phase:
            # 阶段刚结束时截图，画面正对应这一段的完成状态。
            if images is not None and phase in STAGE_SHOTS:
                save_frame(env, images, STAGE_SHOTS[phase])
            phase = info["next_stage"]
            print(f"[阶段] 第 {env.elapsed} 步  {phase}  累计奖励 {info['return']:.3f}", flush=True)
        if viewer is not None:
            viewer.sync()
        if terminal:
            result = {**info, "command": args.command, "seed": args.seed, "grounding": grounding,
                      "checkpoint": str(args.model.resolve()), "steps": env.elapsed,
                      "arm_servo": args.servo}
            if images is not None:
                save_frame(env, images, "09_finished.png")
                result["images"] = str(images.resolve())
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            if viewer is not None and args.hold:
                print("[窗口] 回合结束，关闭窗口退出。", flush=True)
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.03)
            return int(not info["success"])
        if viewer is not None:
            target_time = wall_start + (env.mj.data.time - sim_start) / args.speed
            while viewer.is_running() and (delay := target_time - time.monotonic()) > 0:
                time.sleep(min(delay, 0.05))
    print("[窗口] 已结束播放。", flush=True)
    return 130


def main(argv=None):
    from mycobot_rl_grasp.task_commands import add_vision_args
    from mycobot_rl_grasp import load_config
    from mycobot_rl_grasp.env.controlled import ControlledEnv
    from mycobot_rl_grasp.control.torque import HOLD, MODEL as torque_model
    from stable_baselines3 import PPO

    parser = argparse.ArgumentParser(description="加载 PPO 权重，在 MuJoCo 中展示一次指令回合")
    parser.add_argument("--command", default=DEFAULT_COMMAND, help="中文抓取、蓝区放置或叠放指令")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="PPO 权重 ZIP 文件")
    parser.add_argument("--servo", choices=("pd", "pd_g", "torque"),
                        default="torque" if torque_model.is_file() else "pd",
                        help="六轴底层控制。默认优先加载抓放力矩 PPO，pd 为原位置伺服，pd_g 加重力前馈")
    parser.add_argument("--config", type=Path, help="仿真配置，默认优先用权重同目录的 config.yaml")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="场景种子")
    parser.add_argument("--speed", type=float, default=1., help="窗口播放倍率，例如 0.5")
    parser.add_argument("--viewer", action=argparse.BooleanOptionalAction, default=True, help="显示 MuJoCo 窗口")
    parser.add_argument("--hold", action=argparse.BooleanOptionalAction, default=True, help="结束后保留窗口")
    parser.add_argument("--images", action=argparse.BooleanOptionalAction, default=False,
                        help="把各阶段的过程图保存到 images 目录")
    parser.add_argument("--images-dir", type=Path, default=IMAGES, help="过程图输出目录")
    add_vision_args(parser)
    args = parser.parse_args(argv)
    if not args.model.is_file():
        parser.error(f"找不到权重 {args.model}")
    if args.servo == "torque" and not torque_model.is_file():
        parser.error("缺少抓放力矩权重，请先从工作空间运行 ./grasp_torque.sh --stage train")
    if args.seed < 0:
        parser.error("--seed 必须是非负整数")
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed 必须是有限的正数")
    if args.viewer and sys.platform.startswith("linux"):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            parser.error("当前会话没有图形显示。请在桌面终端运行，或使用 --no-viewer")
        import glfw

        if not glfw.init():
            parser.error("GLFW 无法连接图形桌面。请在本机桌面终端运行，或使用 --no-viewer")
        glfw.terminate()

    from mycobot_rl_grasp.task_commands import prepare_command

    adjacent_config = args.model.with_name("config.yaml")
    config = args.config or (adjacent_config if adjacent_config.is_file() else None)
    model = PPO.load(args.model, device="cpu")
    env = ControlledEnv(load_config(config), servo=args.servo)
    print(f"[底层] {args.servo}" + (f"  {torque_model}" if args.servo == "torque" else ""), flush=True)
    if env.servo.hold is not None:
        print(f"[持物调节] {HOLD}", flush=True)
    try:
        if (model.observation_space.shape != env.observation_space.shape
                or model.action_space.shape != env.action_space.shape):
            parser.error("权重的观测或动作维度与当前仿真不匹配")
        obs, grounding = prepare_command(env, args)
        print(f"[回合] {args.command}  种子 {args.seed}\n[权重] {args.model.resolve()}", flush=True)
        if not args.viewer:
            return play(None, env, model, obs, grounding, args)

        import mujoco
        import mujoco.viewer

        with mujoco.viewer.launch_passive(env.mj.model, env.mj.data) as viewer:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = [0.15, 0., 0.80]
                viewer.cam.distance = 0.95
                viewer.cam.azimuth = 135.
                viewer.cam.elevation = -25.
            viewer.sync()
            return play(viewer, env, model, obs, grounding, args)
    except KeyboardInterrupt:
        return 130
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
