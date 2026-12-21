"""Execute a Chinese zone or stack command in the curriculum's MuJoCo scene."""

from pathlib import Path
import re
import sys

import cv2
import mujoco
import numpy as np

from . import load_config
from .env.curriculum import Task
from .target import OBJECTS
from .pointcloud import backproject

COLORS = {"红": "cube_red", "绿": "cube_green", "蓝": "cube_blue"}
SEPARATOR = re.compile(r"(?:放置?|移|搬|叠放?|堆放?|夹取|抓取)(?:到|在|进|至)|置于|放上|[到至]")
ZONE = re.compile(r"蓝(?:色)?(?:目标)?(?:区域|区|托盘)")
VLM_ROOT = Path(__file__).resolve().parents[4] / "vlm_grasp_ws" / "src" / "mycobot_vlm_grasp"


def pick_name(text):
    matches = [name for color, name in COLORS.items() if color in text]
    if "苹果" in text:
        matches.append("apple")
    if len(matches) != 1:
        raise ValueError(f"需要在描述中指定唯一的抓取物或支撑物：{text}")
    return matches[0]


def parse_command(command):
    parts = SEPARATOR.split(command, maxsplit=1)
    subject = pick_name(parts[0])
    if len(parts) == 1:
        if any(word in command for word in ("放", "叠", "堆", "移到")):
            raise ValueError("无法判断放置目标")
        return Task(subject)
    place = parts[1]
    if ZONE.search(place):
        return Task(subject, "blue_zone")
    if any(word in place for word in ("块", "立方体")) and any(word in place for word in ("上", "顶")):
        return Task(subject, pick_name(place))
    raise ValueError("放置目标须为蓝区或某个方块的顶面")


def match_box(segmentation, bbox, geom_roles):
    """Associate a VLM box with a visible, named simulator instance."""
    height, width = segmentation.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, x2 = np.clip([x1, x2], 0, width)
    y1, y2 = np.clip([y1, y2], 0, height)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("VLM returned an empty bounding box")
    scores = []
    for geom, name in geom_roles.items():
        mask = (segmentation[..., 0] == geom) & (segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
        intersection = int(mask[y1:y2, x1:x2].sum())
        union = mask.sum() + (x2 - x1) * (y2 - y1) - intersection
        scores.append((intersection / union, name))
    scores.sort(reverse=True)
    score, name = scores[0]
    if score < 0.10 or (len(scores) > 1 and score - scores[1][0] < 0.03):
        raise ValueError("VLM bounding box did not match a unique visible scene instance")
    return name


def stack_top_from_depth(env, depth, segmentation, name, camera):
    geom = env.object_geoms[name]
    mask = (segmentation[..., 0] == geom) & (segmentation[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
    cloud, _ = backproject(depth, mask, env.mj.camera_intrinsics(camera), env.mj.camera_pose(camera))
    if len(cloud) < 30:
        raise ValueError("Too few RGB-D points on the selected support cube")
    top_z = float(np.percentile(cloud[:, 2], 95))
    top = cloud[np.abs(cloud[:, 2] - top_z) < 0.0015]
    if len(top) < 25:
        raise ValueError("No measurable horizontal top face on the selected support cube")
    (x, y), (width, height), yaw = cv2.minAreaRect(top[:, :2].astype(np.float32))
    if min(width, height) < 0.021 or max(width, height) > 0.036:
        raise ValueError("Selected surface does not have a visible cube-sized top face")
    angle = np.deg2rad(yaw)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([x, y, top_z])


def scene_rgbd(env, camera):
    with mujoco.Renderer(env.mj.model, height=env.mj.height, width=env.mj.width) as renderer:
        renderer.update_scene(env.mj.data, camera=camera)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render().copy()
    return rgb, depth, segmentation


def select_vlm_task(env, command, config):
    sys.path.insert(0, str(VLM_ROOT))
    from mycobot_vlm_grasp.vlm.vlm_client import BBOX_INSTRUCTIONS, VlmClient

    client = VlmClient(load_config(config))
    if not client.available:
        raise ValueError("VLM is disabled or its configured API key is unavailable")
    client.task_prompt = (
        "解析机械臂指令并定位两个视觉角色。pick 是要抓起的苹果或方块。"
        "place 是落点，可能是桌面上的蓝色区域，也可能是用顶面承托的另一块方块。"
        "对于叠放，place 的 bbox 必须框住支撑方块。对于区域放置，place 必须框住蓝色平面。"
        "仅要求抓取时 place 为 null。紧贴每个角色的可见轮廓。"
        '仅输出 JSON，格式为 {"pick":{"name":"名称","bbox":[x1,y1,x2,y2]},'
        '"place":{"name":"名称","bbox":[x1,y1,x2,y2]}}。'
        + BBOX_INSTRUCTIONS[client.bbox_format]
    )
    camera = "overview_cam"
    rgb, depth, segmentation = scene_rgbd(env, camera)
    selection = client.select_task(rgb, command)
    if selection is None or selection.pick is None:
        raise ValueError("VLM did not identify a pick object")
    pick_roles = {env.object_geoms[name]: name for name in OBJECTS}
    pick = match_box(segmentation, selection.pick.bbox, pick_roles)
    destination = None
    if selection.place is not None:
        roles = {**pick_roles, env.zone.id: "blue_zone"}
        destination = match_box(segmentation, selection.place.bbox, roles)
    if SEPARATOR.search(command) and destination is None:
        raise ValueError("VLM did not identify the instructed placement destination")
    task = Task(pick, destination)
    support = stack_top_from_depth(env, depth, segmentation, destination, camera) if task.kind == "stack" else None
    return task, support


def add_vision_args(parser):
    vision = parser.add_mutually_exclusive_group()
    vision.add_argument("--vlm", action="store_true", help="用在线 VLM 识别指令中的物体")
    vision.add_argument("--rgbd-support", action="store_true", help="离线解析指令，用 RGB-D 估计叠放顶面")
    parser.add_argument("--vlm-config", type=Path, default=VLM_ROOT / "configs/pipeline.yaml")


def prepare_command(env, args):
    env.reset(seed=args.seed, options={"task": Task("cube_red")})
    if args.vlm:
        task, support = select_vlm_task(env, args.command, args.vlm_config)
        grounding = "vlm_bbox_sim_instances_rgbd_support"
    else:
        task, support = parse_command(args.command), None
        grounding = "offline_text_sim_geometry"
        if args.rgbd_support and task.kind == "stack":
            camera = "overview_cam"
            _, depth, segmentation = scene_rgbd(env, camera)
            support = stack_top_from_depth(env, depth, segmentation, task.destination, camera)
            grounding = "offline_text_sim_instances_rgbd_support"
    return env.assign_task(task, support_estimate=support), grounding


def policy_steps(env, model, obs):
    total = 0.0
    while True:
        action = model.predict(obs, deterministic=True)[0]
        obs, reward, done, timeout, info = env.step(action)
        total += reward
        terminal = done or timeout
        yield terminal, {**info, "return": total}
        if terminal:
            return
