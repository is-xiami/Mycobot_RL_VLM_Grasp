"""MuJoCo curriculum for myCobot 280 M5 grasping, placing and stacking."""


from __future__ import annotations

from pathlib import Path

import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PKG_ROOT.parents[1] / "artifacts"


def load_config(path: str | Path | None = None) -> dict:
    default_path = PKG_ROOT / "configs" / "rl.yaml"
    with default_path.open(encoding="utf-8") as f:
        defaults = yaml.safe_load(f)
    if not path:
        return defaults
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # A grasp checkpoint may carry a snapshot from before placement rewards existed.
    cfg["curriculum_reward"] = {**defaults["curriculum_reward"], **cfg.get("curriculum_reward", {})}
    return cfg
