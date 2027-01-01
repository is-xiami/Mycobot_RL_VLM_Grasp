#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/src/mycobot_rl_grasp"
unset PYTHONPATH
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mycobot-motion-mpl}"
py="${MYCOBOT_PYTHON:-$HOME/anaconda3/envs/vlm_grasp/bin/python}"
if [[ ! -x "$py" ]]; then py=python3; fi
exec "$py" -m experiments.legacy.compare_motion "$@"
