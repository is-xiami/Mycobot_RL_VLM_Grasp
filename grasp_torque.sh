#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/src/mycobot_rl_grasp"
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mycobot-motion-mpl}"
py="${MYCOBOT_PYTHON:-$HOME/anaconda3/envs/vlm_grasp/bin/python}"
if [[ ! -x "$py" ]]; then py=python3; fi
if [[ "${1:-}" == demo ]]; then
    shift
    exec "$py" -m mycobot_rl_grasp.main --servo torque "$@"
fi
export MUJOCO_GL=egl
exec "$py" -u -m experiments.grasp_torque "$@"
