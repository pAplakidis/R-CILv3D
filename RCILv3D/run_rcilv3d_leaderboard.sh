#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LEADERBOARD_ROOT="${LEADERBOARD_ROOT:-/home/pavlos/Dev/leaderboard}"
export SCENARIO_RUNNER_ROOT="${SCENARIO_RUNNER_ROOT:-/home/pavlos/Dev/scenario_runner}"
export CARLA_ROOT="${CARLA_ROOT:-/home/pavlos/CARLA_0.9.16}"

: "${TEAM_CONFIG:?Set TEAM_CONFIG to RCILv3D ONNX model path}"

PYTHON="${LEADERBOARD_ROOT}/venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

export TEAM_AGENT="${SCRIPT_DIR}/leaderboard_rcilv3d_agent.py"
export ROUTES="${ROUTES:-${LEADERBOARD_ROOT}/data/routes_devtest.xml}"
export ROUTES_SUBSET="${ROUTES_SUBSET:-0}"
export REPETITIONS="${REPETITIONS:-1}"
export DEBUG_CHALLENGE="${DEBUG_CHALLENGE:-1}"
export CHALLENGE_TRACK_CODENAME="${CHALLENGE_TRACK_CODENAME:-SENSORS}"
export CHECKPOINT_ENDPOINT="${CHECKPOINT_ENDPOINT:-${SCRIPT_DIR}/leaderboard_results.json}"
export DEBUG_CHECKPOINT_ENDPOINT="${DEBUG_CHECKPOINT_ENDPOINT:-${SCRIPT_DIR}/leaderboard_live_results.txt}"
export RECORD_PATH="${RECORD_PATH:-}"
export RESUME="${RESUME:-}"

export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla:${SCENARIO_RUNNER_ROOT}:${LEADERBOARD_ROOT}:${PYTHONPATH:-}"

exec "${PYTHON}" "${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py" \
  --routes="${ROUTES}" \
  --routes-subset="${ROUTES_SUBSET}" \
  --repetitions="${REPETITIONS}" \
  --track="${CHALLENGE_TRACK_CODENAME}" \
  --checkpoint="${CHECKPOINT_ENDPOINT}" \
  --debug-checkpoint="${DEBUG_CHECKPOINT_ENDPOINT}" \
  --agent="${TEAM_AGENT}" \
  --agent-config="${TEAM_CONFIG}" \
  --debug="${DEBUG_CHALLENGE}" \
  --record="${RECORD_PATH}" \
  --resume="${RESUME}"
