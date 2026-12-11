#!/bin/bash
# Praxis-1 on the Jetson Thor driving the SO-101 Bench Isaac Lab 3 sim on a laptop
# (hardware in the loop: the real policy server, a simulated arm, cameras and scene).
#
#   Thor:    ./scripts/serve_so101.sh                       # ws://<thor-ip>:8000/api/v1/session
#   Laptop:  THOR=<thor-ip> ./sim/run_praxis_hil.sh         # 1 episode, Isaac Sim window, 150 s
#            N=10 TIMEOUT=150 ./sim/run_praxis_hil.sh       # all 10 objects in tasks/praxis_mix.jsonl
#            ./sim/run_praxis_hil.sh --headless             # no window
#            ./sim/run_praxis_hil.sh --fast                 # FAST preset (2 steps, video guidance 1.0)
#            ./sim/run_praxis_hil.sh --latency_mode frozen  # sim pauses during each call
#
# Env:
#   BENCH_DIR   SO-101 Bench (Isaac Lab 3) checkout with scripts/praxis_eval.py
#   VENDOR      dir with positronic, websockets>=15 and Runway's so101_client.py
#               (as praxis_so101_client.py), installed with pip --no-deps --target
#   ISAAC_PY    python of the Isaac Lab 3 env
#   THOR, EPISODES, N, TIMEOUT (episode timeout, sim s), T (wall-clock kill, s)
# The dashboard (same page as the real arm) is at http://127.0.0.1:8780/.
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH_DIR=${BENCH_DIR:?set BENCH_DIR to the SO-101 Bench Isaac Lab 3 checkout}
VENDOR=${VENDOR:?set VENDOR to the vendored positronic + websockets dir}
ISAAC_PY=${ISAAC_PY:-~/miniconda3/envs/env_isaaclab/bin/python}

# Isaac Lab 3 opens the Isaac Sim window only with the Kit visualizer.
VIZ=(--viz kit)
for a in "$@"; do [ "$a" = "--headless" ] && VIZ=(); done

cd "$BENCH_DIR"
PYTHONPATH=$PWD/source/so101_bench:$VENDOR OMNI_KIT_ACCEPT_EULA=YES \
timeout "${T:-3600}" "$ISAAC_PY" -u scripts/praxis_eval.py --task So101Bench-Bin-v0 \
  --episodes_jsonl "${EPISODES:-$HERE/tasks/praxis_mix.jsonl}" \
  --praxis_url "ws://${THOR:?set THOR to the Thor IP}:8000/api/v1/session" \
  --num_episodes "${N:-1}" --episode_timeout_s "${TIMEOUT:-150}" \
  --camera_snapshot_stdin false --terminal_control_stdin false "${VIZ[@]}" "$@"
