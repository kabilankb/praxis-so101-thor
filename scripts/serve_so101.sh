#!/bin/bash
# Praxis-1 SO-101 policy server on Jetson Thor, in tmux session "praxisserve".
#
#   ./scripts/serve_so101.sh          # start (ws://<thor-ip>:8000/api/v1/session)
#   ./scripts/serve_so101.sh --stop
#
# Routed experts run as NVFP4 on SM110. The first start packs them into
# checkpoints/nvfp4-cache (minutes); later starts load the cache. The compile
# cache under outputs/compile_cache keeps the kernels across restarts.
set -euo pipefail
PRAXIS_DIR=${PRAXIS_DIR:-$HOME/praxis-1-oss}
CHECKPOINT=${CHECKPOINT:-praxis-1-so101-nvfp4}
PORT=${PORT:-8000}
cd "$PRAXIS_DIR"
if [ "${1:-}" = "--stop" ]; then tmux kill-session -t praxisserve 2>/dev/null; echo stopped; exit; fi
mkdir -p logs checkpoints/nvfp4-cache outputs/compile_cache
export PATH=/usr/local/cuda/bin:$PATH
# the venv's Triton ptxas lacks sm_110a
export TRITON_PTXAS_PATH=${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}
export PRAXIS_CACHE_DIR=$PRAXIS_DIR/outputs/compile_cache
tmux new -d -s praxisserve "export TRITON_PTXAS_PATH=$TRITON_PTXAS_PATH PRAXIS_CACHE_DIR=$PRAXIS_CACHE_DIR; \
  . .venv/bin/activate && python -m praxis.serve --config configs/serve_so101.yaml \
  --host 0.0.0.0 --port $PORT \
  --set model.checkpoint=checkpoints/$CHECKPOINT --set model.routed_precision=nvfp4 \
  --set model.nvfp4_cache=checkpoints/nvfp4-cache 2>&1 | tee logs/serve_\$(date +%Y%m%d_%H%M%S).log"
echo "started tmux praxisserve on :$PORT; logs in $PRAXIS_DIR/logs/serve_*.log"
echo "ready when the log says: Uvicorn running on http://0.0.0.0:$PORT"
