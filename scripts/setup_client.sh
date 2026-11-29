#!/bin/bash
# The SO-101 client environment ($PRAXIS_DIR/.venv-client): LeRobot (Feetech
# motors, OpenCV cameras) and Positronic, as demo/so101/README.md asks. It has
# no praxis or torch-CUDA import and can live on the machine with the arm.
set -euo pipefail
PRAXIS_DIR=${PRAXIS_DIR:-$HOME/praxis-1-oss}
export PATH=$HOME/.local/bin:$PATH UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
cd "$PRAXIS_DIR"
[ -d .venv-client ] || uv venv --python 3.12 .venv-client
. .venv-client/bin/activate
uv pip install "lerobot[feetech]>=0.5" "positronic>=0.4.4,<0.5" numpy pillow
python -c "from importlib.metadata import version as v; print('lerobot', v('lerobot'), '/ positronic', v('positronic'))"
