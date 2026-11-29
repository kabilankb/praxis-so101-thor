#!/bin/bash
# Build the Praxis-1 server environment on Jetson AGX Thor (JetPack 7, CUDA 13, SM110).
# Clones runwayml/praxis-1-oss into $PRAXIS_DIR (default ~/praxis-1-oss) and makes
# $PRAXIS_DIR/.venv with torch 2.13 cu130, causal-conv1d built for sm_110, the
# kernels/flash/nvfp4/thor/serve extras and the cuDNN 9.24 pin.
#
#   ./scripts/setup_env.sh
#
# Needs: uv (https://docs.astral.sh/uv/), CUDA 13 at /usr/local/cuda, git.
set -euo pipefail
PRAXIS_DIR=${PRAXIS_DIR:-$HOME/praxis-1-oss}
export PATH=$HOME/.local/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
# PyPI downloads on a busy link stall without a long timeout.
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300} UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-4}

retry() { local i; for i in 1 2 3 4 5; do "$@" && return 0; echo "retry $i: $*"; sleep 10; done; return 1; }

[ -d "$PRAXIS_DIR/.git" ] || git clone https://github.com/runwayml/praxis-1-oss.git "$PRAXIS_DIR"
cd "$PRAXIS_DIR"
[ -d .venv ] || uv venv --python 3.12 .venv
. .venv/bin/activate

retry uv pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
retry uv pip install packaging ninja wheel setuptools
if ! python -c "import causal_conv1d_cuda" 2>/dev/null; then
  # no wheel for torch 2.13: build it, for Thor only (sm_110)
  CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-8} TORCH_CUDA_ARCH_LIST=11.0 \
    uv pip install --no-build-isolation --no-cache causal-conv1d==1.6.1
fi
retry uv pip install -e ".[kernels,flash,nvfp4,thor,serve]"
# PyTorch 2.13 asks for cuDNN 9.20; praxis is checked with 9.24. Pin after every torch resolve.
uv pip install --no-deps nvidia-cudnn-cu13==9.24.0.43

python -c "import torch, causal_conv1d_cuda; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
python -c "import flash_attn.cute; print('flash-attn-4 OK')"
python -c "import quack, flashinfer, torchao; print('quack / flashinfer / torchao OK')"
python -c "import torch; print('cuDNN', torch.backends.cudnn.version())"
echo "server environment ready: $PRAXIS_DIR/.venv"
