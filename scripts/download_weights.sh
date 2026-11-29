#!/bin/bash
# Download the SO-101 checkpoint and the two public models into $PRAXIS_DIR.
#
#   ./scripts/download_weights.sh                 # praxis-1-so101-nvfp4 (default)
#   CHECKPOINT=praxis-1-so101 ./scripts/download_weights.sh
#
# The runwayml/praxis-1-* repositories are gated: request access on Hugging Face
# with the account you download with (`hf auth login`, or HF_TOKEN in the
# environment). Access is per account: a token of another account gets
# "GatedRepoError" even after your request was approved.
set -euo pipefail
PRAXIS_DIR=${PRAXIS_DIR:-$HOME/praxis-1-oss}
CHECKPOINT=${CHECKPOINT:-praxis-1-so101-nvfp4}
export PATH=$HOME/.local/bin:$PATH
HF=$(command -v hf || echo "$PRAXIS_DIR/.venv/bin/hf")
cd "$PRAXIS_DIR"
mkdir -p weights checkpoints

[ -f weights/Wan2.2_VAE.pth ] || "$HF" download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir weights
[ -f weights/Qwen3.5-2B/config.json ] || "$HF" download Qwen/Qwen3.5-2B --local-dir weights/Qwen3.5-2B

# 54.4 GB in 17 shards; a stalled transfer resumes on the next try
for i in $(seq 1 20); do
  "$HF" download "runwayml/$CHECKPOINT" --local-dir "checkpoints/$CHECKPOINT" && break
  echo "retry $i"; sleep 15
done
(cd "checkpoints/$CHECKPOINT" && sha256sum -c --quiet SHA256SUMS && echo "$CHECKPOINT OK")
