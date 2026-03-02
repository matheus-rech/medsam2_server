#!/usr/bin/env bash
# download_checkpoint.sh
# ──────────────────────
# Download the MedSAM2 model checkpoint from Hugging Face Hub.
# Requires either:
#   • huggingface_hub Python package (preferred):  pip install huggingface_hub
#   • wget / curl as fallback

set -euo pipefail

REPO_ID="wanglab/MedSAM2"
FILENAME="MedSAM2_latest.pt"
LOCAL_DIR="checkpoints"

mkdir -p "${LOCAL_DIR}"
DEST="${LOCAL_DIR}/${FILENAME}"

if [ -f "${DEST}" ]; then
    echo "Checkpoint already exists at '${DEST}'. Skipping download."
    exit 0
fi

echo "Downloading ${FILENAME} from Hugging Face (${REPO_ID})…"

# ── Try huggingface_hub (most reliable, supports resumable downloads) ──────────
if python3 -c "import huggingface_hub" 2>/dev/null; then
    python3 - <<EOF
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="${REPO_ID}",
    filename="${FILENAME}",
    local_dir="${LOCAL_DIR}",
    local_dir_use_symlinks=False,
)
print(f"Saved to: {path}")
EOF
    exit 0
fi

# ── Fallback: wget ─────────────────────────────────────────────────────────────
HF_URL="https://huggingface.co/${REPO_ID}/resolve/main/${FILENAME}"
echo "huggingface_hub not available; using wget."
wget --show-progress -O "${DEST}" "${HF_URL}"

echo "Done. Checkpoint saved to '${DEST}'."
