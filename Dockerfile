# ──────────────────────────────────────────────────────────────────────────────
# MedSAM2 API Server – Dockerfile
# ──────────────────────────────────────────────────────────────────────────────
# Base image: PyTorch 2.5.1 with CUDA 12.4 + cuDNN 9 (runtime)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# Set the working directory inside the container
WORKDIR /app

# ── System dependencies ───────────────────────────────────────────────────────
# git   – needed to install MedSAM2 from GitHub
# wget  – used by download_checkpoint.sh (optional)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git \
        wget \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ───────────────────────────────────────────────────────
COPY requirements.txt .

# Install non-MedSAM2 deps first (better layer caching)
RUN pip install --no-cache-dir -r requirements.txt

# Install MedSAM2 (includes SAM 2.1 as a dependency)
RUN pip install --no-cache-dir git+https://github.com/bowang-lab/MedSAM2.git

# ── Download model checkpoint ─────────────────────────────────────────────────
# Run the download helper at build time so the checkpoint is baked into the
# image. Comment this out if you prefer to mount the checkpoint at runtime
# via a Docker volume.
RUN python -c "\
import os; os.makedirs('checkpoints', exist_ok=True); \
from medsam2_inference import download_checkpoint; \
download_checkpoint()"

# ── Copy application source ───────────────────────────────────────────────────
COPY . .

# ── Runtime environment ───────────────────────────────────────────────────────
ENV FLASK_ENV=production \
    MEDSAM2_CHECKPOINT=checkpoints/MedSAM2_latest.pt \
    MEDSAM2_CONFIG=configs/sam2.1_hiera_t512.yaml \
    DEVICE=auto \
    PYTHONUNBUFFERED=1

# Expose the API port
EXPOSE 5000

# ── Entrypoint ────────────────────────────────────────────────────────────────
# Single worker (model is loaded into one process; multi-worker would duplicate
# the large GPU model in VRAM). Timeout 300 s for large upload + inference.
CMD ["gunicorn", \
     "--workers", "1", \
     "--bind", "0.0.0.0:5000", \
     "--timeout", "300", \
     "--log-level", "info", \
     "--access-logfile", "-", \
     "app:app"]
