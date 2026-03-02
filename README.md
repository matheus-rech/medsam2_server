# MedSAM2 API Server

REST API server wrapping [MedSAM2](https://github.com/bowang-lab/MedSAM2) for AI-powered 3D ventricle segmentation. Designed as the backend for the **HydroMorph** app (web, React Native, iOS).

Given a 3D CT volume and a 2D bounding box drawn on one axial slice, the server returns a full 3D binary segmentation mask by bidirectionally propagating the prompt through all slices using MedSAM2.

---

## Table of Contents

1. [Quick Start – Local](#1-quick-start--local)
2. [Quick Start – Docker](#2-quick-start--docker)
3. [Deploy to a Cloud GPU](#3-deploy-to-a-cloud-gpu)
4. [API Reference](#4-api-reference)
5. [Client Examples](#5-client-examples)
6. [Architecture Notes](#6-architecture-notes)
7. [CORS](#7-cors)

---

## 1. Quick Start – Local

### Prerequisites

- Python 3.10–3.12
- CUDA-capable GPU (recommended) or CPU (slow but works)
- CUDA 12.4 toolkit (if using GPU)

### Installation

```bash
# 1. Clone this repo
git clone <your-repo-url> medsam2_server
cd medsam2_server

# 2. Create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. Install PyTorch (CUDA 12.4 build – adjust for your CUDA version)
pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu124

# 4. Install remaining Python dependencies
pip install -r requirements.txt

# 5. Install MedSAM2 from source
pip install git+https://github.com/bowang-lab/MedSAM2.git

# 6. Download the MedSAM2 checkpoint
bash download_checkpoint.sh
```

### Run the development server

```bash
cp .env.example .env          # edit DEVICE=cuda or DEVICE=cpu if needed
export $(cat .env | xargs)    # load environment variables

flask --app app run --host 0.0.0.0 --port 5000
# or:
python app.py
```

The server is now available at `http://localhost:5000`.

---

## 2. Quick Start – Docker

> **Prerequisite:** [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) must be installed for GPU access inside Docker.

### Build the image

```bash
docker build -t medsam2-server .
```

The checkpoint is downloaded during `docker build` and baked into the image (~3 GB download).

### Run the container

```bash
# GPU
docker run --gpus all -p 5000:5000 medsam2-server

# CPU-only
docker run -p 5000:5000 -e DEVICE=cpu medsam2-server
```

### Using a pre-downloaded checkpoint (faster builds)

```bash
# Download the checkpoint on the host
bash download_checkpoint.sh

# Mount it at build/run time to avoid re-downloading
docker run --gpus all \
  -v $(pwd)/checkpoints:/app/checkpoints \
  -p 5000:5000 \
  medsam2-server
```

### Docker Compose (optional)

```yaml
version: "3.9"
services:
  medsam2:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - ./checkpoints:/app/checkpoints
    environment:
      - DEVICE=auto
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

---

## 3. Deploy to a Cloud GPU

### Modal (recommended for serverless GPU)

```python
# modal_deploy.py
import modal

app = modal.App("medsam2-server")
image = (
    modal.Image.from_dockerfile("Dockerfile")
)

@app.function(
    image=image,
    gpu="A10G",
    timeout=300,
)
@modal.wsgi_app()
def flask_app():
    from app import app as flask_application
    return flask_application
```

```bash
pip install modal
modal deploy modal_deploy.py
```

### Replicate (container-based)

Create a `cog.yaml` pointing to the Dockerfile and push:

```bash
pip install cog
cog push r8.im/<your-username>/medsam2-server
```

### Any cloud VM with GPU (AWS, GCP, Azure, Lambda Labs, Vast.ai)

```bash
# On the VM:
git clone <your-repo-url>
cd medsam2_server
bash download_checkpoint.sh
docker build -t medsam2-server .
docker run --gpus all -d -p 5000:5000 --restart unless-stopped medsam2-server
```

---

## 4. API Reference

All endpoints are under the `/api` prefix. CORS is enabled for all origins.

---

### `GET /api/health`

Liveness check.

**Response**
```json
{
  "status": "ok",
  "model": "medsam2",
  "device": "cuda"
}
```

---

### `POST /api/segment`

Segment a 3D CT volume with a bounding-box prompt.

**Request** – `multipart/form-data`

| Field    | Type       | Required | Description |
|----------|------------|----------|-------------|
| `volume` | file (.npy) | ✅       | NumPy float32 or uint8 array, shape `[D, H, W]`. Float values are treated as HU and brain-windowed to [0, 255]. uint8 values are passed through unchanged. |
| `box`    | string (JSON) | ✅    | `{"x1": int, "y1": int, "x2": int, "y2": int, "slice_idx": int}` – bounding box in pixel coordinates on the specified axial slice. |
| `spacing`| string (JSON) | ❌    | `[sx, sy, sz]` – voxel spacing in mm (for downstream use). Defaults to `[1.0, 1.0, 1.0]`. |

**Response** `200 OK`
```json
{
  "mask_b64_gzip": "<base64-encoded gzip-compressed numpy uint8 array>",
  "shape": [D, H, W],
  "method": "medsam2",
  "spacing": [1.0, 1.0, 1.5]
}
```

**Errors**
- `400` – missing fields, invalid JSON, shape mismatch, out-of-range `slice_idx`
- `413` – request body > 500 MB
- `500` – inference failure

---

### `POST /api/segment-dicom`

Parse a DICOM series then run segmentation.

**Request** – `multipart/form-data`

| Field    | Type            | Required | Description |
|----------|-----------------|----------|-------------|
| `files`  | files[] (.dcm)  | ✅       | One or more raw DICOM files comprising a single axial CT series. |
| `box`    | string (JSON)   | ✅       | Same format as `/api/segment`. |

**Response** – identical to `/api/segment`.

---

### `POST /api/parse-dicom`

Parse a DICOM series and return the windowed volume (no inference).  
Use this to display the volume in the client before prompting.

**Request** – `multipart/form-data`

| Field   | Type            | Required | Description |
|---------|-----------------|----------|-------------|
| `files` | files[] (.dcm)  | ✅       | DICOM series files. |

**Response** `200 OK`
```json
{
  "volume_b64_gzip": "<base64-encoded gzip-compressed numpy float32 array>",
  "shape": [D, H, W],
  "spacing": [sx, sy, sz]
}
```

---

### Decoding the response mask (JavaScript)

```js
import pako from "pako";

async function decodeMask(maskB64Gzip, shape) {
  const binary = atob(maskB64Gzip);
  const bytes = Uint8Array.from(binary, c => c.charCodeAt(0));
  // Decompress
  const decompressed = pako.ungzip(bytes);
  // The numpy .npy format has a 128-byte header; skip it
  const NPY_HEADER = 128;
  const data = new Uint8Array(decompressed.buffer, NPY_HEADER);
  return { data, shape };   // data is a flat Uint8Array, shape is [D,H,W]
}
```

### Decoding the response mask (Python)

```python
import base64, gzip, io, numpy as np

def decode_mask(mask_b64_gzip: str) -> np.ndarray:
    compressed = base64.b64decode(mask_b64_gzip)
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as gz:
        return np.load(gz)
```

---

## 5. Client Examples

### Python (requests)

```python
import io, json, requests
import numpy as np

SERVER = "http://localhost:5000"

# Load or construct your volume
volume = np.load("ct_brain.npy")  # shape (D, H, W), float32

# Serialise to .npy bytes
buf = io.BytesIO()
np.save(buf, volume)
buf.seek(0)

# Build the box prompt
box = json.dumps({"x1": 100, "y1": 120, "x2": 200, "y2": 220, "slice_idx": 32})

resp = requests.post(
    f"{SERVER}/api/segment",
    files={"volume": ("volume.npy", buf, "application/octet-stream")},
    data={"box": box},
    timeout=300,
)
resp.raise_for_status()

result = resp.json()
mask = decode_mask(result["mask_b64_gzip"])   # using helper above
print("Mask shape:", mask.shape, "Positive voxels:", mask.sum())
```

### JavaScript / Fetch (multipart)

```js
const SERVER = "http://localhost:5000";

async function segment(volumeArrayBuffer, box) {
  const form = new FormData();
  form.append("volume", new Blob([volumeArrayBuffer]), "volume.npy");
  form.append("box", JSON.stringify(box));

  const res = await fetch(`${SERVER}/api/segment`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
```

---

## 6. Architecture Notes

- **Model**: MedSAM2 (SAM 2.1-tiny, fine-tuned on 455k+ 3D medical image-mask pairs)
- **Inference strategy**: Each axial slice is treated as a video frame. A 2D bounding box on the reference slice is propagated **bidirectionally** (forward to last slice, backward to first slice); the two pass masks are merged with a logical OR.
- **Preprocessing**: float volumes are brain-windowed (W=80, L=40; clip [-5, 80] HU → rescale to [0, 255]). Each slice is resized to 512×512 and replicated to 3 channels before ImageNet normalisation.
- **Single worker**: Gunicorn is configured with `--workers 1` to avoid loading the large model into multiple processes. Scale horizontally with multiple containers + a load balancer.
- **Memory**: The model is loaded at startup and cached in process memory; no reload between requests.

---

## 7. CORS

CORS is enabled for **all origins** (`*`) to simplify development. For production deployments, restrict origins in `app.py`:

```python
CORS(app, resources={r"/api/*": {"origins": ["https://hydromorph.app"]}})
```
