"""
MedSAM2 Flask API Server
========================
Provides REST endpoints for AI-powered 3D ventricle segmentation using MedSAM2.
Designed for the HydroMorph app (web, React Native, iOS clients).

Endpoints:
  POST /api/segment        – accepts .npy volume + box prompt
  POST /api/segment-dicom  – accepts raw DICOM series + box prompt
  POST /api/parse-dicom    – parses DICOM series and returns the volume
  GET  /api/health         – liveness / readiness check
"""

import gzip
import io
import json
import logging
import os
import tempfile

import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger("medsam2_server")

app = Flask(__name__)

# Allow cross-origin requests from any origin (restrict in production).
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Maximum upload size: 500 MB
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

# Lazy-imported so the heavy model load only happens on first inference call.
_inference_module = None
_dicom_module = None


def _get_inference():
    """Lazily import and return the medsam2_inference module."""
    global _inference_module
    if _inference_module is None:
        import medsam2_inference  # noqa: PLC0415
        _inference_module = medsam2_inference
    return _inference_module


def _get_dicom():
    """Lazily import and return the dicom_utils module."""
    global _dicom_module
    if _dicom_module is None:
        import dicom_utils  # noqa: PLC0415
        _dicom_module = dicom_utils
    return _dicom_module


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _array_to_b64_gzip(arr: np.ndarray) -> str:
    """Gzip-compress a numpy array and return the base64-encoded bytes string."""
    import base64

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        np.save(gz, arr)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_box(box_str: str) -> dict:
    """Parse and validate the JSON box prompt string."""
    try:
        box = json.loads(box_str)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid JSON for 'box': {exc}") from exc

    required_keys = {"x1", "y1", "x2", "y2", "slice_idx"}
    missing = required_keys - set(box.keys())
    if missing:
        raise ValueError(f"'box' is missing required keys: {missing}")

    return {k: int(box[k]) for k in required_keys}


def _parse_spacing(spacing_str: str | None) -> list[float]:
    """Parse the optional spacing JSON string [sx, sy, sz]."""
    if spacing_str is None:
        return [1.0, 1.0, 1.0]
    try:
        spacing = json.loads(spacing_str)
        if not isinstance(spacing, (list, tuple)) or len(spacing) != 3:
            raise ValueError("'spacing' must be a 3-element array")
        return [float(v) for v in spacing]
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid JSON for 'spacing': {exc}") from exc


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    """Liveness / readiness probe."""
    import torch  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return jsonify({"status": "ok", "model": "medsam2", "device": device})


@app.post("/api/segment")
def segment():
    """
    Segment a 3D CT volume given a 2D bounding box prompt on one slice.

    Multipart form fields
    ---------------------
    volume     : .npy file – float32 or uint8 array, shape [D, H, W]
    box        : JSON string {"x1", "y1", "x2", "y2", "slice_idx"}
    spacing    : JSON string [sx, sy, sz]  (optional)

    Response
    --------
    {
        "mask_b64_gzip": "<base64 gzip numpy uint8>",
        "shape": [D, H, W],
        "method": "medsam2"
    }
    """
    # ---- validate inputs ----
    if "volume" not in request.files:
        return jsonify({"error": "Missing required file field: 'volume'"}), 400
    if "box" not in request.form:
        return jsonify({"error": "Missing required form field: 'box'"}), 400

    try:
        box = _parse_box(request.form["box"])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        spacing = _parse_spacing(request.form.get("spacing"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    # ---- load volume ----
    volume_file = request.files["volume"]
    try:
        buf = io.BytesIO(volume_file.read())
        volume_3d = np.load(buf)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Failed to read volume .npy file: {exc}"}), 400

    if volume_3d.ndim != 3:
        return jsonify({"error": f"Expected 3D volume, got shape {volume_3d.shape}"}), 400

    D, H, W = volume_3d.shape
    slice_idx = box["slice_idx"]
    if not (0 <= slice_idx < D):
        return jsonify({"error": f"slice_idx {slice_idx} out of range [0, {D - 1}]"}), 400

    logger.info(
        "Segment request: volume shape=%s, box=%s, spacing=%s",
        volume_3d.shape,
        box,
        spacing,
    )

    # ---- run inference ----
    try:
        infer = _get_inference()
        mask_3d = infer.segment_volume(
            volume_3d=volume_3d,
            box_prompt=np.array([box["x1"], box["y1"], box["x2"], box["y2"]], dtype=float),
            slice_idx=slice_idx,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference failed")
        return jsonify({"error": f"Inference failed: {exc}"}), 500

    return jsonify(
        {
            "mask_b64_gzip": _array_to_b64_gzip(mask_3d.astype(np.uint8)),
            "shape": list(mask_3d.shape),
            "method": "medsam2",
            "spacing": spacing,
        }
    )


@app.post("/api/segment-dicom")
def segment_dicom():
    """
    Parse a DICOM series and run segmentation.

    Multipart form fields
    ---------------------
    files[]    : one or more .dcm files
    box        : JSON string {"x1", "y1", "x2", "y2", "slice_idx"}

    Response
    --------
    Same as /api/segment.
    """
    dicom_files = request.files.getlist("files")
    if not dicom_files:
        return jsonify({"error": "No DICOM files provided in 'files' field"}), 400
    if "box" not in request.form:
        return jsonify({"error": "Missing required form field: 'box'"}), 400

    try:
        box = _parse_box(request.form["box"])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    logger.info("Segment-DICOM request: %d files, box=%s", len(dicom_files), box)

    # ---- parse DICOM series ----
    try:
        dicom_utils = _get_dicom()
        file_bytes = [io.BytesIO(f.read()) for f in dicom_files]
        parsed = dicom_utils.parse_dicom_series(file_bytes)
        volume_3d = parsed["volume"]
        spacing = parsed["spacing"]
    except Exception as exc:  # noqa: BLE001
        logger.exception("DICOM parsing failed")
        return jsonify({"error": f"DICOM parsing failed: {exc}"}), 400

    D, H, W = volume_3d.shape
    slice_idx = box["slice_idx"]
    if not (0 <= slice_idx < D):
        return jsonify({"error": f"slice_idx {slice_idx} out of range [0, {D - 1}]"}), 400

    # ---- run inference ----
    try:
        infer = _get_inference()
        mask_3d = infer.segment_volume(
            volume_3d=volume_3d,
            box_prompt=np.array([box["x1"], box["y1"], box["x2"], box["y2"]], dtype=float),
            slice_idx=slice_idx,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference failed")
        return jsonify({"error": f"Inference failed: {exc}"}), 500

    return jsonify(
        {
            "mask_b64_gzip": _array_to_b64_gzip(mask_3d.astype(np.uint8)),
            "shape": list(mask_3d.shape),
            "method": "medsam2",
            "spacing": spacing,
        }
    )


@app.post("/api/parse-dicom")
def parse_dicom():
    """
    Parse a DICOM series and return the windowed volume without running inference.
    Useful for the client to display the volume before prompting.

    Multipart form fields
    ---------------------
    files[]    : one or more .dcm files

    Response
    --------
    {
        "volume_b64_gzip": "<base64 gzip numpy float32>",
        "shape": [D, H, W],
        "spacing": [sx, sy, sz]
    }
    """
    dicom_files = request.files.getlist("files")
    if not dicom_files:
        return jsonify({"error": "No DICOM files provided in 'files' field"}), 400

    logger.info("Parse-DICOM request: %d files", len(dicom_files))

    try:
        dicom_utils = _get_dicom()
        file_bytes = [io.BytesIO(f.read()) for f in dicom_files]
        parsed = dicom_utils.parse_dicom_series(file_bytes)
        volume_3d = parsed["volume"]
        spacing = parsed["spacing"]
    except Exception as exc:  # noqa: BLE001
        logger.exception("DICOM parsing failed")
        return jsonify({"error": f"DICOM parsing failed: {exc}"}), 400

    return jsonify(
        {
            "volume_b64_gzip": _array_to_b64_gzip(volume_3d.astype(np.float32)),
            "shape": list(volume_3d.shape),
            "spacing": spacing,
        }
    )


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"error": "Request too large. Maximum upload size is 500 MB."}), 413


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(405)
def method_not_allowed(_error):
    return jsonify({"error": "Method not allowed."}), 405


# ---------------------------------------------------------------------------
# Entry point (development only – use Gunicorn in production)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "production") == "development"
    app.run(host="0.0.0.0", port=port, debug=debug)
