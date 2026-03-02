"""
medsam2_inference.py
====================
Wrapper around MedSAM2 for 3D CT volume segmentation.

The public API is a single function::

    mask = segment_volume(volume_3d, box_prompt, slice_idx)

The model is loaded once at first call and cached for subsequent requests.

MedSAM2 treats the 3D volume as a "video" where each axial slice is a frame.
A 2D bounding-box prompt is given on one reference slice; the segmentation is
then propagated bidirectionally (forward + backward) through the full volume.

Expected input format
---------------------
- volume_3d : np.ndarray, shape (D, H, W), values in [0, 255] (uint8 or float)
- box_prompt : np.ndarray of shape (4,), [x1, y1, x2, y2] pixel coordinates
               on the slice at *slice_idx*
- slice_idx  : int, which slice the box was drawn on

Implementation notes
--------------------
Based on the official MedSAM2 inference pipeline:
  https://github.com/bowang-lab/MedSAM2

Key preprocessing steps:
  1. Brain-window clip + normalise to [0, 255] uint8 (if not already done)
  2. Resize each slice to 512×512 and replicate to 3 channels (RGB)
  3. Scale to [0, 1] and apply ImageNet normalisation
  4. Build SAM2 video state → add box → propagate forward → propagate backward
  5. Return union of forward + backward binary masks
"""

import logging
import os
from functools import lru_cache

import numpy as np
import torch

logger = logging.getLogger("medsam2_server.inference")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CHECKPOINT_PATH = os.environ.get(
    "MEDSAM2_CHECKPOINT", "checkpoints/MedSAM2_latest.pt"
)
MODEL_CONFIG = os.environ.get(
    "MEDSAM2_CONFIG", "configs/sam2.1_hiera_t512.yaml"
)
TARGET_SIZE = 512  # Model was trained on 512×512 slices

# ImageNet normalisation constants (MedSAM2 uses 3-channel RGB-like input)
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Brain window parameters for HU normalisation
BRAIN_WIN_LOW = -5.0    # HU lower bound  (W=80, L=40  → [40-40, 40+40])
BRAIN_WIN_HIGH = 80.0   # HU upper bound


# ---------------------------------------------------------------------------
# Checkpoint download helper (called during Docker build)
# ---------------------------------------------------------------------------

def download_checkpoint(
    repo_id: str = "wanglab/MedSAM2",
    filename: str = "MedSAM2_latest.pt",
    local_dir: str = "checkpoints",
) -> str:
    """
    Download the MedSAM2 checkpoint from Hugging Face Hub.
    Returns the local file path.
    """
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    os.makedirs(local_dir, exist_ok=True)
    logger.info("Downloading checkpoint '%s' from '%s'…", filename, repo_id)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    logger.info("Checkpoint saved to %s", path)
    return path


# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------

_predictor = None  # module-level cache


def _get_predictor():
    """Load and cache the MedSAM2 predictor. Thread-safe for single-worker Gunicorn."""
    global _predictor  # noqa: PLW0603

    if _predictor is not None:
        return _predictor

    checkpoint = CHECKPOINT_PATH
    model_cfg = MODEL_CONFIG

    if not os.path.isfile(checkpoint):
        logger.warning(
            "Checkpoint not found at '%s'. Attempting automatic download…", checkpoint
        )
        checkpoint = download_checkpoint(local_dir=os.path.dirname(checkpoint) or "checkpoints")

    device_str = os.environ.get("DEVICE", "auto")
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if device.type == "cpu":
        logger.warning(
            "CUDA is not available. Running on CPU – inference will be significantly slower."
        )

    logger.info("Loading MedSAM2 from '%s' (config: %s) on %s…", checkpoint, model_cfg, device)

    try:
        from sam2.build_sam import build_sam2_video_predictor_npz  # noqa: PLC0415

        predictor = build_sam2_video_predictor_npz(model_cfg, checkpoint, device=device)
        predictor.eval()
        logger.info("MedSAM2 loaded successfully.")
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load MedSAM2 predictor: %s", exc)
        raise RuntimeError(
            f"Could not load MedSAM2 model from '{checkpoint}': {exc}"
        ) from exc

    _predictor = predictor
    return _predictor


# ---------------------------------------------------------------------------
# Preprocessing utilities
# ---------------------------------------------------------------------------

def _window_and_normalise(volume: np.ndarray) -> np.ndarray:
    """
    Apply brain window and normalise to uint8 [0, 255].

    If the input is already uint8 (values in [0, 255]) the data is returned
    as-is (assumed to be pre-processed by the client).
    """
    if volume.dtype == np.uint8:
        return volume

    # Clip to brain window (HU values)
    windowed = np.clip(volume.astype(np.float32), BRAIN_WIN_LOW, BRAIN_WIN_HIGH)
    # Normalise to [0, 255]
    normalised = (
        (windowed - BRAIN_WIN_LOW) / (BRAIN_WIN_HIGH - BRAIN_WIN_LOW) * 255.0
    )
    return normalised.astype(np.uint8)


def _resize_slice(slice_2d: np.ndarray, target: int = TARGET_SIZE) -> np.ndarray:
    """
    Resize a 2D grayscale slice to (target × target) using bilinear interpolation.
    Returns float32 array in [0, 255].
    """
    from PIL import Image  # noqa: PLC0415

    pil = Image.fromarray(slice_2d).resize((target, target), Image.BILINEAR)
    return np.array(pil, dtype=np.float32)


def _prepare_tensor(volume_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Convert a uint8 3D volume to the MedSAM2 input tensor.

    Steps:
      1. Resize every slice to TARGET_SIZE × TARGET_SIZE
      2. Replicate grayscale channel → 3 channels (RGB-like)
      3. Normalise to [0, 1] then apply ImageNet mean/std
      4. Return tensor of shape (D, 3, TARGET_SIZE, TARGET_SIZE) on *device*
    """
    D = volume_uint8.shape[0]
    frames = np.zeros((D, 3, TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

    for i in range(D):
        s = _resize_slice(volume_uint8[i])  # (TARGET_SIZE, TARGET_SIZE) float32 [0,255]
        s_norm = s / 255.0  # [0, 1]
        # Replicate to 3 channels
        rgb = np.stack([s_norm, s_norm, s_norm], axis=0)  # (3, H, W)
        # ImageNet normalisation
        for c in range(3):
            rgb[c] = (rgb[c] - IMG_MEAN[c]) / IMG_STD[c]
        frames[i] = rgb

    tensor = torch.from_numpy(frames).to(device)
    return tensor


# ---------------------------------------------------------------------------
# Core inference function
# ---------------------------------------------------------------------------

def segment_volume(
    volume_3d: np.ndarray,
    box_prompt: np.ndarray,
    slice_idx: int,
) -> np.ndarray:
    """
    Segment a 3D CT volume using MedSAM2 with a 2D bounding-box prompt.

    Parameters
    ----------
    volume_3d   : np.ndarray shape (D, H, W) – the CT volume.
                  Float values are treated as HU and windowed to brain window.
                  uint8 values are passed through as-is.
    box_prompt  : np.ndarray shape (4,) – [x1, y1, x2, y2] in *original*
                  pixel coordinates (will be scaled to TARGET_SIZE).
    slice_idx   : int – axial index of the slice the box was drawn on.

    Returns
    -------
    np.ndarray  : uint8 binary mask, shape (D, H, W), values in {0, 1}.
    """
    predictor = _get_predictor()
    device = next(predictor.parameters()).device

    D, H, W = volume_3d.shape
    logger.info(
        "Running inference: volume=%s slice_idx=%d box=%s device=%s",
        volume_3d.shape,
        slice_idx,
        box_prompt,
        device,
    )

    # ---- 1. Preprocess ----
    volume_uint8 = _window_and_normalise(volume_3d)
    assert np.max(volume_uint8) < 256, "Normalised volume must be in [0, 255]"

    # Scale box coordinates to TARGET_SIZE
    scale_x = TARGET_SIZE / W
    scale_y = TARGET_SIZE / H
    box_scaled = np.array(
        [
            box_prompt[0] * scale_x,
            box_prompt[1] * scale_y,
            box_prompt[2] * scale_x,
            box_prompt[3] * scale_y,
        ],
        dtype=np.float32,
    )

    video_height, video_width = volume_uint8[0].shape  # original H, W (pre-resize)
    img_tensor = _prepare_tensor(volume_uint8, device)  # (D, 3, 512, 512)

    segs = np.zeros((D, H, W), dtype=np.uint8)

    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast("cpu", dtype=torch.bfloat16)
    )

    with torch.inference_mode(), autocast_ctx:
        # ---- 2. Initialise predictor state ----
        inference_state = predictor.init_state(img_tensor, video_height, video_width)

        # ---- 3. Add bounding-box prompt on the reference slice ----
        predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=slice_idx,
            obj_id=1,
            box=box_scaled,
        )

        # ---- 4. Forward propagation ----
        for out_frame_idx, _, out_mask_logits in predictor.propagate_in_video(
            inference_state
        ):
            binary_mask = (out_mask_logits[0] > 0.0).cpu().numpy()[0]  # (H_model, W_model)
            # Resize mask back to original H × W
            if binary_mask.shape != (H, W):
                from PIL import Image  # noqa: PLC0415

                mask_img = Image.fromarray(binary_mask.astype(np.uint8) * 255)
                mask_img = mask_img.resize((W, H), Image.NEAREST)
                binary_mask = np.array(mask_img) > 127
            segs[out_frame_idx][binary_mask] = 1

        # ---- 5. Reset state for backward pass ----
        predictor.reset_state(inference_state)

        # Re-add the box prompt for the backward pass
        inference_state = predictor.init_state(img_tensor, video_height, video_width)
        predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=slice_idx,
            obj_id=1,
            box=box_scaled,
        )

        # ---- 6. Backward propagation ----
        for out_frame_idx, _, out_mask_logits in predictor.propagate_in_video(
            inference_state, reverse=True
        ):
            binary_mask = (out_mask_logits[0] > 0.0).cpu().numpy()[0]
            if binary_mask.shape != (H, W):
                from PIL import Image  # noqa: PLC0415

                mask_img = Image.fromarray(binary_mask.astype(np.uint8) * 255)
                mask_img = mask_img.resize((W, H), Image.NEAREST)
                binary_mask = np.array(mask_img) > 127
            # Union of forward + backward passes
            segs[out_frame_idx] = np.logical_or(segs[out_frame_idx], binary_mask).astype(
                np.uint8
            )

        predictor.reset_state(inference_state)

    logger.info(
        "Inference complete. Mask voxels: %d / %d (%.2f%%)",
        segs.sum(),
        segs.size,
        100.0 * segs.sum() / segs.size,
    )

    return segs
