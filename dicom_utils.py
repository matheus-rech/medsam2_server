"""
dicom_utils.py
==============
DICOM series parsing and single-image decoding utilities.

Public API
----------
parse_dicom_series(file_list) -> dict
    Reads multiple DICOM files, sorts them by slice position, applies
    rescale slope/intercept to get Hounsfield Unit (HU) values, and
    stacks them into a 3D numpy array.

parse_image_to_slice(file_bytes, fmt) -> np.ndarray
    Reads a single PNG / JPEG / BMP image and returns a 2D grayscale
    numpy array.
"""

import io
import logging
from typing import Union

import numpy as np

logger = logging.getLogger("medsam2_server.dicom")

# Brain window for display normalisation  (W=80, L=40  → [-5, 80] HU)
BRAIN_WIN_LOW = -5.0
BRAIN_WIN_HIGH = 80.0


# ---------------------------------------------------------------------------
# DICOM series parser
# ---------------------------------------------------------------------------

def parse_dicom_series(
    file_list: list[Union[str, bytes, io.BytesIO]],
) -> dict:
    """
    Parse a DICOM series into a 3D numpy volume.

    Parameters
    ----------
    file_list : list of file paths (str) or BytesIO / bytes objects.

    Returns
    -------
    dict with keys:
        "volume"  : np.ndarray float32, shape (D, H, W), HU values (already
                    brain-windowed to [0, 255] uint8 range)
        "shape"   : list [D, H, W]
        "spacing" : list [row_spacing, col_spacing, slice_thickness]  (mm)
    """
    try:
        import pydicom  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("pydicom is required for DICOM parsing: pip install pydicom") from exc

    datasets = []
    for f in file_list:
        try:
            if isinstance(f, (str, bytes, bytearray)):
                ds = pydicom.dcmread(f, force=True)
            elif isinstance(f, io.BytesIO):
                f.seek(0)
                ds = pydicom.dcmread(f, force=True)
            else:
                ds = pydicom.dcmread(f, force=True)
            datasets.append(ds)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping unreadable DICOM file: %s", exc)

    if not datasets:
        raise ValueError("No valid DICOM files could be parsed.")

    # ---- Sort slices ----
    datasets = _sort_dicom_datasets(datasets)
    logger.info("Parsed %d DICOM slices.", len(datasets))

    # ---- Extract pixel data ----
    slices = []
    for ds in datasets:
        try:
            pixel_array = ds.pixel_array.astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read pixel_array from DICOM slice: %s", exc)
            continue

        # Apply rescale slope / intercept to convert to HU
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        pixel_array = pixel_array * slope + intercept

        slices.append(pixel_array)

    if not slices:
        raise ValueError("Could not extract pixel data from any DICOM slice.")

    # ---- Stack to 3D volume ----
    volume = np.stack(slices, axis=0)  # (D, H, W) in HU

    # ---- Retrieve spacing ----
    spacing = _extract_spacing(datasets)

    # ---- Brain-window normalisation → [0, 255] uint8 ----
    volume_windowed = np.clip(volume, BRAIN_WIN_LOW, BRAIN_WIN_HIGH)
    volume_norm = (
        (volume_windowed - BRAIN_WIN_LOW) / (BRAIN_WIN_HIGH - BRAIN_WIN_LOW) * 255.0
    ).astype(np.float32)

    D, H, W = volume_norm.shape
    logger.info(
        "Volume shape: (%d, %d, %d), spacing: %s mm", D, H, W, spacing
    )

    return {
        "volume": volume_norm,
        "shape": [D, H, W],
        "spacing": spacing,
    }


def _sort_dicom_datasets(datasets: list) -> list:
    """
    Sort DICOM datasets by InstanceNumber or SliceLocation.
    Falls back to the order in which files were provided.
    """

    def sort_key(ds):
        # Prefer InstanceNumber (integer sort)
        if hasattr(ds, "InstanceNumber") and ds.InstanceNumber is not None:
            try:
                return (0, float(ds.InstanceNumber))
            except (TypeError, ValueError):
                pass
        # Fall back to SliceLocation (float sort)
        if hasattr(ds, "SliceLocation") and ds.SliceLocation is not None:
            try:
                return (1, float(ds.SliceLocation))
            except (TypeError, ValueError):
                pass
        # Fall back to ImagePositionPatient Z component
        if hasattr(ds, "ImagePositionPatient") and ds.ImagePositionPatient is not None:
            try:
                return (2, float(ds.ImagePositionPatient[2]))
            except (TypeError, ValueError, IndexError):
                pass
        return (3, 0.0)

    try:
        datasets.sort(key=sort_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not sort DICOM slices, using original order: %s", exc)

    return datasets


def _extract_spacing(datasets: list) -> list[float]:
    """
    Extract voxel spacing [row_spacing, col_spacing, slice_thickness] in mm.
    """
    row_spacing = 1.0
    col_spacing = 1.0
    slice_thickness = 1.0

    if not datasets:
        return [row_spacing, col_spacing, slice_thickness]

    ds = datasets[0]

    # PixelSpacing: [row_spacing, col_spacing]
    if hasattr(ds, "PixelSpacing") and ds.PixelSpacing is not None:
        try:
            ps = ds.PixelSpacing
            row_spacing = float(ps[0])
            col_spacing = float(ps[1])
        except (TypeError, ValueError, IndexError):
            pass

    # SliceThickness
    if hasattr(ds, "SliceThickness") and ds.SliceThickness is not None:
        try:
            slice_thickness = float(ds.SliceThickness)
        except (TypeError, ValueError):
            pass
    elif len(datasets) > 1:
        # Estimate from SliceLocation difference
        locs = []
        for d in datasets:
            if hasattr(d, "SliceLocation") and d.SliceLocation is not None:
                try:
                    locs.append(float(d.SliceLocation))
                except (TypeError, ValueError):
                    pass
        if len(locs) >= 2:
            diffs = np.abs(np.diff(sorted(locs)))
            slice_thickness = float(np.median(diffs)) if len(diffs) > 0 else 1.0

    return [row_spacing, col_spacing, slice_thickness]


# ---------------------------------------------------------------------------
# Single-image (PNG / JPEG / BMP) slice decoder
# ---------------------------------------------------------------------------

def parse_image_to_slice(
    file_bytes: Union[bytes, io.BytesIO],
    fmt: str = "auto",
) -> np.ndarray:
    """
    Read a single PNG / JPEG / BMP image and return a 2D grayscale array.

    Parameters
    ----------
    file_bytes : raw bytes or BytesIO object of the image file.
    fmt        : image format hint, e.g. "PNG", "JPEG", "BMP". "auto" to
                 let Pillow infer the format.

    Returns
    -------
    np.ndarray uint8, shape (H, W), values [0, 255].
    """
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("Pillow is required: pip install Pillow") from exc

    if isinstance(file_bytes, (bytes, bytearray)):
        buf = io.BytesIO(file_bytes)
    else:
        buf = file_bytes
        buf.seek(0)

    try:
        img = Image.open(buf)
        if fmt != "auto":
            img.format = fmt
        gray = img.convert("L")  # 8-bit grayscale
        return np.array(gray, dtype=np.uint8)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not decode image: {exc}") from exc
