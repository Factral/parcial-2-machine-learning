from __future__ import annotations

import cv2
import numpy as np
from skimage import filters, measure, morphology


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    if image.dtype != np.uint8:
        # Scale to 8-bit for CLAHE
        img8 = np.clip(image, 0, 1)
        img8 = (img8 * 255.0).astype(np.uint8)
    else:
        img8 = image
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    out = clahe.apply(img8)
    return out


def _largest_component_mask(binary: np.ndarray) -> np.ndarray:
    labeled = measure.label(binary, connectivity=2)
    if labeled.max() == 0:
        return binary.astype(bool)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest = counts.argmax()
    mask = labeled == largest
    mask = morphology.binary_closing(mask, morphology.disk(3))
    mask = morphology.remove_small_holes(mask, area_threshold=256)
    return mask


def resize_image(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def preprocess_roi(image: np.ndarray, output_size: tuple[int, int] | None = None) -> np.ndarray:
    roi = apply_clahe(image)
    roi = roi.astype(np.float32) / 255.0
    if output_size is not None:
        roi = resize_image(roi, output_size)
    return roi


