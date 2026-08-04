"""Self-contained spatial descriptors used by the production matcher.

This module contains only deterministic NumPy/OpenCV inference primitives.  It
is local so deployment does not depend on the archived vision experiment tree.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


SIZE = 64
BLUR = 3
CELL = 8
BINS = 9
BLOCK = 2
EPSILON = 1e-6

_CELL_INDEX_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _cell_index(shape: tuple[int, int]) -> np.ndarray:
    cached = _CELL_INDEX_CACHE.get(shape)
    if cached is None:
        height, width = shape
        columns = width // CELL
        rows = np.arange(height) // CELL
        cols = np.arange(width) // CELL
        cached = (rows[:, None] * columns + cols[None, :]).reshape(-1).astype(np.int64)
        _CELL_INDEX_CACHE[shape] = cached
    return cached


def _cell_histograms(image: np.ndarray) -> np.ndarray:
    gray = image.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy).reshape(-1)
    angle = np.rad2deg(np.arctan2(gy, gx)).reshape(-1) % 180.0

    height, width = gray.shape
    rows, columns = height // CELL, width // CELL
    position = angle / (180.0 / BINS) - 0.5
    lower = np.floor(position)
    fraction = position - lower
    lower = lower.astype(np.int64)
    flat_cell = _cell_index((height, width))

    size = rows * columns * BINS
    histograms = np.bincount(
        flat_cell * BINS + (lower % BINS),
        weights=magnitude * (1.0 - fraction),
        minlength=size,
    ) + np.bincount(
        flat_cell * BINS + ((lower + 1) % BINS),
        weights=magnitude * fraction,
        minlength=size,
    )
    return histograms.astype(np.float32).reshape(rows, columns, BINS)


def hog(mask: np.ndarray) -> np.ndarray:
    """Return a 1764-D, L2-normalised HOG vector for a 64x64 mask."""
    histograms = _cell_histograms(mask)
    windows = np.lib.stride_tricks.sliding_window_view(
        histograms, (BLOCK, BLOCK, BINS)
    )[:, :, 0]
    blocks = windows.reshape(-1, BLOCK * BLOCK * BINS)
    blocks = blocks / np.sqrt((blocks**2).sum(axis=1, keepdims=True) + EPSILON**2)
    np.clip(blocks, 0.0, 0.2, out=blocks)
    blocks /= np.sqrt((blocks**2).sum(axis=1, keepdims=True) + EPSILON**2)
    vector = blocks.reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > EPSILON else vector


def embed(mask: np.ndarray) -> np.ndarray:
    source = cv2.GaussianBlur(mask, (BLUR, BLUR), 0) if BLUR else mask
    return hog(source)


def flatten_alpha(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        colour = image[:, :, :3].astype(np.float32)
        return np.rint(colour * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return image


def template_mask(path: Path) -> np.ndarray:
    """Read template art as white foreground ink on a black background."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"failed to read template {path}")
    image = flatten_alpha(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    scale = 512.0 / max(mask.shape)
    if scale < 1.0:
        mask = cv2.resize(
            mask,
            (
                max(1, int(round(mask.shape[1] * scale))),
                max(1, int(round(mask.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )
        mask = np.where(mask >= 96, 255, 0).astype(np.uint8)
    return mask


def canonical(mask: np.ndarray, size: int = SIZE, margin: float = 0.10) -> np.ndarray:
    """Crop ink, preserve its aspect ratio and centre it on a square canvas."""
    canvas = np.zeros((size, size), np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return canvas
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    inner = max(1, int(round(size * (1.0 - 2.0 * margin))))
    scale = min(inner / crop.shape[1], inner / crop.shape[0])
    width = max(1, int(round(crop.shape[1] * scale)))
    height = max(1, int(round(crop.shape[0] * scale)))
    resized = cv2.resize(
        crop,
        (width, height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST,
    )
    resized = np.where(resized >= 96, 255, 0).astype(np.uint8)
    x = (size - width) // 2
    y = (size - height) // 2
    canvas[y : y + height, x : x + width] = resized
    return canvas


def rotate_mask(mask: np.ndarray, angle: float) -> np.ndarray:
    if angle % 360 == 0:
        return mask
    height, width = mask.shape
    diagonal = int(np.ceil(np.hypot(height, width)))
    padded = np.zeros((diagonal, diagonal), np.uint8)
    y = (diagonal - height) // 2
    x = (diagonal - width) // 2
    padded[y : y + height, x : x + width] = mask
    matrix = cv2.getRotationMatrix2D((diagonal / 2.0, diagonal / 2.0), angle, 1.0)
    return cv2.warpAffine(
        padded,
        matrix,
        (diagonal, diagonal),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def largest_components(mask: np.ndarray, keep_ratio: float = 0.12) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(count, bool)
    keep[1:] = areas >= keep_ratio * areas.max()
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def clean_ink_mask(
    mask: np.ndarray,
    keep_ratio: float = 0.12,
    thickness_ratio: float = 0.45,
    elongation: float = 7.0,
) -> np.ndarray:
    """Remove small and line-like connected components in one labelling pass."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return mask
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    big_enough = areas >= keep_ratio * areas[1:].max()

    distance = cv2.distanceTransform(
        cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
        cv2.DIST_L2,
        3,
    )[1:-1, 1:-1]
    thickness = np.zeros(count, np.float32)
    for label in range(1, count):
        if not big_enough[label]:
            continue
        x, y, width, height = (int(value) for value in stats[label][:4])
        window = labels[y : y + height, x : x + width] == label
        thickness[label] = distance[y : y + height, x : x + width][window].max()
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    line_like = (thickness < thickness_ratio * thickness.max()) & (
        extent > elongation * np.maximum(thickness, 0.5)
    )
    keep = big_enough & ~line_like
    keep[0] = False
    cleaned = np.where(keep[labels], 255, 0).astype(np.uint8)
    if cleaned.any():
        return cleaned
    fallback = big_enough.copy()
    fallback[0] = False
    return np.where(fallback[labels], 255, 0).astype(np.uint8)


def shape_features(mask: np.ndarray) -> np.ndarray:
    """Return fill, elongation, holes and compactness for one silhouette."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 8:
        return np.zeros(4, np.float32)
    covariance = np.cov(np.stack([xs - xs.mean(), ys - ys.mean()]))
    values = np.sort(np.linalg.eigvalsh(covariance))
    elongation = float(np.sqrt(max(values[0], 1e-6) / max(values[1], 1e-6)))
    area = float(len(xs))
    box = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    holes = 0 if hierarchy is None else int((hierarchy[0][:, 3] >= 0).sum())
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    return np.array(
        [
            area / max(box, 1.0),
            elongation,
            min(holes, 6) / 6.0,
            float(np.clip(4.0 * np.pi * area / max(perimeter**2, 1.0), 0.0, 1.0)),
        ],
        np.float32,
    )


def linear(
    weights: dict[str, np.ndarray], prefix: str, vector: np.ndarray
) -> np.ndarray:
    """Apply a stored linear head; retained MLP support documents asset format."""
    if f"{prefix}_0_weight" in weights:
        hidden = np.maximum(
            weights[f"{prefix}_0_weight"] @ vector + weights[f"{prefix}_0_bias"],
            0.0,
        )
        return weights[f"{prefix}_2_weight"] @ hidden + weights[f"{prefix}_2_bias"]
    return weights[f"{prefix}_weight"] @ vector + weights[f"{prefix}_bias"]
