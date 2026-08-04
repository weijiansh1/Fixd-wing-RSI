"""Minimal, evidence-friendly preprocessing for marker recognition.

The predicted inner quadrilateral is expanded by 1.25x and that outer frame is
warped directly to 256x256.  All masks use white ink on a black background.
"""
from __future__ import annotations

import cv2
import numpy as np


CANONICAL_SIZE = 256
CONTEXT_SCALE = 1.25
CENTRE_TOLERANCE = 32
CLEANUP_EDGE_MARGIN_RATIO = 0.04
CLEANUP_ELONGATION_RATIO = 5.0


def ordered_inner(points: np.ndarray) -> np.ndarray:
    """Convert heatmap order TR, BR, BL, TL to cyclic TL, TR, BR, BL."""
    points = np.asarray(points, np.float32)
    if points.shape != (4, 2):
        raise ValueError(f"expected four inner points, got {points.shape}")
    return points[[3, 0, 1, 2]]


def warp_panel(image: np.ndarray, inner_points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Warp the expanded outer frame once and derive the true inner polygon in it."""
    corners = ordered_inner(inner_points)
    dst = np.asarray([[0, 0], [255, 0], [255, 255], [0, 255]], np.float32)
    strict = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, dst), (256, 256),
                                 flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(245, 245, 245))
    centre = corners.mean(axis=0)
    contextual = centre + CONTEXT_SCALE * (corners - centre)
    outer_h = cv2.getPerspectiveTransform(contextual, dst)
    expanded = cv2.warpPerspective(image, outer_h, (256, 256),
                                   flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(245, 245, 245))
    # Do not approximate this polygon by a fixed central square: under
    # perspective it is generally a quadrilateral with unequal offsets.
    inner_in_outer = cv2.perspectiveTransform(corners.reshape(1, 4, 2), outer_h)[0]
    return strict, expanded, inner_in_outer


def white_region(panel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv, lab = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV), cv2.cvtColor(panel, cv2.COLOR_BGR2LAB)
    floor = int(np.clip(np.percentile(lab[:, :, 0], 48), 85, 190))
    white = np.where((hsv[:, :, 1] <= 105) & (hsv[:, :, 2] >= 80) & (lab[:, :, 0] >= floor), 255, 0).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Keypoint noise can move the actual white panel slightly away from the
    # exact canonical centre.  Accept a contour intersecting this 64x64 centre
    # tolerance area, but still reject arbitrary white regions near the edge.
    offsets = range(-CENTRE_TOLERANCE, CENTRE_TOLERANCE + 1, 16)
    centre_samples = [(128.0 + dx, 128.0 + dy) for dy in offsets for dx in offsets]
    candidates = [c for c in contours if any(cv2.pointPolygonTest(c, p, False) >= 0 for p in centre_samples)]
    if not candidates:
        raise ValueError("no white region in centre tolerance area")
    region = np.zeros(white.shape, np.uint8)
    cv2.fillConvexPoly(region, cv2.convexHull(max(candidates, key=cv2.contourArea)), 255)
    safe = cv2.erode(region, np.ones((9, 9), np.uint8))
    if not np.any(safe):
        raise ValueError("white region vanished after safety inset")
    return region, safe


def otsu_ink(panel: np.ndarray, safe: np.ndarray) -> tuple[np.ndarray, int]:
    gray, hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY), cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    threshold = int(cv2.threshold(gray[safe > 0].reshape(-1, 1), 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    ink = ((gray < threshold) & ((hsv[:, :, 1] < 150) | (hsv[:, :, 2] < 82)) & (safe > 0)).astype(np.uint8) * 255
    return ink, threshold


def remove_strip_components(ink: np.ndarray, safe_region: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reproduce the boundary-line cleanup used by the frozen matcher.

    The matcher and its head selector were calibrated on masks where thin,
    elongated remnants at the edge of the safe white region had been removed.
    The decision is purely geometric: after a 2x2 opening, remove a component
    only when its long side is at least five times its short side and its box is
    within four percent of a safe-region edge.
    """
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    x1, y1, x2, y2 = _safe_box(safe_region)
    edge_margin = max(1, round(CLEANUP_EDGE_MARGIN_RATIO * min(x2 - x1, y2 - y1)))
    count, ids, stats, _ = cv2.connectedComponentsWithStats(opened)
    cleaned = opened.copy()
    removed: list[int] = []
    for index in range(1, count):
        x, y, width, height, _ = (int(value) for value in stats[index])
        elongated = (
            max(width, height) >= CLEANUP_ELONGATION_RATIO * min(width, height)
        )
        near_edge = (
            x - x1 <= edge_margin
            or y - y1 <= edge_margin
            or x2 - (x + width) <= edge_margin
            or y2 - (y + height) <= edge_margin
        )
        if elongated and near_edge:
            cleaned[ids == index] = 0
            removed.append(index)
    return cleaned, removed


def _safe_box(safe: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(safe > 0)
    x1, x2, y1, y2 = int(xs.min()), int(xs.max() + 1), int(ys.min()), int(ys.max() + 1)
    return x1, y1, x2, y2


def _normalise_digit(value: np.ndarray) -> np.ndarray:
    ys, xs = np.where(value > 0)
    output = np.zeros((256, 128), np.uint8)
    if not len(xs):
        return output
    crop = value[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    # 128x256 cell: retain an equal 10 px horizontal and 19 px vertical margin.
    scale = min(108 / crop.shape[1], 218 / crop.shape[0])
    crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                      interpolation=cv2.INTER_NEAREST)
    y, x = (256 - crop.shape[0]) // 2, (128 - crop.shape[1]) // 2
    output[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return output


def split_digits(clean: np.ndarray, safe: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    x1, y1, x2, y2 = _safe_box(safe)
    mid, half = (x1 + x2) / 2, .10 * (x2 - x1)
    count, ids, stats, _ = cv2.connectedComponentsWithStats(clean)
    middle_clean, removed = clean.copy(), []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        centre = x + .5 * w
        enclosed = x >= mid - half and x + w <= mid + half
        small = area <= .030 * (x2 - x1) * (y2 - y1) and h <= .34 * (y2 - y1)
        tall = abs(centre - mid) <= .09 * (x2 - x1) and w <= .06 * (x2 - x1) and h >= .38 * (y2 - y1)
        if (enclosed and small) or tall:
            middle_clean[ids == index] = 0
            removed.append(index)
    projection = np.count_nonzero(middle_clean[y1:y2, x1:x2], axis=0)
    radius = max(3, round(.08 * (x2 - x1)))
    nominal = (x2 - x1) / 2
    lo, hi = max(1, round(nominal - radius)), min(len(projection) - 1, round(nominal + radius))
    split = x1 + lo + int(np.argmin(projection[lo:hi + 1]))
    count, ids, stats, _ = cv2.connectedComponentsWithStats(middle_clean)
    left_full, right_full = np.zeros_like(clean), np.zeros_like(clean)
    for index in range(1, count):
        x, _, w, _, _ = (int(v) for v in stats[index])
        (left_full if x + .5 * w < split else right_full)[ids == index] = 255
    overlap, outer = max(3, round(.08 * (x2 - x1))), max(3, round(.04 * (x2 - x1)))
    left = _normalise_digit(left_full[y1:y2, max(0, x1 - outer):min(256, split + overlap)])
    right = _normalise_digit(right_full[y1:y2, max(0, split - overlap):min(256, x2 + outer)])
    overlay = cv2.cvtColor(middle_clean, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 255), 1)
    cv2.rectangle(overlay, (round(mid-half), y1), (round(mid+half), y2 - 1), (255, 255, 0), 1)
    cv2.line(overlay, (split, y1), (split, y2 - 1), (0, 255, 0), 1)
    return left, right, overlay, {"safe_box": [x1, y1, x2, y2], "split": split, "removed_middle": removed}


def preprocess(image: np.ndarray, inner_points: np.ndarray) -> dict[str, object]:
    strict, contextual, inner_in_outer = warp_panel(image, inner_points)
    inner_region = np.zeros((CANONICAL_SIZE, CANONICAL_SIZE), np.uint8)
    cv2.fillConvexPoly(inner_region, np.round(inner_in_outer).astype(np.int32), 255)
    white, safe = white_region(contextual)
    raw_ink, threshold = otsu_ink(contextual, safe)
    clean, removed_strips = remove_strip_components(raw_ink, safe)
    left, right, split_overlay, digit_info = split_digits(clean, safe)
    return {"inner_256": strict, "expanded_1p16_256": contextual, "white_region": white,
            "safe_region": safe, "inner_region": inner_region, "otsu_ink": raw_ink, "clean_ink": clean,
            "left_digit": left, "right_digit": right, "target": clean,
            "split_overlay": split_overlay, "otsu_threshold": threshold,
            "cleanup_method": "opened_safe_edge_elongated_v1",
            "cleanup_edge_margin_ratio": CLEANUP_EDGE_MARGIN_RATIO,
            "cleanup_elongation_ratio": CLEANUP_ELONGATION_RATIO,
            "removed_strip_components": removed_strips, **digit_info}
