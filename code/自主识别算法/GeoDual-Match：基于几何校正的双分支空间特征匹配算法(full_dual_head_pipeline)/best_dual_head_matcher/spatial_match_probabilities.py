#!/usr/bin/env python3
"""Best current matcher for the 2026-08-03 full preprocessing experiment.

The runtime path is deliberately label-free:

1. compute the digit and target candidates from the evidence masks;
2. let independent digit and target selectors validate their own head;
3. return digit, target, or ambiguous.

Trusted labels are accepted only for selector rebuilding and optional reporting.
They never select a branch or alter a class score.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import spatial_features


EXPERIMENT_ROOT = Path(__file__).resolve().parent


DIGIT_ANGLES = (-8.0, -4.0, 0.0, 4.0, 8.0)
DIGIT_TEMPLATE_TEMPERATURE = 0.05
DIGIT_CLASSIFIER_WEIGHT = 0.7
DIGIT_ROW_TEMPERATURE = 0.02
DIGIT_ROW_WEIGHT = 0.5
DIGIT_KEEP_RATIO = 1.0
DIGIT_HOLE_MIN_AREA_RATIO = 0.002
DIGIT_HOLE_WEIGHT = 0.7

TARGET_PATTERN = re.compile(r"^(?P<label>\d{2}-.+)_rot(?P<angle>000|090|180|270)$")
EVIDENCE_PATTERN = re.compile(r"^\d{3}_.+")
TARGET_TILTS = (-8.0, 0.0, 8.0)
TARGET_TEMPERATURE = 0.05
TARGET_SHAPE_WEIGHT = 0.5
TARGET_KEEP_RATIO = 0.005
TARGET_EDGE_MARGIN_RATIO = 0.04

SELECTOR_FEATURE_VERSION = "dual-head-spatial-code-confidence-v3"
DIGIT_SELECTOR_C = 0.03
TARGET_SELECTOR_C = 1.0
DIGIT_SELECTOR_THRESHOLD = 0.50
TARGET_SELECTOR_THRESHOLD = 0.40
GEOMETRY_FEATURE_NAMES = (
    "ink_fraction",
    "bbox_width_ratio",
    "bbox_height_ratio",
    "bbox_fill",
    "centroid_x",
    "centroid_y",
    "component_count",
    "hole_count",
    "aspect_ratio",
)
SELECTOR_INPUT_FEATURE_NAMES = (
    *(f"left_{name}" for name in GEOMETRY_FEATURE_NAMES),
    *(f"right_{name}" for name in GEOMETRY_FEATURE_NAMES),
    *(f"full_{name}" for name in GEOMETRY_FEATURE_NAMES),
    "pair_area_log_ratio",
    "pair_centroid_y_gap",
    "pair_height_gap",
    "pair_aspect_gap",
    "pair_row_correlation",
    "digit_left_top",
    "digit_left_margin",
    "digit_left_entropy",
    "digit_right_top",
    "digit_right_margin",
    "digit_right_entropy",
    "digit_joint_top",
    "target_code_top",
    "target_code_margin",
    "target_code_entropy",
    "target_code_distance",
    "target_code_distance_margin",
    "target_code_hog_distance",
    "target_code_shape_distance",
)
RAW_SELECTOR_PREFIXES = ("left_", "right_", "full_", "pair_")
DIGIT_SELECTOR_FEATURE_NAMES = tuple(
    name
    for name in SELECTOR_INPUT_FEATURE_NAMES
    if name.startswith(RAW_SELECTOR_PREFIXES) or name.startswith("digit_")
)
TARGET_SELECTOR_FEATURE_NAMES = tuple(
    name
    for name in SELECTOR_INPUT_FEATURE_NAMES
    if name.startswith(RAW_SELECTOR_PREFIXES) or name.startswith("target_")
)
DIGIT_SELECTOR_INDICES = np.array(
    [SELECTOR_INPUT_FEATURE_NAMES.index(name) for name in DIGIT_SELECTOR_FEATURE_NAMES]
)
TARGET_SELECTOR_INDICES = np.array(
    [SELECTOR_INPUT_FEATURE_NAMES.index(name) for name in TARGET_SELECTOR_FEATURE_NAMES]
)

TEMPLATE_EMBEDDING_VERSION = "dual-head-template-embeddings-v3"
FULL_MASK_SHAPE = (256, 256)
DIGIT_MASK_SHAPE = (256, 128)
DIRECTORY_MASK_FILENAMES = {
    "full": (
        "full_mask.png",
        "08_opened_strip_clean.png",
        "12_target_256x256.png",
    ),
    "left": ("left_digit_mask.png", "10_left_digit_128x256.png"),
    "right": ("right_digit_mask.png", "11_right_digit_128x256.png"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the single best digit/target matcher on evidence masks."
    )
    parser.add_argument("--experiment-root", type=Path, default=EXPERIMENT_ROOT)
    parser.add_argument(
        "--embedding-bank",
        type=Path,
        help="Compiled template_embeddings.npz; defaults to the experiment root.",
    )
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--selector-model", type=Path)
    single_input = parser.add_mutually_exclusive_group()
    single_input.add_argument(
        "--input-dir",
        type=Path,
        help=(
            "Infer one preprocessed sample directory. It may use the stable "
            "full_mask/left_digit_mask/right_digit_mask names or archived stage names."
        ),
    )
    single_input.add_argument(
        "--full-mask",
        type=Path,
        help="Infer one sample from an explicit 256x256 full ink mask.",
    )
    parser.add_argument(
        "--left-mask",
        type=Path,
        help="Explicit 256x128 left-digit ink mask; requires --full-mask.",
    )
    parser.add_argument(
        "--right-mask",
        type=Path,
        help="Explicit 256x128 right-digit ink mask; requires --full-mask.",
    )
    parser.add_argument(
        "--sample-id",
        help="Optional identifier included in a single-sample result.",
    )
    parser.add_argument(
        "--sample-stem",
        help="Optional logical sample name included in a single-sample result.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Optional JSON path for a single-sample result; stdout is always emitted.",
    )
    parser.add_argument(
        "--branch",
        choices=("auto", "digit", "target"),
        default="auto",
        help="Use auto routing, or lock a branch when mission context guarantees it.",
    )
    parser.add_argument(
        "--trusted-labels",
        type=Path,
        help="Optional certain-label JSON for selector rebuilding or reference reporting.",
    )
    parser.add_argument(
        "--rebuild-selectors",
        action="store_true",
        help="Refit and audit both selectors, then save their NumPy model.",
    )
    parser.add_argument("--output-stem", default="best_match_results")
    args = parser.parse_args()
    explicit_masks = (args.full_mask, args.left_mask, args.right_mask)
    if any(path is not None for path in explicit_masks) and not all(
        path is not None for path in explicit_masks
    ):
        parser.error(
            "--full-mask, --left-mask and --right-mask must be supplied together"
        )
    if args.input_dir is not None and (
        args.left_mask is not None or args.right_mask is not None
    ):
        parser.error("--input-dir cannot be combined with explicit mask paths")
    if args.rebuild_selectors and (
        args.input_dir is not None or args.full_mask is not None
    ):
        parser.error("--rebuild-selectors is a batch-only operation")
    if args.output_json is not None and (
        args.input_dir is None and args.full_mask is None
    ):
        parser.error("--output-json is only valid for single-sample inference")
    single_sample = args.input_dir is not None or args.full_mask is not None
    if single_sample and args.trusted_labels is not None:
        parser.error("--trusted-labels is not accepted by single-sample inference")
    if not single_sample and (
        args.sample_id is not None or args.sample_stem is not None
    ):
        parser.error("--sample-id and --sample-stem require a single-sample input")
    return args


def softmax(values: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(values, np.float64) / temperature
    scaled -= scaled.max()
    probabilities = np.exp(scaled)
    return probabilities / probabilities.sum()


def log_softmax(values: np.ndarray) -> np.ndarray:
    shifted = np.asarray(values, np.float64) - np.max(values)
    return shifted - np.log(np.exp(shifted).sum())


def read_mask(path: Path, template: bool = False) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"failed to read {path}")
    if template:
        _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return mask
    return np.where(image >= 128, 255, 0).astype(np.uint8)


def digit_hole_count(mask: np.ndarray) -> int:
    """Count material enclosed background regions in a canonical digit mask."""
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return 0
    minimum_area = DIGIT_HOLE_MIN_AREA_RATIO * mask.size
    return sum(
        int(item[3]) >= 0
        and abs(float(cv2.contourArea(contours[index]))) >= minimum_area
        for index, item in enumerate(hierarchy[0])
    )


def normalise_input_mask(
    value: np.ndarray, name: str, expected_shape: tuple[int, int]
) -> np.ndarray:
    """Validate an API mask and return a contiguous 0/255 uint8 ink mask."""
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be a 2-D ink mask, got shape {array.shape}; "
            "raw BGR/RGB images require an upstream preprocessor"
        )
    if array.shape != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape} (height, width), "
            f"got {array.shape}"
        )
    if not (np.issubdtype(array.dtype, np.number) or array.dtype == np.bool_):
        raise TypeError(f"{name} must contain numeric or boolean values")
    if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")

    maximum = float(array.max()) if array.size else 0.0
    threshold = 0.5 if maximum <= 1.0 else 128.0
    mask = np.ascontiguousarray(np.where(array >= threshold, 255, 0), dtype=np.uint8)
    ink_fraction = float(np.count_nonzero(mask) / mask.size)
    if ink_fraction > 0.75:
        raise ValueError(
            f"{name} has {ink_fraction:.1%} foreground; expected white ink on a "
            "black background (the mask is probably inverted)"
        )
    return mask


def _directory_mask_path(directory: Path, role: str) -> Path:
    candidates = [directory / name for name in DIRECTORY_MASK_FILENAMES[role]]
    for path in candidates:
        if path.is_file():
            return path
    names = ", ".join(path.name for path in candidates)
    raise RuntimeError(
        f"missing {role} mask under {directory}; expected one of: {names}"
    )


@dataclass(frozen=True)
class MaskInputs:
    """Stable matcher input: three already-rectified binary ink masks."""

    full_mask: np.ndarray
    left_digit_mask: np.ndarray
    right_digit_mask: np.ndarray
    sample_id: str = "input"
    stem: str = "input"
    source: str = "input"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "full_mask",
            normalise_input_mask(self.full_mask, "full_mask", FULL_MASK_SHAPE),
        )
        object.__setattr__(
            self,
            "left_digit_mask",
            normalise_input_mask(
                self.left_digit_mask, "left_digit_mask", DIGIT_MASK_SHAPE
            ),
        )
        object.__setattr__(
            self,
            "right_digit_mask",
            normalise_input_mask(
                self.right_digit_mask, "right_digit_mask", DIGIT_MASK_SHAPE
            ),
        )
        if not np.any(self.full_mask):
            raise ValueError("full_mask contains no foreground ink")
        if not (np.any(self.left_digit_mask) or np.any(self.right_digit_mask)):
            raise ValueError("both digit masks are empty; preprocessing likely failed")
        for field_name in ("sample_id", "stem", "source"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} cannot be empty")

    @classmethod
    def from_paths(
        cls,
        full_mask: Path,
        left_digit_mask: Path,
        right_digit_mask: Path,
        *,
        sample_id: str = "input",
        stem: str | None = None,
        source: str | None = None,
    ) -> MaskInputs:
        paths = tuple(
            Path(path).expanduser().resolve()
            for path in (full_mask, left_digit_mask, right_digit_mask)
        )
        return cls(
            full_mask=read_mask(paths[0]),
            left_digit_mask=read_mask(paths[1]),
            right_digit_mask=read_mask(paths[2]),
            sample_id=sample_id,
            stem=stem or paths[0].stem,
            source=source or str(paths[0]),
        )

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        *,
        sample_id: str | None = None,
        stem: str | None = None,
    ) -> MaskInputs:
        directory = Path(directory).expanduser().resolve()
        if not directory.is_dir():
            raise RuntimeError(f"input directory not found: {directory}")
        derived_id, separator, derived_stem = directory.name.partition("_")
        archived_name = bool(separator and derived_id.isdigit())
        logical_id = sample_id or (derived_id if archived_name else directory.name)
        logical_stem = stem or (derived_stem if archived_name else directory.name)
        full_path = _directory_mask_path(directory, "full")
        left_path = _directory_mask_path(directory, "left")
        right_path = _directory_mask_path(directory, "right")
        return cls.from_paths(
            full_path,
            left_path,
            right_path,
            sample_id=logical_id,
            stem=logical_stem,
            source=f"{logical_stem}.jpg" if archived_name else str(directory),
        )


def remove_edge_fragments(mask: np.ndarray, margin_ratio: float) -> np.ndarray:
    """Remove non-primary components close to the rectified panel boundary."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 2:
        return mask

    primary = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    height, width = mask.shape
    margin = margin_ratio * min(height, width)
    keep = np.zeros(count, bool)
    keep[primary] = True
    for label in range(1, count):
        if label == primary:
            continue
        x, y, component_width, component_height, _ = map(int, stats[label])
        edge_distance = min(
            x,
            y,
            width - (x + component_width),
            height - (y + component_height),
        )
        keep[label] = edge_distance > margin
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def prepare_mask(mask: np.ndarray, group: str) -> np.ndarray:
    if group == "digit":
        # Every single-digit template is one connected component.  Retaining
        # anything else lets detached panel-border fragments define the crop.
        cleaned = spatial_features.largest_components(mask, keep_ratio=DIGIT_KEEP_RATIO)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    else:
        cleaned = spatial_features.clean_ink_mask(mask, keep_ratio=TARGET_KEEP_RATIO)
        cleaned = remove_edge_fragments(cleaned, TARGET_EDGE_MARGIN_RATIO)
    return spatial_features.canonical(cleaned, spatial_features.SIZE)


def feature(mask: np.ndarray) -> np.ndarray:
    return spatial_features.embed(mask)


def row_profile(mask: np.ndarray) -> np.ndarray:
    """Horizontal ink projection, centred and L2-normalised."""
    profile = (mask > 0).mean(axis=1).astype(np.float32)
    profile -= profile.mean()
    norm = float(np.linalg.norm(profile))
    return profile / norm if norm > 1e-9 else profile


def top_entries(
    probabilities: dict[str, float], limit: int = 5
) -> list[dict[str, object]]:
    ranked = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"label": label, "probability": round(float(probability), 8)}
        for label, probability in ranked[:limit]
    ]


class TemplateEmbeddings:
    """Validated, immutable runtime representation of all 58 source templates."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise RuntimeError(f"template embedding bank not found: {self.path}")
        required = {
            "format_version",
            "canonical_size",
            "hog_dimensions",
            "digit_labels",
            "digit_angles",
            "digit_features",
            "digit_rows",
            "digit_holes",
            "target_labels",
            "target_tilts",
            "target_features",
            "target_shapes",
            "source_manifest_json",
        }
        with np.load(self.path, allow_pickle=False) as data:
            missing = sorted(required - set(data.files))
            if missing:
                raise RuntimeError(
                    f"template embedding bank {self.path} is missing: {missing}"
                )
            version = str(data["format_version"].item())
            canonical_size = int(data["canonical_size"].item())
            hog_dimensions = int(data["hog_dimensions"].item())
            self.digit_labels = tuple(str(value) for value in data["digit_labels"])
            self.digit_angles = np.asarray(data["digit_angles"], np.float64).copy()
            self.digit_features = np.asarray(data["digit_features"], np.float32).copy()
            self.digit_rows = np.asarray(data["digit_rows"], np.float32).copy()
            self.digit_holes = np.asarray(data["digit_holes"], np.int16).copy()
            self.target_labels = tuple(str(value) for value in data["target_labels"])
            self.target_tilts = np.asarray(data["target_tilts"], np.float64).copy()
            self.target_features = np.asarray(
                data["target_features"], np.float32
            ).copy()
            self.target_shapes = np.asarray(data["target_shapes"], np.float32).copy()
            self.source_manifest = json.loads(str(data["source_manifest_json"].item()))

        if version != TEMPLATE_EMBEDDING_VERSION:
            raise RuntimeError(
                f"unsupported template embedding version {version!r}; "
                f"expected {TEMPLATE_EMBEDDING_VERSION!r}"
            )
        if canonical_size != spatial_features.SIZE or hog_dimensions != 1764:
            raise RuntimeError(
                "template embedding bank has incompatible canonical/HOG dimensions"
            )
        if self.digit_labels != tuple(str(value) for value in range(10)):
            raise RuntimeError(
                "template embedding bank must contain digits 0 through 9"
            )
        if not np.array_equal(self.digit_angles, np.asarray(DIGIT_ANGLES)):
            raise RuntimeError(
                "template embedding bank digit angles do not match runtime"
            )
        if not np.array_equal(self.target_tilts, np.asarray(TARGET_TILTS)):
            raise RuntimeError(
                "template embedding bank target tilts do not match runtime"
            )

        expected_shapes = {
            "digit_features": (10, len(DIGIT_ANGLES), hog_dimensions),
            "digit_rows": (10, len(DIGIT_ANGLES), spatial_features.SIZE),
            "digit_holes": (10, len(DIGIT_ANGLES)),
            "target_features": (48, len(TARGET_TILTS), hog_dimensions),
            "target_shapes": (48, len(TARGET_TILTS), 4),
        }
        invalid_shapes = {
            name: (getattr(self, name).shape, shape)
            for name, shape in expected_shapes.items()
            if getattr(self, name).shape != shape
        }
        if invalid_shapes:
            raise RuntimeError(
                f"invalid template embedding tensor shapes: {invalid_shapes}"
            )
        if len(self.target_labels) != 48 or len(set(self.target_labels)) != 48:
            raise RuntimeError("template embedding bank must contain 48 unique targets")
        for label in self.target_labels:
            if TARGET_PATTERN.fullmatch(label) is None:
                raise RuntimeError(f"invalid target label metadata: {label!r}")
        if int(self.source_manifest.get("source_template_count", -1)) != 58:
            raise RuntimeError(
                "template embedding source manifest must contain 58 files"
            )
        for name in expected_shapes:
            matrix = getattr(self, name)
            if not np.isfinite(matrix).all():
                raise RuntimeError(f"template embedding tensor {name} is not finite")
            matrix.setflags(write=False)


class DigitClassifier:
    """Label-agnostic digit scores with a template-derived topology refinement."""

    def __init__(self, path: Path, embeddings: TemplateEmbeddings) -> None:
        required = ("left_weight", "left_bias", "right_weight", "right_bias")
        with np.load(path, allow_pickle=False) as data:
            missing_weights = [key for key in required if key not in data.files]
            if missing_weights:
                raise RuntimeError(
                    f"digit classifier {path} is missing weights: {missing_weights}"
                )
            self.weights = {key: np.asarray(data[key]).copy() for key in required}

        self.template_features = embeddings.digit_features
        self.template_rows = embeddings.digit_rows
        self.template_holes = embeddings.digit_holes
        feature_count = self.template_features.shape[-1]
        expected_shapes = {
            "left_weight": (10, feature_count),
            "left_bias": (10,),
            "right_weight": (10, feature_count),
            "right_bias": (10,),
        }
        invalid = {
            key: (value.shape, expected_shapes[key])
            for key, value in self.weights.items()
            if value.shape != expected_shapes[key]
        }
        if invalid:
            raise RuntimeError(f"invalid digit classifier tensor shapes: {invalid}")

    def predict_variants(
        self, mask: np.ndarray, side: str
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Return frozen base scores and their hole-topology refinement."""
        embedded = feature(mask)
        learned = log_softmax(spatial_features.linear(self.weights, side, embedded))
        template_similarities = (self.template_features @ embedded).max(axis=1)
        template_hog = log_softmax(template_similarities / DIGIT_TEMPLATE_TEMPERATURE)
        spatial_hog = (
            1.0 - DIGIT_CLASSIFIER_WEIGHT
        ) * template_hog + DIGIT_CLASSIFIER_WEIGHT * learned

        projection = row_profile(mask)
        row_similarities = (self.template_rows @ projection).max(axis=1)
        row_scores = log_softmax(row_similarities / DIGIT_ROW_TEMPERATURE)
        base_scores = (
            1.0 - DIGIT_ROW_WEIGHT
        ) * spatial_hog + DIGIT_ROW_WEIGHT * row_scores
        query_holes = digit_hole_count(mask)
        hole_distances = np.min(
            np.abs(self.template_holes - query_holes), axis=1
        ).astype(np.float64)
        component_predictions = {
            "trained_hog": str(int(np.argmax(learned))),
            "template_hog": str(int(np.argmax(template_hog))),
            "row_profile": str(int(np.argmax(row_scores))),
        }

        def result(scores: np.ndarray, *, topology_applied: bool) -> dict[str, object]:
            values = softmax(scores)
            probabilities = {
                str(index): float(value) for index, value in enumerate(values)
            }
            winner_index = int(np.argmax(values))
            winner = str(winner_index)
            return {
                "prediction": winner,
                "probability": float(values[winner_index]),
                "component_predictions": component_predictions,
                "topology": {
                    "applied": topology_applied,
                    "query_hole_count": query_holes,
                    "candidate_hole_distances": {
                        str(index): float(value)
                        for index, value in enumerate(hole_distances)
                    },
                    "weight": DIGIT_HOLE_WEIGHT,
                    "minimum_area_ratio": DIGIT_HOLE_MIN_AREA_RATIO,
                },
                "probabilities": probabilities,
                "top5": top_entries(probabilities),
            }

        refined_scores = base_scores - DIGIT_HOLE_WEIGHT * hole_distances
        return (
            result(base_scores, topology_applied=False),
            result(refined_scores, topology_applied=True),
        )

    def predict(self, mask: np.ndarray, side: str) -> dict[str, object]:
        """Return the topology-refined digit prediction."""
        _, refined = self.predict_variants(mask, side)
        return refined


class TargetMatcher:
    """HOG plus silhouette matching over 48 independent oriented codes."""

    def __init__(self, embeddings: TemplateEmbeddings) -> None:
        self.output_labels = list(embeddings.target_labels)
        self.matrix = embeddings.target_features
        self.shape_matrix = embeddings.target_shapes

    def predict(self, mask: np.ndarray) -> dict[str, object]:
        query = feature(mask)
        hog_distances = 1.0 - self.matrix @ query
        shape_distances = np.zeros_like(hog_distances)
        if TARGET_SHAPE_WEIGHT:
            shape = spatial_features.shape_features(mask)
            shape_distances = TARGET_SHAPE_WEIGHT * np.abs(
                self.shape_matrix - shape
            ).mean(axis=2)
        variant_distances = hog_distances + shape_distances
        best_tilts = np.argmin(variant_distances, axis=1)
        code_indices = np.arange(len(self.output_labels))
        distances = variant_distances[code_indices, best_tilts]
        values = softmax(-distances, TARGET_TEMPERATURE)
        exact = {
            label: float(value) for label, value in zip(self.output_labels, values)
        }

        winner_index = int(np.argmin(distances))
        winner_tilt = int(best_tilts[winner_index])
        ranked_distances = np.sort(distances)
        winner = self.output_labels[winner_index]
        match = TARGET_PATTERN.fullmatch(winner)
        assert match is not None
        return {
            "prediction": winner,
            "probability": float(values[winner_index]),
            "distance": float(distances[winner_index]),
            "distance_margin": float(ranked_distances[1] - ranked_distances[0]),
            "hog_distance": float(hog_distances[winner_index, winner_tilt]),
            "shape_distance": float(shape_distances[winner_index, winner_tilt]),
            "class_prediction": match.group("label"),
            "orientation_deg": int(match.group("angle")),
            "probabilities": exact,
            "top5": top_entries(exact),
        }


def digit_candidate(
    left_mask: np.ndarray, right_mask: np.ndarray, classifier: DigitClassifier
) -> dict[str, object]:
    left = classifier.predict(prepare_mask(left_mask, "digit"), "left")
    right = classifier.predict(prepare_mask(right_mask, "digit"), "right")
    prediction = str(left["prediction"]) + str(right["prediction"])
    joint = {
        first + second: float(first_probability * second_probability)
        for first, first_probability in left["probabilities"].items()
        for second, second_probability in right["probabilities"].items()
    }
    return {
        "branch": "digit",
        "prediction": prediction,
        "probability": float(joint[prediction]),
        "left": left,
        "right": right,
        "top5": top_entries(joint),
    }


def target_candidate(
    full_mask: np.ndarray, matcher: TargetMatcher
) -> dict[str, object]:
    result = matcher.predict(prepare_mask(full_mask, "target"))
    result["branch"] = "target"
    return result


def geometry_features(mask: np.ndarray) -> np.ndarray:
    """Nine raw-mask spatial features shared by both audited selectors."""
    binary = (mask > 0).astype(np.uint8)
    ys, xs = np.where(binary)
    height, width = binary.shape
    if len(xs) == 0:
        return np.zeros(9, np.float64)

    count, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    areas = stats[1:, cv2.CC_STAT_AREA] if count > 1 else np.empty(0, dtype=np.int32)
    largest = max(int(areas.max()) if len(areas) else 1, 1)
    components = int((areas >= 0.03 * largest).sum())
    box_width = int(xs.max() - xs.min() + 1)
    box_height = int(ys.max() - ys.min() + 1)
    _, hierarchy = cv2.findContours(
        binary * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    holes = 0 if hierarchy is None else int((hierarchy[0, :, 3] >= 0).sum())
    return np.array(
        [
            len(xs) / (height * width),
            box_width / width,
            box_height / height,
            len(xs) / (box_width * box_height),
            xs.mean() / width,
            ys.mean() / height,
            components,
            min(holes, 4),
            box_width / max(box_height, 1),
        ],
        np.float64,
    )


def probability_features(probabilities: dict[str, float]) -> np.ndarray:
    values = np.asarray(list(probabilities.values()), np.float64)
    ranked = np.sort(values)[::-1]
    entropy = float(-(values * np.log(np.maximum(values, 1e-12))).sum())
    return np.array([ranked[0], ranked[0] - ranked[1], entropy], np.float64)


def branch_features(
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    full_mask: np.ndarray,
    digit: dict[str, object],
    target: dict[str, object],
) -> np.ndarray:
    left_geometry = geometry_features(left_mask)
    right_geometry = geometry_features(right_mask)
    full_geometry = geometry_features(full_mask)

    left_area = max(int(np.count_nonzero(left_mask)), 1)
    right_area = max(int(np.count_nonzero(right_mask)), 1)
    left_y, _ = np.where(left_mask > 0)
    right_y, _ = np.where(right_mask > 0)
    left_canonical = prepare_mask(left_mask, "digit")
    right_canonical = prepare_mask(right_mask, "digit")
    pair = np.array(
        [
            abs(np.log(left_area / right_area)),
            abs(
                (left_y.mean() if len(left_y) else 0.0)
                - (right_y.mean() if len(right_y) else 0.0)
            )
            / max(left_mask.shape[0], right_mask.shape[0]),
            abs(left_geometry[2] - right_geometry[2]),
            abs(left_geometry[8] - right_geometry[8]),
            float(row_profile(left_canonical) @ row_profile(right_canonical)),
        ],
        np.float64,
    )

    left = digit["left"]
    right = digit["right"]
    matcher = np.concatenate(
        [
            probability_features(left["probabilities"]),
            probability_features(right["probabilities"]),
            np.array([float(digit["probability"])], np.float64),
            probability_features(target["probabilities"]),
            np.array(
                [
                    float(target["distance"]),
                    float(target["distance_margin"]),
                    float(target["hog_distance"]),
                    float(target["shape_distance"]),
                ],
                np.float64,
            ),
        ]
    )
    result = np.concatenate(
        [left_geometry, right_geometry, full_geometry, pair, matcher]
    )
    if result.shape != (len(SELECTOR_INPUT_FEATURE_NAMES),):
        raise RuntimeError(f"unexpected selector feature shape {result.shape}")
    return result


@dataclass(frozen=True)
class EvidenceAnalysis:
    id: str
    stem: str
    file: str
    features: np.ndarray
    digit: dict[str, object]
    target: dict[str, object]


def analyse_inputs(
    inputs: MaskInputs,
    digit_classifier: DigitClassifier,
    target_matcher: TargetMatcher,
) -> EvidenceAnalysis:
    """Run both candidate heads and build the selector feature vector."""
    digit = digit_candidate(
        inputs.left_digit_mask, inputs.right_digit_mask, digit_classifier
    )
    target = target_candidate(inputs.full_mask, target_matcher)
    return EvidenceAnalysis(
        id=inputs.sample_id,
        stem=inputs.stem,
        file=inputs.source,
        features=branch_features(
            inputs.left_digit_mask,
            inputs.right_digit_mask,
            inputs.full_mask,
            digit,
            target,
        ),
        digit=digit,
        target=target,
    )


def analyse_directory(
    directory: Path, digit_classifier: DigitClassifier, target_matcher: TargetMatcher
) -> EvidenceAnalysis:
    sample_id, separator, _ = directory.name.partition("_")
    if not separator or not sample_id.isdigit():
        raise RuntimeError(f"unexpected evidence directory name {directory.name!r}")
    return analyse_inputs(
        MaskInputs.from_directory(directory), digit_classifier, target_matcher
    )


def evidence_directories(root: Path) -> list[Path]:
    evidence_root = root / "evidence"
    if not evidence_root.is_dir():
        raise RuntimeError(f"evidence directory not found: {evidence_root}")
    result = sorted(
        path
        for path in evidence_root.iterdir()
        if path.is_dir() and EVIDENCE_PATTERN.fullmatch(path.name)
    )
    if not result:
        raise RuntimeError(f"no evidence samples under {evidence_root}")
    return result


def load_trusted_labels(path: Path) -> dict[str, dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise RuntimeError(f"invalid trusted labels file: {path}")
    labels = {
        str(sample["stem"]): sample
        for sample in samples
        if sample.get("confidence") == "certain"
        and sample.get("group") in {"digit", "target"}
        and sample.get("label")
    }
    if not labels:
        raise RuntimeError(f"no certain digit/target labels in {path}")
    return labels


def select_branch(
    digit_probability: float,
    target_probability: float,
    digit_threshold: float,
    target_threshold: float,
) -> tuple[str, str, bool, bool]:
    """Combine two independent head-validity decisions.

    A target can produce two plausible pseudo-digits when split, while a true
    digit panel rarely produces a valid full target silhouette.  The audited
    target selector therefore vetoes the digit selector when both accept.
    """
    digit_accepted = digit_probability >= digit_threshold
    target_accepted = target_probability >= target_threshold
    if target_accepted:
        state = "both_target_veto" if digit_accepted else "target_only"
        return "target", state, digit_accepted, target_accepted
    if digit_accepted:
        return "digit", "digit_only", digit_accepted, target_accepted
    return "ambiguous", "neither", digit_accepted, target_accepted


def candidate_label(analysis: EvidenceAnalysis, branch: str) -> str:
    if branch == "digit":
        return str(analysis.digit["prediction"])
    if branch == "target":
        return str(analysis.target["class_prediction"])
    raise ValueError(f"no candidate label for branch {branch!r}")


def sigmoid(logit: float) -> float:
    if logit >= 0.0:
        return 1.0 / (1.0 + float(np.exp(-logit)))
    exponential = float(np.exp(logit))
    return exponential / (1.0 + exponential)


class HeadSelectors:
    """NumPy inference for independent digit- and target-validity models."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            version = str(data["feature_version"].item())
            full_names = tuple(
                str(value) for value in data["full_feature_names"].tolist()
            )
            digit_names = tuple(
                str(value) for value in data["digit_feature_names"].tolist()
            )
            target_names = tuple(
                str(value) for value in data["target_feature_names"].tolist()
            )
            if (
                version != SELECTOR_FEATURE_VERSION
                or full_names != SELECTOR_INPUT_FEATURE_NAMES
                or digit_names != DIGIT_SELECTOR_FEATURE_NAMES
                or target_names != TARGET_SELECTOR_FEATURE_NAMES
            ):
                raise RuntimeError(
                    f"selector model {path} does not match current feature definition"
                )
            self.digit_mean = np.asarray(data["digit_mean"], np.float64).copy()
            self.digit_scale = np.asarray(data["digit_scale"], np.float64).copy()
            self.digit_coef = np.asarray(data["digit_coef"], np.float64).copy()
            self.digit_intercept = float(data["digit_intercept"].item())
            self.digit_threshold = float(data["digit_threshold"].item())
            self.target_mean = np.asarray(data["target_mean"], np.float64).copy()
            self.target_scale = np.asarray(data["target_scale"], np.float64).copy()
            self.target_coef = np.asarray(data["target_coef"], np.float64).copy()
            self.target_intercept = float(data["target_intercept"].item())
            self.target_threshold = float(data["target_threshold"].item())
            self.audit = json.loads(str(data["audit_json"].item()))

    def probabilities(self, features: np.ndarray) -> tuple[float, float]:
        values = np.asarray(features, np.float64)
        digit_values = values[DIGIT_SELECTOR_INDICES]
        target_values = values[TARGET_SELECTOR_INDICES]
        digit_standardised = (digit_values - self.digit_mean) / self.digit_scale
        target_standardised = (target_values - self.target_mean) / self.target_scale
        digit_probability = sigmoid(
            float(self.digit_coef @ digit_standardised + self.digit_intercept)
        )
        target_probability = sigmoid(
            float(self.target_coef @ target_standardised + self.target_intercept)
        )
        return digit_probability, target_probability

    def select(self, features: np.ndarray) -> tuple[str, str, float, float, bool, bool]:
        digit_probability, target_probability = self.probabilities(features)
        branch, state, digit_accepted, target_accepted = select_branch(
            digit_probability,
            target_probability,
            self.digit_threshold,
            self.target_threshold,
        )
        return (
            branch,
            state,
            digit_probability,
            target_probability,
            digit_accepted,
            target_accepted,
        )


def capture_domain(stem: str) -> str:
    parts = stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else stem


def fit_selectors(
    path: Path,
    analyses: list[EvidenceAnalysis],
    labels: dict[str, dict[str, object]],
    labels_path: Path,
) -> dict[str, object]:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError(
            "--rebuild-selectors requires scikit-learn; normal inference does not"
        ) from exc

    selected = [analysis for analysis in analyses if analysis.stem in labels]
    if len(selected) != len(labels):
        missing = sorted(set(labels) - {analysis.stem for analysis in selected})
        raise RuntimeError(f"trusted samples missing from evidence: {missing}")
    matrix = np.stack([analysis.features for analysis in selected])
    truth = np.array(
        [labels[analysis.stem]["group"] == "digit" for analysis in selected],
        np.int64,
    )
    domains = np.array([capture_domain(analysis.stem) for analysis in selected])
    unique_domains = sorted(set(domains))
    if len(unique_domains) < 2:
        raise RuntimeError("selector audit requires at least two capture domains")

    digit_matrix = matrix[:, DIGIT_SELECTOR_INDICES]
    target_matrix = matrix[:, TARGET_SELECTOR_INDICES]
    cross_validated_digit = np.zeros(len(selected), np.float64)
    cross_validated_target = np.zeros(len(selected), np.float64)
    for held_out in unique_domains:
        train = domains != held_out
        test = ~train
        digit_fold = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=DIGIT_SELECTOR_C,
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
            ),
        )
        target_fold = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=TARGET_SELECTOR_C,
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
            ),
        )
        digit_fold.fit(digit_matrix[train], truth[train])
        target_fold.fit(target_matrix[train], 1 - truth[train])
        cross_validated_digit[test] = digit_fold.predict_proba(digit_matrix[test])[:, 1]
        cross_validated_target[test] = target_fold.predict_proba(target_matrix[test])[
            :, 1
        ]

    decisions = [
        select_branch(
            float(digit_probability),
            float(target_probability),
            DIGIT_SELECTOR_THRESHOLD,
            TARGET_SELECTOR_THRESHOLD,
        )
        for digit_probability, target_probability in zip(
            cross_validated_digit, cross_validated_target
        )
    ]
    routed = [decision[0] for decision in decisions]
    accepted = np.array([branch != "ambiguous" for branch in routed], bool)
    routed_digit = np.array([branch == "digit" for branch in routed], bool)
    branch_correct = routed_digit == truth
    available_label_correct = np.zeros(len(selected), bool)
    sample_audit: list[dict[str, object]] = []
    for index, (analysis, digit_probability, target_probability, decision) in enumerate(
        zip(
            selected,
            cross_validated_digit,
            cross_validated_target,
            decisions,
        )
    ):
        branch, state, digit_accepted, target_accepted = decision
        reference = labels[analysis.stem]
        is_available_label_correct = bool(
            branch != "ambiguous"
            and branch == reference["group"]
            and candidate_label(analysis, branch) == reference["label"]
        )
        available_label_correct[index] = is_available_label_correct
        sample_audit.append(
            {
                "id": analysis.id,
                "stem": analysis.stem,
                "truth_group": reference["group"],
                "truth_label": reference["label"],
                "digit_selector_probability": round(float(digit_probability), 8),
                "target_selector_probability": round(float(target_probability), 8),
                "digit_selector_accepted": digit_accepted,
                "target_selector_accepted": target_accepted,
                "selector_state": state,
                "branch": branch,
                "branch_correct": (
                    bool(branch_correct[index]) if branch != "ambiguous" else None
                ),
                "available_label_correct": (
                    is_available_label_correct if branch != "ambiguous" else None
                ),
            }
        )

    accepted_count = int(accepted.sum())
    digit_accepted = np.array([decision[2] for decision in decisions], bool)
    target_accepted = np.array([decision[3] for decision in decisions], bool)
    fold_metrics = []
    for held_out in unique_domains:
        test = domains == held_out
        fold_metrics.append(
            {
                "held_out": held_out,
                "samples": int(test.sum()),
                "accepted": int(accepted[test].sum()),
                "branch_correct": int(branch_correct[test & accepted].sum()),
            }
        )
    audit = {
        "protocol": "leave-one-capture-domain-out",
        "samples": len(selected),
        "domains": unique_domains,
        "folds": fold_metrics,
        "decision": "target veto, then digit, else ambiguous",
        "digit_selector": {
            "features": len(DIGIT_SELECTOR_FEATURE_NAMES),
            "C": DIGIT_SELECTOR_C,
            "threshold": DIGIT_SELECTOR_THRESHOLD,
            "true_digit_accepted": int(digit_accepted[truth == 1].sum()),
            "target_false_accepts": int(digit_accepted[truth == 0].sum()),
        },
        "target_selector": {
            "features": len(TARGET_SELECTOR_FEATURE_NAMES),
            "C": TARGET_SELECTOR_C,
            "threshold": TARGET_SELECTOR_THRESHOLD,
            "true_target_accepted": int(target_accepted[truth == 0].sum()),
            "digit_false_accepts": int(target_accepted[truth == 1].sum()),
        },
        "selector_conflicts": int((digit_accepted & target_accepted).sum()),
        "selector_neither": int((~digit_accepted & ~target_accepted).sum()),
        "accepted": accepted_count,
        "coverage": accepted_count / len(selected),
        "accepted_branch_correct": int(branch_correct[accepted].sum()),
        "accepted_branch_accuracy": float(branch_correct[accepted].mean()),
        "accepted_available_label_correct": int(
            available_label_correct[accepted].sum()
        ),
        "accepted_available_label_accuracy": float(
            available_label_correct[accepted].mean()
        ),
        "ambiguous": int((~accepted).sum()),
        "samples_detail": sample_audit,
        "caveat": (
            "The threshold and matcher parameters were selected on this small "
            "reference set; these are audit results, not independent test results."
        ),
    }

    digit_fitted = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=DIGIT_SELECTOR_C,
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
        ),
    )
    target_fitted = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=TARGET_SELECTOR_C,
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
        ),
    )
    digit_fitted.fit(digit_matrix, truth)
    target_fitted.fit(target_matrix, 1 - truth)
    digit_scaler = digit_fitted.named_steps["standardscaler"]
    digit_classifier = digit_fitted.named_steps["logisticregression"]
    target_scaler = target_fitted.named_steps["standardscaler"]
    target_classifier = target_fitted.named_steps["logisticregression"]
    labels_sha256 = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        feature_version=np.array(SELECTOR_FEATURE_VERSION),
        full_feature_names=np.asarray(SELECTOR_INPUT_FEATURE_NAMES),
        digit_feature_names=np.asarray(DIGIT_SELECTOR_FEATURE_NAMES),
        target_feature_names=np.asarray(TARGET_SELECTOR_FEATURE_NAMES),
        digit_mean=np.asarray(digit_scaler.mean_, np.float64),
        digit_scale=np.asarray(digit_scaler.scale_, np.float64),
        digit_coef=np.asarray(digit_classifier.coef_[0], np.float64),
        digit_intercept=np.array(float(digit_classifier.intercept_[0])),
        digit_threshold=np.array(DIGIT_SELECTOR_THRESHOLD),
        target_mean=np.asarray(target_scaler.mean_, np.float64),
        target_scale=np.asarray(target_scaler.scale_, np.float64),
        target_coef=np.asarray(target_classifier.coef_[0], np.float64),
        target_intercept=np.array(float(target_classifier.intercept_[0])),
        target_threshold=np.array(TARGET_SELECTOR_THRESHOLD),
        decision_policy=np.array("target_veto"),
        labels_sha256=np.array(labels_sha256),
        audit_json=np.array(json.dumps(audit, ensure_ascii=False)),
    )
    return audit


def selected_fields(
    analysis: EvidenceAnalysis, branch: str
) -> tuple[str | None, float | None, int | None, str | None]:
    if branch == "digit":
        return (
            str(analysis.digit["prediction"]),
            float(analysis.digit["probability"]),
            None,
            str(analysis.digit["prediction"]),
        )
    if branch == "target":
        return (
            str(analysis.target["prediction"]),
            float(analysis.target["probability"]),
            int(analysis.target["orientation_deg"]),
            str(analysis.target["class_prediction"]),
        )
    return None, None, None, None


def make_result(
    analysis: EvidenceAnalysis,
    selectors: HeadSelectors,
    branch_mode: str,
    labels: dict[str, dict[str, object]] | None,
) -> dict[str, object]:
    (
        automatic_branch,
        selector_state,
        digit_selector_probability,
        target_selector_probability,
        digit_selector_accepted,
        target_selector_accepted,
    ) = selectors.select(analysis.features)
    branch = automatic_branch if branch_mode == "auto" else branch_mode
    prediction, probability, orientation, class_prediction = selected_fields(
        analysis, branch
    )
    result: dict[str, object] = {
        "id": analysis.id,
        "stem": analysis.stem,
        "file": analysis.file,
        "route_mode": branch_mode,
        "branch": branch,
        "accepted": branch != "ambiguous",
        "selector": {
            "automatic_branch": automatic_branch,
            "state": selector_state,
            "digit_probability": digit_selector_probability,
            "target_probability": target_selector_probability,
            "digit_accepted": digit_selector_accepted,
            "target_accepted": target_selector_accepted,
        },
        "prediction": prediction,
        "probability": probability,
        "class_prediction": class_prediction,
        "orientation_deg": orientation,
        "candidates": {"digit": analysis.digit, "target": analysis.target},
        "selector_features": {
            name: float(value)
            for name, value in zip(SELECTOR_INPUT_FEATURE_NAMES, analysis.features)
        },
    }
    reference = labels.get(analysis.stem) if labels else None
    if reference is not None:
        branch_correct = branch == reference["group"] if branch != "ambiguous" else None
        available_label_prediction = (
            candidate_label(analysis, branch) if branch != "ambiguous" else None
        )
        available_label_correct = (
            bool(branch_correct and available_label_prediction == reference["label"])
            if branch != "ambiguous"
            else None
        )
        result["reference"] = {
            "group": reference["group"],
            "label": reference["label"],
            "confidence": reference["confidence"],
            "branch_correct": branch_correct,
            "available_label_prediction": available_label_prediction,
            "available_label_correct": available_label_correct,
        }
    return result


def method_metadata(selectors: HeadSelectors) -> dict[str, object]:
    """Serializable description of the frozen runtime method."""
    return {
        "name": "best-dual-head-spatial-matcher",
        "decision_uses_labels": False,
        "online_learning": False,
        "template_storage": {
            "format": TEMPLATE_EMBEDDING_VERSION,
            "runtime_requires_source_pngs": False,
        },
        "input_contract": {
            "full_mask_shape": list(FULL_MASK_SHAPE),
            "left_digit_mask_shape": list(DIGIT_MASK_SHAPE),
            "right_digit_mask_shape": list(DIGIT_MASK_SHAPE),
            "polarity": "white foreground ink (255), black background (0)",
            "raw_image_supported_by_matcher": False,
        },
        "head_selectors": {
            "feature_version": SELECTOR_FEATURE_VERSION,
            "digit_features": len(DIGIT_SELECTOR_FEATURE_NAMES),
            "target_features": len(TARGET_SELECTOR_FEATURE_NAMES),
            "digit_threshold": selectors.digit_threshold,
            "target_threshold": selectors.target_threshold,
            "decision": "target veto, then digit, else ambiguous",
            "probability_calibrated": False,
            "audit": selectors.audit,
        },
        "digit": {
            "description": "trained HOG plus template HOG plus horizontal ink projection",
            "template_angles_deg": list(DIGIT_ANGLES),
            "template_hog_temperature": DIGIT_TEMPLATE_TEMPERATURE,
            "classifier_weight_within_spatial_hog": DIGIT_CLASSIFIER_WEIGHT,
            "row_profile_temperature": DIGIT_ROW_TEMPERATURE,
            "row_profile_weight": DIGIT_ROW_WEIGHT,
            "cleanup_keep_ratio": DIGIT_KEEP_RATIO,
            "cleanup_rule": "single digit keeps only its largest component",
            "label_specific_rules": False,
        },
        "target": {
            "description": (
                "global argmax over 48 independent oriented codes using "
                "HOG spatial descriptor plus silhouette topology"
            ),
            "decision_space": "48 independent codes; no class-first decision",
            "tilts_deg": list(TARGET_TILTS),
            "temperature": TARGET_TEMPERATURE,
            "shape_weight": TARGET_SHAPE_WEIGHT,
            "cleanup_keep_ratio": TARGET_KEEP_RATIO,
            "edge_fragment_margin_ratio": TARGET_EDGE_MARGIN_RATIO,
            "correctness_scope": (
                "available reference labels validate only the class parsed "
                "from the winning code; orientation ground truth is unavailable"
            ),
        },
        "probability_note": (
            "Matcher softmax values and selector probabilities are ranking "
            "confidences, not empirical hit rates; calibrate on an independent set."
        ),
    }


class InferenceEngine:
    """Import-safe, reusable API for the frozen dual-head matcher."""

    def __init__(
        self,
        embedding_path: Path,
        classifier_path: Path,
        selector_path: Path,
    ) -> None:
        self.embedding_path = Path(embedding_path).expanduser().resolve()
        self.classifier_path = Path(classifier_path).expanduser().resolve()
        self.selector_path = Path(selector_path).expanduser().resolve()
        for name, path in (
            ("digit classifier", self.classifier_path),
            ("head selectors", self.selector_path),
        ):
            if not path.exists():
                raise RuntimeError(f"{name} not found: {path}")
        self.embeddings = TemplateEmbeddings(self.embedding_path)
        self.digit_classifier = DigitClassifier(self.classifier_path, self.embeddings)
        self.target_matcher = TargetMatcher(self.embeddings)
        self.selectors = HeadSelectors(self.selector_path)

    @classmethod
    def from_experiment(
        cls,
        experiment_root: Path = EXPERIMENT_ROOT,
        *,
        embedding_path: Path | None = None,
        classifier_path: Path | None = None,
        selector_path: Path | None = None,
    ) -> InferenceEngine:
        root = Path(experiment_root).expanduser().resolve()
        return cls(
            embedding_path or root / "template_embeddings.npz",
            classifier_path or root / "digit_classifier.npz",
            selector_path or root / "head_selectors.npz",
        )

    def infer(self, inputs: MaskInputs, branch: str = "auto") -> dict[str, object]:
        if branch not in {"auto", "digit", "target"}:
            raise ValueError("branch must be 'auto', 'digit' or 'target'")
        analysis = analyse_inputs(inputs, self.digit_classifier, self.target_matcher)
        return make_result(analysis, self.selectors, branch, labels=None)

    def infer_masks(
        self,
        full_mask: np.ndarray,
        left_digit_mask: np.ndarray,
        right_digit_mask: np.ndarray,
        *,
        branch: str = "auto",
        sample_id: str = "input",
        stem: str = "input",
        source: str = "memory",
    ) -> dict[str, object]:
        inputs = MaskInputs(
            full_mask=full_mask,
            left_digit_mask=left_digit_mask,
            right_digit_mask=right_digit_mask,
            sample_id=sample_id,
            stem=stem,
            source=source,
        )
        return self.infer(inputs, branch)

    def infer_files(
        self,
        full_mask: Path,
        left_digit_mask: Path,
        right_digit_mask: Path,
        *,
        branch: str = "auto",
        sample_id: str = "input",
        stem: str | None = None,
    ) -> dict[str, object]:
        inputs = MaskInputs.from_paths(
            full_mask,
            left_digit_mask,
            right_digit_mask,
            sample_id=sample_id,
            stem=stem,
        )
        return self.infer(inputs, branch)

    def infer_directory(
        self,
        directory: Path,
        *,
        branch: str = "auto",
        sample_id: str | None = None,
        stem: str | None = None,
    ) -> dict[str, object]:
        inputs = MaskInputs.from_directory(directory, sample_id=sample_id, stem=stem)
        return self.infer(inputs, branch)

    def model_info(self) -> dict[str, object]:
        """Compact runtime/model inventory without the large audit detail."""
        return {
            "method": "best-dual-head-spatial-matcher",
            "online_learning": False,
            "paths": {
                "template_embeddings": str(self.embedding_path),
                "digit_classifier": str(self.classifier_path),
                "head_selectors": str(self.selector_path),
            },
            "input": {
                "full_mask_shape": list(FULL_MASK_SHAPE),
                "digit_mask_shape": list(DIGIT_MASK_SHAPE),
                "polarity": "white foreground ink, black background",
            },
            "embedding": {
                "canonical_shape": [spatial_features.SIZE, spatial_features.SIZE],
                "hog_dimensions": int(
                    self.digit_classifier.template_features.shape[-1]
                ),
                "digit_template_tensor": list(
                    self.digit_classifier.template_features.shape
                ),
                "target_template_tensor": list(self.target_matcher.matrix.shape),
                "target_shape_tensor": list(self.target_matcher.shape_matrix.shape),
                "source_template_count": int(
                    self.embeddings.source_manifest["source_template_count"]
                ),
                "bank_format": TEMPLATE_EMBEDDING_VERSION,
            },
            "selectors": {
                "digit_feature_count": len(DIGIT_SELECTOR_FEATURE_NAMES),
                "target_feature_count": len(TARGET_SELECTOR_FEATURE_NAMES),
                "digit_threshold": self.selectors.digit_threshold,
                "target_threshold": self.selectors.target_threshold,
                "policy": "target veto, then digit, else ambiguous",
            },
        }


def bool_cell(value: object) -> str:
    return "" if value is None else str(bool(value)).lower()


def csv_row(result: dict[str, object]) -> dict[str, object]:
    digit = result["candidates"]["digit"]
    target = result["candidates"]["target"]
    reference = result.get("reference", {})
    return {
        "id": result["id"],
        "file": result["file"],
        "route_mode": result["route_mode"],
        "branch": result["branch"],
        "accepted": bool_cell(result["accepted"]),
        "selector_state": result["selector"]["state"],
        "selector_automatic_branch": result["selector"]["automatic_branch"],
        "digit_selector_probability": (
            f"{float(result['selector']['digit_probability']):.8f}"
        ),
        "target_selector_probability": (
            f"{float(result['selector']['target_probability']):.8f}"
        ),
        "digit_selector_accepted": bool_cell(result["selector"]["digit_accepted"]),
        "target_selector_accepted": bool_cell(result["selector"]["target_accepted"]),
        "prediction": result["prediction"] or "",
        "probability": (
            ""
            if result["probability"] is None
            else f"{float(result['probability']):.8f}"
        ),
        "class_prediction": result["class_prediction"] or "",
        "orientation_deg": (
            "" if result["orientation_deg"] is None else result["orientation_deg"]
        ),
        "digit_prediction": digit["prediction"],
        "digit_probability": f"{float(digit['probability']):.8f}",
        "left_prediction": digit["left"]["prediction"],
        "left_probability": f"{float(digit['left']['probability']):.8f}",
        "right_prediction": digit["right"]["prediction"],
        "right_probability": f"{float(digit['right']['probability']):.8f}",
        "target_code_prediction": target["prediction"],
        "target_code_probability": f"{float(target['probability']):.8f}",
        "target_class_from_code": target["class_prediction"],
        "reference_group": reference.get("group", ""),
        "reference_label": reference.get("label", ""),
        "branch_correct": bool_cell(reference.get("branch_correct")),
        "available_label_correct": bool_cell(reference.get("available_label_correct")),
    }


def safe_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def result_summary(results: list[dict[str, object]]) -> dict[str, object]:
    counts = {
        branch: sum(result["branch"] == branch for result in results)
        for branch in ("digit", "target", "ambiguous")
    }
    referenced = [result for result in results if "reference" in result]
    summary: dict[str, object] = {
        "samples": len(results),
        "branch_counts": counts,
        "accepted": len(results) - counts["ambiguous"],
    }
    if not referenced:
        return summary

    accepted_reference = [result for result in referenced if bool(result["accepted"])]
    branch_correct = sum(
        bool(result["reference"]["branch_correct"]) for result in accepted_reference
    )
    available_label_correct = sum(
        bool(result["reference"]["available_label_correct"])
        for result in accepted_reference
    )
    summary.update(
        {
            "reference_samples": len(referenced),
            "reference_accepted": len(accepted_reference),
            "reference_branch_accuracy": safe_ratio(
                branch_correct, len(accepted_reference)
            ),
            "reference_available_label_accuracy": safe_ratio(
                available_label_correct, len(accepted_reference)
            ),
            "reference_note": (
                "Reference metrics from fully fitted selectors are descriptive only; "
                "use method.head_selectors.audit for cross-domain validation."
            ),
        }
    )
    return summary


def main() -> None:
    args = parse_args()
    root = args.experiment_root.resolve()
    embedding_path = (args.embedding_bank or root / "template_embeddings.npz").resolve()
    classifier_path = (args.classifier or root / "digit_classifier.npz").resolve()
    selector_path = (args.selector_model or root / "head_selectors.npz").resolve()

    single_sample = args.input_dir is not None or args.full_mask is not None
    if single_sample:
        engine = InferenceEngine(embedding_path, classifier_path, selector_path)
        if args.input_dir is not None:
            result = engine.infer_directory(
                args.input_dir,
                branch=args.branch,
                sample_id=args.sample_id,
                stem=args.sample_stem,
            )
        else:
            assert args.full_mask is not None
            assert args.left_mask is not None
            assert args.right_mask is not None
            result = engine.infer_files(
                args.full_mask,
                args.left_mask,
                args.right_mask,
                branch=args.branch,
                sample_id=args.sample_id or "input",
                stem=args.sample_stem,
            )
        payload = {"model": engine.model_info(), "sample": result}
        rendered = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.output_json is not None:
            output_path = args.output_json.expanduser().resolve()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return

    embeddings = TemplateEmbeddings(embedding_path)
    digit_classifier = DigitClassifier(classifier_path, embeddings)
    target_matcher = TargetMatcher(embeddings)
    analyses = [
        analyse_directory(directory, digit_classifier, target_matcher)
        for directory in evidence_directories(root)
    ]

    labels = (
        load_trusted_labels(args.trusted_labels.resolve())
        if args.trusted_labels
        else None
    )
    if args.rebuild_selectors:
        if labels is None or args.trusted_labels is None:
            raise RuntimeError("--rebuild-selectors requires --trusted-labels")
        audit = fit_selectors(
            selector_path, analyses, labels, args.trusted_labels.resolve()
        )
        print("head selector audit:")
        print(
            json.dumps(
                {key: value for key, value in audit.items() if key != "samples_detail"},
                ensure_ascii=False,
                indent=2,
            )
        )

    if not selector_path.is_file():
        raise RuntimeError(
            f"selector model not found: {selector_path}; rebuild it with "
            "--rebuild-selectors --trusted-labels <labels.json>"
        )
    selectors = HeadSelectors(selector_path)
    results = [
        make_result(analysis, selectors, args.branch, labels) for analysis in analyses
    ]
    summary = result_summary(results)
    payload = {
        "method": method_metadata(selectors),
        "summary": summary,
        "samples": results,
    }

    json_path = root / f"{args.output_stem}.json"
    csv_path = root / f"{args.output_stem}.csv"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fieldnames = list(csv_row(results[0]))
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_row(result) for result in results)

    print("result summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
