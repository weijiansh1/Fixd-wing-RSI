"""Stable raw-image API for the reconstructed main-vision pipeline.

The upstream stages reproduce the 2026-08-03 canonical preprocessing chain.
The downstream matcher is the frozen best dual-head spatial matcher and is not
modified by this adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    from .canonical_preprocess import (
        CLEANUP_EDGE_MARGIN_RATIO,
        CLEANUP_ELONGATION_RATIO,
        CONTEXT_SCALE,
        preprocess,
    )
except ImportError:  # Direct execution from this directory.
    from canonical_preprocess import (
        CLEANUP_EDGE_MARGIN_RATIO,
        CLEANUP_ELONGATION_RATIO,
        CONTEXT_SCALE,
        preprocess,
    )


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_DETECTOR_WEIGHTS = PACKAGE_ROOT / "models" / "yolo_well_best.pt"
DEFAULT_KEYPOINT_WEIGHTS = PACKAGE_ROOT / "models" / "roi_keypoint_best.pt"
DEFAULT_KEYPOINT_MODEL_SOURCE = PACKAGE_ROOT / "models" / "roi_keypoint_model.py"
DEFAULT_MATCHER_ROOT = PACKAGE_ROOT / "best_dual_head_matcher"
SCHEMA_VERSION = "2026.08.03-full-dual-head.2"


class PipelineError(RuntimeError):
    """Base class for expected pipeline failures."""


class NoDetectionError(PipelineError):
    """Raised when YOLO does not return a marker detection."""


@dataclass(frozen=True)
class PipelineConfig:
    """Frozen parameters used by the verified preprocessing path."""

    detector_confidence: float = 0.15
    detector_imgsz: int = 416
    roi_scale: float = 1.6
    device: str = "cpu"


@dataclass
class PreprocessOutput:
    """In-memory result at the matcher handoff boundary."""

    source: str
    input_image: np.ndarray
    detection: dict[str, object]
    geometry: dict[str, object]
    stages: dict[str, object]
    diagnostics: dict[str, np.ndarray]

    @property
    def full_mask(self) -> np.ndarray:
        return np.asarray(self.stages["target"])

    @property
    def left_digit_mask(self) -> np.ndarray:
        return np.asarray(self.stages["left_digit"])

    @property
    def right_digit_mask(self) -> np.ndarray:
        return np.asarray(self.stages["right_digit"])

    def matcher_inputs(self) -> dict[str, np.ndarray]:
        return {
            "full_mask": self.full_mask,
            "left_digit_mask": self.left_digit_mask,
            "right_digit_mask": self.right_digit_mask,
        }

    def metadata(self) -> dict[str, object]:
        excluded = {
            "inner_256",
            "expanded_1p16_256",
            "white_region",
            "safe_region",
            "inner_region",
            "otsu_ink",
            "clean_ink",
            "left_digit",
            "right_digit",
            "target",
            "split_overlay",
        }
        stage_metadata = {
            key: value for key, value in self.stages.items() if key not in excluded
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "source": self.source,
            "detection": self.detection,
            "geometry": self.geometry,
            "preprocess": stage_metadata,
        }


@dataclass
class FullInferenceOutput:
    """Complete front-end evidence plus the unchanged matcher result."""

    preprocessed: PreprocessOutput
    match: dict[str, object]

    def summary(self) -> dict[str, object]:
        return {**self.preprocessed.metadata(), "match": self.match}

    def save(self, output_dir: str | Path) -> Path:
        """Write a numbered evidence chain, matcher masks and result JSON."""
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        p = self.preprocessed
        s = p.stages
        images = {
            "00_input.jpg": p.input_image,
            "01_yolo.jpg": p.diagnostics["yolo_overlay"],
            "02_roi_keypoints.jpg": p.diagnostics["roi_overlay"],
            "03_inner_homography_256.jpg": s["inner_256"],
            "04_expanded_1p25_256.jpg": s["expanded_1p16_256"],
            "05_white_region.png": s["white_region"],
            "06_safe_region.png": s["safe_region"],
            "07_otsu_ink_raw.png": s["otsu_ink"],
            "08_opened_strip_clean.png": s["clean_ink"],
            "09_digit_middle_split.png": s["split_overlay"],
            "10_left_digit_128x256.png": s["left_digit"],
            "11_right_digit_128x256.png": s["right_digit"],
            "12_target_256x256.png": s["target"],
            "full_mask.png": s["target"],
            "left_digit_mask.png": s["left_digit"],
            "right_digit_mask.png": s["right_digit"],
        }
        for name, image in images.items():
            _write_image(output / name, np.asarray(image))
        (output / "metadata.json").write_text(
            json.dumps(p.metadata(), ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        (output / "result.json").write_text(
            json.dumps(self.summary(), ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        return output


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode image: {path}")
    return image


def _write_image(path: Path, image: np.ndarray) -> None:
    params = (
        [cv2.IMWRITE_JPEG_QUALITY, 95]
        if path.suffix.lower() in {".jpg", ".jpeg"}
        else []
    )
    ok, data = cv2.imencode(path.suffix, image, params)
    if not ok:
        raise ValueError(f"could not encode image: {path}")
    data.tofile(str(path))


def _load_keypoint_symbols(source: Path) -> tuple[type, Any]:
    spec = importlib.util.spec_from_file_location("_main_vision_roi_model", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load keypoint model source: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.ROIKeypointNet, module.decode_heatmaps


def _load_matcher_class(matcher_root: Path) -> type:
    root_text = str(matcher_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    from matcher_api import InferenceEngine

    return InferenceEngine


class FullVisionPipeline:
    """Load once, then reuse for raw BGR frames or image files."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        detector_weights: str | Path = DEFAULT_DETECTOR_WEIGHTS,
        keypoint_weights: str | Path = DEFAULT_KEYPOINT_WEIGHTS,
        keypoint_model_source: str | Path = DEFAULT_KEYPOINT_MODEL_SOURCE,
        matcher_root: str | Path = DEFAULT_MATCHER_ROOT,
    ) -> None:
        self.config = config or PipelineConfig()
        self.detector_weights = Path(detector_weights).expanduser().resolve()
        self.keypoint_weights = Path(keypoint_weights).expanduser().resolve()
        self.keypoint_model_source = Path(keypoint_model_source).expanduser().resolve()
        self.matcher_root = Path(matcher_root).expanduser().resolve()
        for label, path in (
            ("detector weights", self.detector_weights),
            ("keypoint weights", self.keypoint_weights),
            ("keypoint model source", self.keypoint_model_source),
            ("matcher root", self.matcher_root),
        ):
            if not path.exists():
                raise FileNotFoundError(f"{label} not found: {path}")

        self.device = torch.device(self.config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but unavailable: {self.device}")

        network_type, self.decode_heatmaps = _load_keypoint_symbols(
            self.keypoint_model_source
        )
        checkpoint = torch.load(
            self.keypoint_weights, map_location="cpu", weights_only=False
        )
        self.roi_size = int(checkpoint["image_size"])
        self.keypoint_model = network_type()
        self.keypoint_model.load_state_dict(checkpoint["model"])
        self.keypoint_model.to(self.device).eval()
        self.detector = YOLO(str(self.detector_weights))
        matcher_type = _load_matcher_class(self.matcher_root)
        self.matcher = matcher_type.from_experiment(self.matcher_root)

    def model_info(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "online_learning": False,
            "device": str(self.device),
            "detector": {
                "weights": str(self.detector_weights),
                "confidence": self.config.detector_confidence,
                "imgsz": self.config.detector_imgsz,
            },
            "geometry": {
                "weights": str(self.keypoint_weights),
                "roi_scale": self.config.roi_scale,
                "roi_size": self.roi_size,
                "point_order": ["apex", "panel_tr", "panel_br", "panel_bl", "panel_tl"],
            },
            "preprocess": {
                "canonical_size": 256,
                "context_scale": CONTEXT_SCALE,
                "cleanup_method": "opened_safe_edge_elongated_v1",
                "cleanup_edge_margin_ratio": CLEANUP_EDGE_MARGIN_RATIO,
                "cleanup_elongation_ratio": CLEANUP_ELONGATION_RATIO,
            },
            "matcher": self.matcher.model_info(),
        }

    def preprocess_file(self, image_path: str | Path) -> PreprocessOutput:
        path = Path(image_path).expanduser().resolve()
        return self.preprocess_bgr(_read_image(path), source=str(path))

    def preprocess_bgr(
        self, image: np.ndarray, *, source: str = "memory"
    ) -> PreprocessOutput:
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("image must be uint8 BGR with shape (H, W, 3)")

        prediction = self.detector.predict(
            image,
            conf=self.config.detector_confidence,
            imgsz=self.config.detector_imgsz,
            device=str(self.device),
            verbose=False,
        )[0]
        if prediction.boxes is None or not len(prediction.boxes):
            raise NoDetectionError(
                f"no marker detected at confidence >= {self.config.detector_confidence}"
            )
        pick = int(np.argmax(prediction.boxes.conf.cpu().numpy()))
        picked = prediction.boxes[pick]
        box = picked.xyxy[0].detach().cpu().numpy().astype(np.float32)
        class_id = int(picked.cls[0])
        class_name = str(prediction.names[class_id])
        detector_confidence = float(picked.conf[0])

        affine, centre_side = self._roi_transform(box, image.shape[:2])
        roi = cv2.warpAffine(
            image,
            affine,
            (self.roi_size, self.roi_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )
        tensor = (
            torch.from_numpy(roi[..., ::-1].copy())
            .permute(2, 0, 1)
            .float()[None]
            .div_(255)
            .to(self.device)
        )
        with torch.inference_mode():
            logits = self.keypoint_model(tensor)
            points_roi = self.decode_heatmaps(logits)[0].detach().cpu().numpy() * 4
            confidences = (
                torch.sigmoid(logits)
                .amax(dim=(-1, -2))[0]
                .detach()
                .cpu()
                .numpy()
            )
        cx, cy, side = centre_side
        points_original = (
            (points_roi - self.roi_size / 2) * (side / self.roi_size)
            + np.asarray((cx, cy), np.float32)
        )
        self._validate_geometry(points_original[1:])
        try:
            stages = preprocess(image, points_original[1:])
        except Exception as error:
            raise PipelineError(f"canonical preprocessing failed: {error}") from error

        detection = {
            "box_xyxy": [float(value) for value in box],
            "confidence": detector_confidence,
            "class_id": class_id,
            "class_name": class_name,
            "selected_index": pick,
            "candidate_count": int(len(prediction.boxes)),
        }
        geometry = {
            "points_xy": points_original.astype(float).tolist(),
            "point_order": ["apex", "panel_tr", "panel_br", "panel_bl", "panel_tl"],
            "confidence": float(np.mean(confidences)),
            "point_confidences": confidences.astype(float).tolist(),
            "inner_confidences": confidences[1:].astype(float).tolist(),
            "roi_scale": self.config.roi_scale,
            "roi_size": self.roi_size,
            "geometry_ok": True,
        }
        return PreprocessOutput(
            source=source,
            input_image=image.copy(),
            detection=detection,
            geometry=geometry,
            stages=stages,
            diagnostics={
                "yolo_overlay": prediction.plot(),
                "roi": roi,
                "roi_overlay": self._draw_roi_overlay(
                    roi, points_roi, confidences
                ),
            },
        )

    def infer_file(
        self,
        image_path: str | Path,
        *,
        branch: str = "auto",
        sample_id: str | None = None,
    ) -> FullInferenceOutput:
        path = Path(image_path).expanduser().resolve()
        return self.infer_bgr(
            _read_image(path),
            branch=branch,
            sample_id=sample_id or path.stem,
            source=str(path),
        )

    def infer_bgr(
        self,
        image: np.ndarray,
        *,
        branch: str = "auto",
        sample_id: str = "input",
        source: str = "memory",
    ) -> FullInferenceOutput:
        preprocessed = self.preprocess_bgr(image, source=source)
        match = self.matcher.infer_masks(
            preprocessed.full_mask,
            preprocessed.left_digit_mask,
            preprocessed.right_digit_mask,
            branch=branch,
            sample_id=sample_id,
            stem=sample_id,
            source=source,
        )
        return FullInferenceOutput(preprocessed=preprocessed, match=match)

    def _roi_transform(
        self, box: np.ndarray, shape: tuple[int, int]
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        del shape  # Kept in the signature to make the mapping contract explicit.
        x1, y1, x2, y2 = map(float, box)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1) * self.config.roi_scale
        factor = self.roi_size / side
        affine = np.asarray(
            (
                (factor, 0, self.roi_size / 2 - cx * factor),
                (0, factor, self.roi_size / 2 - cy * factor),
            ),
            np.float32,
        )
        return affine, (cx, cy, side)

    @staticmethod
    def _validate_geometry(inner_points: np.ndarray) -> None:
        if inner_points.shape != (4, 2) or not np.isfinite(inner_points).all():
            raise PipelineError("keypoint model returned invalid inner points")
        area = abs(float(cv2.contourArea(inner_points.astype(np.float32))))
        if area < 25.0:
            raise PipelineError(f"predicted inner quadrilateral is degenerate: area={area:.3f}")

    @staticmethod
    def _draw_roi_overlay(
        roi: np.ndarray, points: np.ndarray, confidences: np.ndarray
    ) -> np.ndarray:
        view = roi.copy()
        inner = np.rint(points[1:]).astype(np.int32)
        cv2.polylines(view, [inner], True, (255, 0, 255), 2, cv2.LINE_AA)
        for point in inner:
            cv2.circle(view, tuple(point), 4, (255, 0, 255), -1, cv2.LINE_AA)
        apex = tuple(np.rint(points[0]).astype(int))
        cv2.circle(view, apex, 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            view,
            f"geometry={float(np.mean(confidences)):.2f}",
            (6, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return view


__all__ = [
    "FullInferenceOutput",
    "FullVisionPipeline",
    "NoDetectionError",
    "PipelineConfig",
    "PipelineError",
    "PreprocessOutput",
    "SCHEMA_VERSION",
]
