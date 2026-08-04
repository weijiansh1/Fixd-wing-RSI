"""Encapsulated flight-image storage, selection and batch inference API."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import io
import json
from pathlib import Path
from typing import Sequence
from uuid import uuid4

import cv2
import numpy as np

try:
    from .pipeline_api import FullVisionPipeline, PipelineConfig, SCHEMA_VERSION
except ImportError:  # Direct execution from this directory.
    from pipeline_api import FullVisionPipeline, PipelineConfig, SCHEMA_VERSION


PACKAGE_ROOT = Path(__file__).resolve().parent
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}
BATCH_SCHEMA_VERSION = f"{SCHEMA_VERSION}-image-directory.1"


class ImageDirectoryError(RuntimeError):
    """Raised when the Image directory or its selection is invalid."""


@dataclass(frozen=True)
class BatchRunResult:
    """Locations and compact counts returned by one completed batch."""

    run_id: str
    output_dir: Path
    results_json: Path
    results_csv: Path
    selected_count: int
    succeeded_count: int
    failed_count: int

    @property
    def ok(self) -> bool:
        return self.failed_count == 0

    def as_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "output_dir": str(self.output_dir),
            "results_json": str(self.results_json),
            "results_csv": str(self.results_csv),
            "selected_count": self.selected_count,
            "succeeded_count": self.succeeded_count,
            "failed_count": self.failed_count,
            "ok": self.ok,
        }


def _image_id(capture_second: int | str) -> str:
    text = str(capture_second).strip()
    if not text.isdigit():
        raise ValueError("capture_second must be a non-negative integer")
    value = int(text)
    return f"{value:02d}"


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.part")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


class FlightImagePipeline:
    """One public boundary for flight captures and the frozen vision pipeline.

    Models are loaded lazily on the first call to :meth:`run`, so storing camera
    frames does not allocate inference resources. One instance reuses one model
    set for every selected image in a batch.
    """

    def __init__(
        self,
        *,
        package_root: str | Path = PACKAGE_ROOT,
        image_dir: str | Path | None = None,
        output_root: str | Path | None = None,
        device: str = "cpu",
        engine: FullVisionPipeline | None = None,
    ) -> None:
        self.package_root = Path(package_root).expanduser().resolve()
        self.image_dir = Path(image_dir or self.package_root / "Image").expanduser().resolve()
        self.output_root = Path(output_root or self.package_root / "Output").expanduser().resolve()
        self.selection_file = self.package_root / "selected_images.txt"
        self.device = device
        self._engine = engine
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)

    @property
    def engine(self) -> FullVisionPipeline:
        if self._engine is None:
            self._engine = FullVisionPipeline(PipelineConfig(device=self.device))
        return self._engine

    def store_frame(
        self,
        frame: np.ndarray,
        capture_second: int | str,
        *,
        suffix: str = ".jpg",
        overwrite: bool = False,
    ) -> Path:
        """Store one OpenCV BGR frame using its flight-second image ID."""
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be uint8 BGR with shape (H, W, 3)")
        suffix = suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"unsupported image suffix: {suffix}")
        destination = self.image_dir / f"{_image_id(capture_second)}{suffix}"
        if destination.exists() and not overwrite:
            raise FileExistsError(f"capture already exists: {destination}")
        parameters = [cv2.IMWRITE_JPEG_QUALITY, 95] if suffix in {".jpg", ".jpeg"} else []
        encoded, data = cv2.imencode(suffix, frame, parameters)
        if not encoded:
            raise ValueError(f"could not encode frame as {suffix}")
        _atomic_write(destination, data.tobytes())
        return destination

    def import_image(
        self,
        source: str | Path,
        capture_second: int | str,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Decode an existing image and register it under the same frame contract."""
        source_path = Path(source).expanduser().resolve()
        data = np.fromfile(str(source_path), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"could not decode image: {source_path}")
        suffix = source_path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            suffix = ".jpg"
        return self.store_frame(
            frame, capture_second, suffix=suffix, overwrite=overwrite
        )

    def list_images(self) -> list[dict[str, object]]:
        """Return numeric image IDs in capture-second order without loading models."""
        images = self._discover_images()
        return [
            {
                "image_id": path.stem,
                "capture_second": int(path.stem),
                "file": path.name,
                "bytes": path.stat().st_size,
            }
            for path in images
        ]

    def run(
        self,
        selected: Sequence[int | str] | None = None,
        *,
        selection_file: str | Path | None = None,
        output_dir: str | Path | None = None,
        fail_fast: bool = False,
    ) -> BatchRunResult:
        """Run the frozen automatic dual-head chain on the selected Image files."""
        images, selection_source = self._resolve_selection(selected, selection_file)
        run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
        destination = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else self.output_root / run_id
        )
        try:
            destination.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise ImageDirectoryError(f"output directory already exists: {destination}") from error

        records: list[dict[str, object]] = []
        for sequence, image_path in enumerate(images, start=1):
            image_id = image_path.stem
            evidence_dir = destination / "samples" / image_id
            try:
                inference = self.engine.infer_file(image_path, sample_id=image_id)
                inference.save(evidence_dir)
                match = inference.match
                selector = match["selector"]
                record = {
                    "sequence": sequence,
                    "image_id": image_id,
                    "capture_second": int(image_id),
                    "file": image_path.name,
                    "status": "ok",
                    "branch": match["branch"],
                    "accepted": bool(match["accepted"]),
                    "prediction": match["prediction"],
                    "class_prediction": match["class_prediction"],
                    "orientation_deg": match["orientation_deg"],
                    "digit_selector_probability": selector["digit_probability"],
                    "target_selector_probability": selector["target_probability"],
                    "digit_candidate": match["candidates"]["digit"]["prediction"],
                    "target_candidate": match["candidates"]["target"]["prediction"],
                    "evidence_dir": str(Path("samples") / image_id),
                    "error_type": None,
                    "error": None,
                }
            except Exception as error:  # Preserve other frames and report the exact failure.
                record = {
                    "sequence": sequence,
                    "image_id": image_id,
                    "capture_second": int(image_id),
                    "file": image_path.name,
                    "status": "error",
                    "branch": None,
                    "accepted": False,
                    "prediction": None,
                    "class_prediction": None,
                    "orientation_deg": None,
                    "digit_selector_probability": None,
                    "target_selector_probability": None,
                    "digit_candidate": None,
                    "target_candidate": None,
                    "evidence_dir": None,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                records.append(record)
                if fail_fast:
                    break
                continue
            records.append(record)

        succeeded = sum(record["status"] == "ok" for record in records)
        failed = sum(record["status"] == "error" for record in records)
        report = {
            "schema_version": BATCH_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "image_directory": str(self.image_dir),
            "output_directory": str(destination),
            "selection_source": selection_source,
            "selected_files": [path.name for path in images],
            "counts": {
                "selected": len(images),
                "processed": len(records),
                "succeeded": succeeded,
                "failed": failed,
            },
            "fixed_runtime": self.engine.model_info() if self._engine is not None else None,
            "results": records,
        }
        results_json = destination / "results.json"
        results_csv = destination / "results.csv"
        _atomic_write(
            results_json,
            json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        _atomic_write(results_csv, self._csv_bytes(records))
        return BatchRunResult(
            run_id=run_id,
            output_dir=destination,
            results_json=results_json,
            results_csv=results_csv,
            selected_count=len(images),
            succeeded_count=succeeded,
            failed_count=failed,
        )

    def _discover_images(self) -> list[Path]:
        candidates = sorted(
            (
                path
                for path in self.image_dir.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
            ),
            key=lambda path: (int(path.stem) if path.stem.isdigit() else 10**18, path.name),
        )
        invalid = [
            path.name
            for path in candidates
            if not path.stem.isdigit() or path.stem != _image_id(path.stem)
        ]
        if invalid:
            raise ImageDirectoryError(
                "captured image names must be canonical numeric seconds "
                "(01.jpg, 02.jpg, ..., 100.jpg): " + ", ".join(invalid)
            )
        by_id: dict[str, Path] = {}
        duplicates: list[str] = []
        for path in candidates:
            canonical = _image_id(path.stem)
            if canonical in by_id:
                duplicates.append(canonical)
            by_id[canonical] = path
        if duplicates:
            raise ImageDirectoryError(
                "multiple files use the same capture second: " + ", ".join(duplicates)
            )
        return sorted(by_id.values(), key=lambda path: int(path.stem))

    def _resolve_selection(
        self,
        selected: Sequence[int | str] | None,
        selection_file: str | Path | None,
    ) -> tuple[list[Path], str]:
        if selected is not None and selection_file is not None:
            raise ImageDirectoryError("use selected or selection_file, not both")
        available = self._discover_images()
        if not available:
            raise ImageDirectoryError(f"no JPG/PNG images found in {self.image_dir}")
        by_id = {_image_id(path.stem): path for path in available}

        source: str
        requested: list[str]
        if selected is not None:
            requested = [_image_id(value) for value in selected]
            source = "api:selected"
        else:
            manifest = (
                Path(selection_file).expanduser().resolve()
                if selection_file is not None
                else self.selection_file
            )
            if manifest.is_file():
                lines = manifest.read_text(encoding="utf-8").splitlines()
                requested = [
                    _image_id(Path(line.strip()).stem)
                    for line in lines
                    if line.strip() and not line.lstrip().startswith("#")
                ]
                source = str(manifest)
            else:
                requested = list(by_id)
                source = "all-images"
        if not requested:
            raise ImageDirectoryError("the image selection is empty")
        if len(set(requested)) != len(requested):
            raise ImageDirectoryError("the image selection contains duplicate IDs")
        missing = [image_id for image_id in requested if image_id not in by_id]
        if missing:
            raise ImageDirectoryError(
                "selected image IDs are missing from Image/: " + ", ".join(missing)
            )
        return [by_id[image_id] for image_id in requested], source

    @staticmethod
    def _csv_bytes(records: list[dict[str, object]]) -> bytes:
        stream = io.StringIO(newline="")
        fieldnames = list(records[0]) if records else []
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
        return stream.getvalue().encode("utf-8-sig")


__all__ = [
    "BATCH_SCHEMA_VERSION",
    "BatchRunResult",
    "FlightImagePipeline",
    "ImageDirectoryError",
]
