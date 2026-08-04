#!/usr/bin/env python3
"""End-to-end regression checks for the raw-image dual-head pipeline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline_api import FullVisionPipeline


HERE = Path(__file__).resolve().parent
MAIN_ROOT = HERE.parent
EXPERIMENT_ROOT = HERE.parents[1]


def read_mask(path: Path) -> np.ndarray:
    value = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if value is None:
        raise RuntimeError(f"could not read reference mask: {path}")
    return value


def mask_iou(actual: np.ndarray, expected: np.ndarray) -> float:
    a, b = actual > 0, expected > 0
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b) / union) if union else 1.0


def matcher_fields(match: dict[str, Any]) -> dict[str, object]:
    return {
        "branch": match["branch"],
        "accepted": bool(match["accepted"]),
        "prediction": str(match["prediction"] or ""),
        "digit_candidate": str(match["candidates"]["digit"]["prediction"] or ""),
        "target_candidate": str(match["candidates"]["target"]["prediction"] or ""),
    }


def verify_smoke(pipeline: FullVisionPipeline) -> list[dict[str, object]]:
    cases = {
        "039": {
            "file": HERE / "Image" / "01.jpg",
            "geometry_confidence": 0.89684,
            "otsu_threshold": 141,
            "split": 149,
            "match": {
                "branch": "digit",
                "accepted": True,
                "prediction": "49",
                "digit_candidate": "49",
                "target_candidate": "03-多旋翼_rot090",
            },
        },
        "113": {
            "file": HERE / "Image" / "02.jpg",
            "geometry_confidence": 0.90732,
            "otsu_threshold": 136,
            "split": 124,
            "match": {
                "branch": "target",
                "accepted": True,
                "prediction": "01-机枪兵_rot000",
                "digit_candidate": "44",
                "target_candidate": "01-机枪兵_rot000",
            },
        },
    }
    records: list[dict[str, object]] = []
    for sample_id, case in cases.items():
        output = pipeline.infer_file(Path(case["file"]), sample_id=sample_id)
        reference = HERE / "tests" / "reference" / sample_id
        ious = {
            "full_mask": mask_iou(
                output.preprocessed.full_mask, read_mask(reference / "full_mask.png")
            ),
            "left_digit_mask": mask_iou(
                output.preprocessed.left_digit_mask,
                read_mask(reference / "left_digit_mask.png"),
            ),
            "right_digit_mask": mask_iou(
                output.preprocessed.right_digit_mask,
                read_mask(reference / "right_digit_mask.png"),
            ),
        }
        minimums = {"full_mask": 0.998, "left_digit_mask": 0.999, "right_digit_mask": 0.90}
        failed = {key: value for key, value in ious.items() if value < minimums[key]}
        if failed:
            raise RuntimeError(f"{sample_id}: mask regression failed: {failed}")
        geometry = float(output.preprocessed.geometry["confidence"])
        if abs(geometry - float(case["geometry_confidence"])) > 0.00002:
            raise RuntimeError(f"{sample_id}: geometry confidence drifted: {geometry:.6f}")
        stages = output.preprocessed.stages
        if int(stages["otsu_threshold"]) != int(case["otsu_threshold"]):
            raise RuntimeError(f"{sample_id}: Otsu threshold drifted")
        if int(stages["split"]) != int(case["split"]):
            raise RuntimeError(f"{sample_id}: digit split drifted")
        actual_match = matcher_fields(output.match)
        if actual_match != case["match"]:
            raise RuntimeError(
                f"{sample_id}: matcher regression failed: "
                f"expected={case['match']}, actual={actual_match}"
            )
        records.append(
            {
                "id": sample_id,
                "mask_iou": ious,
                "geometry_confidence": geometry,
                "match": actual_match,
            }
        )
    return records


def verify_full(pipeline: FullVisionPipeline) -> dict[str, object]:
    results_path = EXPERIMENT_ROOT / "best_match_results.csv"
    evidence_root = EXPERIMENT_ROOT / "evidence"
    if not results_path.is_file() or not evidence_root.is_dir():
        raise RuntimeError(
            "full regression requires sibling best_match_results.csv and evidence/"
        )
    with results_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    evidence = {
        path.name[:3]: path
        for path in evidence_root.iterdir()
        if path.is_dir() and path.name[:3].isdigit()
    }
    ious: dict[str, list[float]] = {"full_mask": [], "left_digit_mask": [], "right_digit_mask": []}
    differences: list[dict[str, object]] = []
    for row in rows:
        sample_id = row["id"]
        output = pipeline.infer_file(
            MAIN_ROOT / "p图合集" / row["file"], sample_id=sample_id
        )
        expected = {
            "branch": row["branch"],
            "accepted": row["accepted"].lower() == "true",
            "prediction": row["prediction"],
            "digit_candidate": row["digit_prediction"],
            "target_candidate": row["target_code_prediction"],
        }
        actual = matcher_fields(output.match)
        if actual != expected:
            differences.append({"id": sample_id, "expected": expected, "actual": actual})
        reference = evidence[sample_id]
        ious["full_mask"].append(
            mask_iou(output.preprocessed.full_mask, read_mask(reference / "12_target_256x256.png"))
        )
        ious["left_digit_mask"].append(
            mask_iou(output.preprocessed.left_digit_mask, read_mask(reference / "10_left_digit_128x256.png"))
        )
        ious["right_digit_mask"].append(
            mask_iou(output.preprocessed.right_digit_mask, read_mask(reference / "11_right_digit_128x256.png"))
        )
    if differences:
        raise RuntimeError(f"full matcher regression failed: {differences}")
    statistics = {
        key: {
            "minimum": float(min(values)),
            "mean": float(sum(values) / len(values)),
            "pixel_exact_cases": sum(abs(value - 1.0) < 1e-15 for value in values),
        }
        for key, values in ious.items()
    }
    minimum_limits = {"full_mask": 0.998, "left_digit_mask": 0.999, "right_digit_mask": 0.90}
    for key, limit in minimum_limits.items():
        if statistics[key]["minimum"] < limit:
            raise RuntimeError(f"full {key} IoU drifted: {statistics[key]}")
    return {
        "samples": len(rows),
        "semantic_exact": len(rows),
        "checked_fields": [
            "branch",
            "accepted",
            "prediction",
            "digit_candidate",
            "target_candidate",
        ],
        "mask_iou": statistics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="also rerun all 118 archived raw images"
    )
    args = parser.parse_args()
    pipeline = FullVisionPipeline()
    report: dict[str, object] = {
        "status": "ok",
        "model": pipeline.model_info(),
        "smoke_cases": verify_smoke(pipeline),
    }
    if args.full:
        report["full_regression"] = verify_full(pipeline)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
