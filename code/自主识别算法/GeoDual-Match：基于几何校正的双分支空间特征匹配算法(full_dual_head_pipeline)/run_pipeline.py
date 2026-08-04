#!/usr/bin/env python3
"""Run the complete raw-image pipeline and save its evidence chain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline_api import FullVisionPipeline, PipelineConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLO -> ROI keypoints -> three masks -> best dual-head matcher"
    )
    parser.add_argument("image", type=Path, help="input JPG/PNG image")
    parser.add_argument("--output-dir", type=Path, help="evidence output directory")
    parser.add_argument(
        "--branch", choices=("auto", "digit", "target"), default="auto"
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0, ...")
    args = parser.parse_args()

    pipeline = FullVisionPipeline(PipelineConfig(device=args.device))
    result = pipeline.infer_file(args.image, branch=args.branch)
    output = args.output_dir or Path("pipeline_output") / args.image.stem
    result.save(output)
    compact = {
        "output_dir": str(output.resolve()),
        "branch": result.match["branch"],
        "accepted": result.match["accepted"],
        "prediction": result.match["prediction"],
        "class_prediction": result.match["class_prediction"],
        "orientation_deg": result.match["orientation_deg"],
        "selector": result.match["selector"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
