#!/usr/bin/env python3
"""Run the fixed pipeline on selected numeric images under Image/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from image_pipeline_api import FlightImagePipeline, ImageDirectoryError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--select", nargs="+", metavar="ID", help="numeric image IDs, for example 01 05 12"
    )
    selection.add_argument(
        "--selection-file", type=Path, help="one numeric image ID or filename per line"
    )
    parser.add_argument("--output-dir", type=Path, help="new output directory")
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0, ...")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--list", action="store_true", help="list Image/ without loading models")
    args = parser.parse_args()

    try:
        pipeline = FlightImagePipeline(device=args.device)
        if args.list:
            print(json.dumps({"images": pipeline.list_images()}, ensure_ascii=False, indent=2))
            return
        result = pipeline.run(
            args.select,
            selection_file=args.selection_file,
            output_dir=args.output_dir,
            fail_fast=args.fail_fast,
        )
    except (ImageDirectoryError, FileNotFoundError, ValueError) as error:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        raise SystemExit(2) from error
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    if not result.ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
