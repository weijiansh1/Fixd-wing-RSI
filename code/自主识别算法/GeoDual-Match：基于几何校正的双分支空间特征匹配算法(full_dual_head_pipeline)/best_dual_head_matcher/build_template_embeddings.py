#!/usr/bin/env python3
"""Compile the 58 source template PNGs into the runtime embedding bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import spatial_features
from spatial_match_probabilities import (
    DIGIT_ANGLES,
    TEMPLATE_EMBEDDING_VERSION,
    TARGET_PATTERN,
    TARGET_TILTS,
    feature,
    read_mask,
    row_profile,
)


def arguments() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Compile digit and oriented-target PNGs into one NumPy bank."
    )
    parser.add_argument("--template-root", type=Path, default=root / "匹配库")
    parser.add_argument("--output", type=Path, default=root / "template_embeddings.npz")
    return parser.parse_args()


def file_record(path: Path) -> dict[str, object]:
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def compile_bank(template_root: Path, output: Path) -> None:
    template_root = template_root.expanduser().resolve()
    output = output.expanduser().resolve()

    digit_paths = [template_root / f"{digit}.png" for digit in range(10)]
    missing = [path.name for path in digit_paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing digit templates under {template_root}: {missing}")

    digit_features: list[list[np.ndarray]] = []
    digit_rows: list[list[np.ndarray]] = []
    for path in digit_paths:
        source = spatial_features.template_mask(path)
        variants = [
            spatial_features.canonical(
                spatial_features.rotate_mask(source, angle), spatial_features.SIZE
            )
            for angle in DIGIT_ANGLES
        ]
        digit_features.append([feature(mask) for mask in variants])
        digit_rows.append([row_profile(mask) for mask in variants])

    target_paths = sorted(template_root.glob("*_rot*.png"))
    parsed = [(path, TARGET_PATTERN.fullmatch(path.stem)) for path in target_paths]
    if len(parsed) != 48 or any(match is None for _, match in parsed):
        raise RuntimeError(
            f"expected 48 oriented target templates under {template_root}"
        )

    target_features: list[list[np.ndarray]] = []
    target_shapes: list[list[np.ndarray]] = []
    target_labels: list[str] = []
    for path, match in parsed:
        assert match is not None
        source = read_mask(path, template=True)
        variants = [
            spatial_features.canonical(
                spatial_features.rotate_mask(source, tilt), spatial_features.SIZE
            )
            for tilt in TARGET_TILTS
        ]
        target_labels.append(path.stem)
        target_features.append([feature(mask) for mask in variants])
        target_shapes.append(
            [spatial_features.shape_features(mask) for mask in variants]
        )

    manifest = {
        "source_template_count": len(digit_paths) + len(target_paths),
        "files": [file_record(path) for path in digit_paths + target_paths],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        format_version=np.array(TEMPLATE_EMBEDDING_VERSION),
        canonical_size=np.array(spatial_features.SIZE),
        hog_dimensions=np.array(1764),
        digit_labels=np.asarray([str(digit) for digit in range(10)]),
        digit_angles=np.asarray(DIGIT_ANGLES, np.float64),
        digit_features=np.asarray(digit_features, np.float32),
        digit_rows=np.asarray(digit_rows, np.float32),
        target_labels=np.asarray(target_labels),
        target_tilts=np.asarray(TARGET_TILTS, np.float64),
        target_features=np.asarray(target_features, np.float32),
        target_shapes=np.asarray(target_shapes, np.float32),
        source_manifest_json=np.array(json.dumps(manifest, ensure_ascii=False)),
    )
    print(output)


def main() -> None:
    args = arguments()
    compile_bank(args.template_root, args.output)


if __name__ == "__main__":
    main()
