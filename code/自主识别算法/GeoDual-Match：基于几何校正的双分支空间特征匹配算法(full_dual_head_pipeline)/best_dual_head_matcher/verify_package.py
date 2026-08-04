#!/usr/bin/env python3
"""Verify package integrity, model compatibility and the handoff API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from handoff_api import PACKAGE_VERSION, load_matcher


ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_integrity() -> int:
    manifest_path = ROOT / "PACKAGE_MANIFEST.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload["package_version"] != PACKAGE_VERSION:
        raise RuntimeError("package manifest version does not match handoff API")
    checked = 0
    for record in payload["files"]:
        path = ROOT / record["name"]
        if not path.is_file():
            raise RuntimeError(f"package file is missing: {record['name']}")
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise RuntimeError(f"package file failed integrity check: {record['name']}")
        checked += 1
    return checked


def smoke_masks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    full = np.zeros((256, 256), np.uint8)
    left = np.zeros((256, 128), np.uint8)
    right = np.zeros((256, 128), np.uint8)
    full[48:208, 48:88] = 255
    full[48:208, 168:208] = 255
    left[32:224, 42:78] = 255
    right[32:224, 50:86] = 255
    return full, left, right


def verify_runtime() -> dict[str, object]:
    matcher = load_matcher(ROOT)
    info = matcher.model_info()
    expected = {
        "package_version": PACKAGE_VERSION,
        "online_learning": False,
        "full_shape": [256, 256],
        "digit_shape": [256, 128],
        "target_codes": 48,
        "digit_threshold": 0.5,
        "target_threshold": 0.4,
    }
    actual = {
        "package_version": info["package_version"],
        "online_learning": info["online_learning"],
        "full_shape": info["input"]["full_mask_shape"],
        "digit_shape": info["input"]["digit_mask_shape"],
        "target_codes": info["embedding"]["target_template_tensor"][0],
        "digit_threshold": info["selectors"]["digit_threshold"],
        "target_threshold": info["selectors"]["target_threshold"],
    }
    if actual != expected:
        raise RuntimeError(f"model self-description mismatch: {actual}")

    full, left, right = smoke_masks()
    mapping = {
        "full_mask": full,
        "left_digit_mask": left,
        "right_digit_mask": right,
        "sample_id": "package-smoke",
        "stem": "package-smoke",
        "source": "verify_package.py",
    }
    automatic = matcher.predict_preprocessed(mapping)
    digit = matcher.predict_preprocessed(mapping, branch="digit")
    target = matcher.predict_preprocessed(mapping, branch="target")
    if automatic["branch"] not in {"digit", "target", "ambiguous"}:
        raise RuntimeError("auto route returned an invalid branch")
    if digit["branch"] != "digit" or len(str(digit["prediction"])) != 2:
        raise RuntimeError("forced digit smoke test failed")
    if target["branch"] != "target":
        raise RuntimeError("forced target smoke test failed")
    if len(target["candidates"]["target"]["probabilities"]) != 48:
        raise RuntimeError("target candidate space is not 48 independent codes")
    return {
        "model": actual,
        "auto_smoke_branch": automatic["branch"],
        "digit_smoke_prediction": digit["prediction"],
        "target_smoke_prediction": target["prediction"],
    }


def main() -> None:
    checked = verify_integrity()
    runtime = verify_runtime()
    print(
        json.dumps(
            {
                "status": "ok",
                "package_root": str(ROOT),
                "integrity_files_checked": checked,
                "runtime": runtime,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
