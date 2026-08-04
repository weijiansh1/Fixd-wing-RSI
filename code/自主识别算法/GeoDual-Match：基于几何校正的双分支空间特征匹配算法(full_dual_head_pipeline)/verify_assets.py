#!/usr/bin/env python3
"""Verify the immutable model and regression assets in this package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if not path.is_file():
            errors.append(f"missing: {relative}")
            continue
        if path.stat().st_size != expected["bytes"]:
            errors.append(f"size mismatch: {relative}")
            continue
        if sha256(path) != expected["sha256"]:
            errors.append(f"sha256 mismatch: {relative}")
    if errors:
        raise RuntimeError("asset verification failed: " + "; ".join(errors))
    print(
        json.dumps(
            {
                "status": "ok",
                "package": manifest["package"],
                "version": manifest["version"],
                "files_checked": len(manifest["files"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
