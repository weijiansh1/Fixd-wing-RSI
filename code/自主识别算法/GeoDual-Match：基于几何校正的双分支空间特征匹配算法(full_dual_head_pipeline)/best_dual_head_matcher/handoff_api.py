"""Stable handoff adapter between preprocessing and the frozen matcher.

Application code may use ``InferenceEngine`` directly.  This wrapper exists to
make the integration boundary explicit for a separate team or coding agent:
one mapping containing three masks goes in, and the unchanged matcher result
comes out.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from matcher_api import InferenceEngine


PACKAGE_VERSION = "2026.08.03-handoff.1"
PACKAGE_ROOT = Path(__file__).resolve().parent
REQUIRED_MASK_KEYS = (
    "full_mask",
    "left_digit_mask",
    "right_digit_mask",
)


class HandoffMatcher:
    """One-process runtime facade; construct once and reuse for every sample."""

    def __init__(self, package_root: Path = PACKAGE_ROOT) -> None:
        self.package_root = Path(package_root).expanduser().resolve()
        self.engine = InferenceEngine.from_experiment(self.package_root)

    def predict_preprocessed(
        self,
        output: Mapping[str, Any],
        *,
        branch: str = "auto",
    ) -> dict[str, object]:
        """Infer one upstream output mapping that follows interface_contract.json."""
        missing = [key for key in REQUIRED_MASK_KEYS if key not in output]
        if missing:
            raise KeyError(f"preprocessor output is missing required keys: {missing}")
        return self.predict_masks(
            np.asarray(output["full_mask"]),
            np.asarray(output["left_digit_mask"]),
            np.asarray(output["right_digit_mask"]),
            branch=branch,
            sample_id=str(output.get("sample_id", "input")),
            stem=str(output.get("stem", output.get("sample_id", "input"))),
            source=str(output.get("source", "preprocessor")),
        )

    def predict_masks(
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
        """Infer three in-memory masks without changing matcher decisions."""
        return self.engine.infer_masks(
            full_mask,
            left_digit_mask,
            right_digit_mask,
            branch=branch,
            sample_id=sample_id,
            stem=stem,
            source=source,
        )

    def predict_files(
        self,
        full_mask: Path,
        left_digit_mask: Path,
        right_digit_mask: Path,
        *,
        branch: str = "auto",
        sample_id: str = "input",
        stem: str | None = None,
    ) -> dict[str, object]:
        return self.engine.infer_files(
            full_mask,
            left_digit_mask,
            right_digit_mask,
            branch=branch,
            sample_id=sample_id,
            stem=stem,
        )

    def predict_directory(
        self,
        directory: Path,
        *,
        branch: str = "auto",
        sample_id: str | None = None,
        stem: str | None = None,
    ) -> dict[str, object]:
        return self.engine.infer_directory(
            directory,
            branch=branch,
            sample_id=sample_id,
            stem=stem,
        )

    def model_info(self) -> dict[str, object]:
        return {
            "package_version": PACKAGE_VERSION,
            **self.engine.model_info(),
        }

    def interface_contract(self) -> dict[str, object]:
        path = self.package_root / "interface_contract.json"
        return json.loads(path.read_text(encoding="utf-8"))


def load_matcher(package_root: Path = PACKAGE_ROOT) -> HandoffMatcher:
    """Load the frozen runtime once at application startup."""
    return HandoffMatcher(package_root)


__all__ = [
    "HandoffMatcher",
    "PACKAGE_VERSION",
    "REQUIRED_MASK_KEYS",
    "load_matcher",
]
