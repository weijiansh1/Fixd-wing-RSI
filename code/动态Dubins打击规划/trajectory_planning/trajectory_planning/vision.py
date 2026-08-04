"""Vision-to-terminal-guidance target selection and freshness checks."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import (
    PlanningRequest,
    PositionENU,
    ResolvedTarget,
    TargetSource,
    VisionTargetObservation,
    _finite,
)


@dataclass(frozen=True, slots=True)
class VisionTrackConfig:
    max_age_s: float = 0.5
    future_tolerance_s: float = 0.05
    min_confidence: float = 0.5
    max_nominal_correction_m: float = 25.0

    def __post_init__(self) -> None:
        for name in ("max_age_s", "future_tolerance_s", "max_nominal_correction_m"):
            value = _finite(getattr(self, name), name=name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)
        confidence = _finite(self.min_confidence, name="min_confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        object.__setattr__(self, "min_confidence", confidence)


class VisionTargetSelector:
    """Use a fresh ENU visual track, otherwise fall back to the nominal target."""

    def __init__(self, config: VisionTrackConfig | None = None) -> None:
        self.config = config or VisionTrackConfig()

    def resolve(
        self,
        request: PlanningRequest,
        observation: VisionTargetObservation | None,
    ) -> ResolvedTarget:
        if not isinstance(request, PlanningRequest):
            raise TypeError("request must be PlanningRequest")
        nominal = request.target.position
        if observation is None:
            return ResolvedTarget(
                position=nominal,
                velocity_enu_mps=(0.0, 0.0, 0.0),
                source=TargetSource.NOMINAL,
                observation_age_s=None,
                vision_rejection_reasons=("VISION_UNAVAILABLE",),
            )

        age_s = request.timestamp_s - observation.observed_at_s
        correction_m = math.dist(
            nominal.horizontal_m,
            observation.target_position.horizontal_m,
        )
        reasons: list[str] = []
        if age_s < -self.config.future_tolerance_s:
            reasons.append("VISION_FROM_FUTURE")
        if age_s > self.config.max_age_s:
            reasons.append("VISION_STALE")
        if observation.confidence < self.config.min_confidence:
            reasons.append("VISION_LOW_CONFIDENCE")
        if correction_m > self.config.max_nominal_correction_m:
            reasons.append("VISION_CORRECTION_TOO_LARGE")
        if reasons:
            return ResolvedTarget(
                position=nominal,
                velocity_enu_mps=(0.0, 0.0, 0.0),
                source=TargetSource.NOMINAL,
                observation_age_s=age_s,
                vision_rejection_reasons=tuple(reasons),
            )

        propagation_s = max(age_s, 0.0)
        velocity = np.asarray(observation.target_velocity_enu_mps)
        position = np.asarray(
            (
                observation.target_position.x_m,
                observation.target_position.y_m,
                observation.target_position.z_m,
            )
        ) + velocity * propagation_s
        return ResolvedTarget(
            position=PositionENU(*position),
            velocity_enu_mps=observation.target_velocity_enu_mps,
            source=TargetSource.VISION,
            observation_age_s=age_s,
        )
