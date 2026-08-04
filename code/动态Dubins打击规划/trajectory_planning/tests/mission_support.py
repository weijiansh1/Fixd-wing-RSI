"""Shared builders for the strike-mission tests."""

from __future__ import annotations

import math

from trajectory_planning import PlanningRequest, PositionENU, VelocityReference

from trajectory_planning import VisionTargetObservation


TARGET_XY_M = (50.0, 50.0)
RELEASE_ALTITUDE_M = 30.0
GROUND_SPEED_MPS = 14.0


def request_at(
    timestamp_s: float,
    *,
    x_m: float = 0.0,
    y_m: float = 0.0,
    z_m: float = RELEASE_ALTITUDE_M,
    heading_rad: float = 0.0,
    speed_mps: float = GROUND_SPEED_MPS,
    wind_xy_mps: tuple[float, float] = (0.0, 0.0),
    target_xy_m: tuple[float, float] = TARGET_XY_M,
    target_z_m: float = 0.0,
) -> PlanningRequest:
    """A ground-referenced ENU navigation input flying on ``heading_rad``."""
    return PlanningRequest.from_enu_components(
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        u_mps=speed_mps * math.cos(heading_rad),
        v_mps=speed_mps * math.sin(heading_rad),
        w_mps=0.0,
        heading_rad=heading_rad,
        wind_x_mps=wind_xy_mps[0],
        wind_y_mps=wind_xy_mps[1],
        wind_z_mps=0.0,
        target_x_m=target_xy_m[0],
        target_y_m=target_xy_m[1],
        target_z_m=target_z_m,
        timestamp_s=timestamp_s,
        velocity_reference=VelocityReference.GROUND,
    )


def observation_at(
    timestamp_s: float,
    *,
    x_m: float = TARGET_XY_M[0],
    y_m: float = TARGET_XY_M[1],
    z_m: float = 0.0,
    confidence: float = 0.9,
    velocity_enu_mps: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> VisionTargetObservation:
    return VisionTargetObservation(
        target_position=PositionENU(x_m, y_m, z_m),
        observed_at_s=timestamp_s,
        confidence=confidence,
        target_velocity_enu_mps=velocity_enu_mps,
        track_id="test-track",
    )
