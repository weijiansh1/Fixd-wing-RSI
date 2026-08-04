"""Lateral guidance: bounded PN homing and frozen-line straight-run tracking.

The mission core only ever produces *lateral* commands. Airspeed and altitude
stay with the autopilot, and the Dubins approach is handed over as a sampled
trajectory rather than as a per-tick command, because path tracking is the
flight controller's job. Only the two terminal modes need a direct lateral
channel: PN correction toward the ballistic aimpoint, and the straight run
along the frozen release line.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .models import VectorLike, as_vector2, finite_float
from .contracts import (
    GuidanceMode,
    LateralGuidanceCommand,
    PlanningRequest,
    TargetSource,
    _finite,
)


@dataclass(frozen=True, slots=True)
class PNConfig:
    navigation_constant: float = 4.0
    min_turn_radius_m: float = 40.0
    range_epsilon_m: float = 1e-8

    def __post_init__(self) -> None:
        navigation_constant = finite_float(
            self.navigation_constant, name="navigation_constant"
        )
        radius = finite_float(self.min_turn_radius_m, name="min_turn_radius_m")
        epsilon = finite_float(self.range_epsilon_m, name="range_epsilon_m")
        if navigation_constant <= 0.0:
            raise ValueError("navigation_constant must be positive")
        if radius <= 0.0:
            raise ValueError("min_turn_radius_m must be positive")
        if epsilon <= 0.0:
            raise ValueError("range_epsilon_m must be positive")
        object.__setattr__(self, "navigation_constant", navigation_constant)
        object.__setattr__(self, "min_turn_radius_m", radius)
        object.__setattr__(self, "range_epsilon_m", epsilon)


@dataclass(frozen=True, slots=True)
class PNCommand:
    normal_acceleration_mps2: float
    raw_normal_acceleration_mps2: float
    acceleration_limit_mps2: float
    heading_rate_rps: float
    line_of_sight_angle_rad: float
    line_of_sight_rate_rps: float
    closing_speed_mps: float
    range_m: float
    saturated: bool


class ProportionalNavigation:
    """Compute a bounded planar PN command for a constant-speed vehicle."""

    def __init__(self, config: PNConfig | None = None) -> None:
        self.config = config or PNConfig()

    def command(
        self,
        position_m: VectorLike,
        heading_rad: float,
        target_m: VectorLike,
        speed_mps: float,
        target_velocity_mps: VectorLike = (0.0, 0.0),
        own_velocity_mps: VectorLike | None = None,
    ) -> PNCommand:
        position = np.asarray(as_vector2(position_m, name="position_m"), dtype=float)
        target = np.asarray(as_vector2(target_m, name="target_m"), dtype=float)
        target_velocity = np.asarray(
            as_vector2(target_velocity_mps, name="target_velocity_mps"),
            dtype=float,
        )
        heading = finite_float(heading_rad, name="heading_rad")
        speed = finite_float(speed_mps, name="speed_mps")
        if speed <= 0.0:
            raise ValueError("speed_mps must be positive")

        relative_position = target - position
        range_m = float(np.linalg.norm(relative_position))
        acceleration_limit = speed**2 / self.config.min_turn_radius_m
        if range_m < self.config.range_epsilon_m:
            return PNCommand(
                normal_acceleration_mps2=0.0,
                raw_normal_acceleration_mps2=0.0,
                acceleration_limit_mps2=acceleration_limit,
                heading_rate_rps=0.0,
                line_of_sight_angle_rad=heading,
                line_of_sight_rate_rps=0.0,
                closing_speed_mps=0.0,
                range_m=range_m,
                saturated=False,
            )

        own_velocity = (
            speed * np.array([math.cos(heading), math.sin(heading)])
            if own_velocity_mps is None
            else np.asarray(as_vector2(own_velocity_mps, name="own_velocity_mps"))
        )
        relative_velocity = target_velocity - own_velocity
        line_of_sight = relative_position / range_m
        line_of_sight_rate = float(
            (
                relative_position[0] * relative_velocity[1]
                - relative_position[1] * relative_velocity[0]
            )
            / range_m**2
        )
        closing_speed = max(0.0, -float(np.dot(line_of_sight, relative_velocity)))
        raw_acceleration = (
            self.config.navigation_constant * closing_speed * line_of_sight_rate
        )
        acceleration = float(
            np.clip(
                raw_acceleration,
                -acceleration_limit,
                acceleration_limit,
            )
        )
        return PNCommand(
            normal_acceleration_mps2=acceleration,
            raw_normal_acceleration_mps2=raw_acceleration,
            acceleration_limit_mps2=acceleration_limit,
            heading_rate_rps=acceleration / speed,
            line_of_sight_angle_rad=float(
                math.atan2(
                    relative_position[1],
                    relative_position[0],
                )
            ),
            line_of_sight_rate_rps=line_of_sight_rate,
            closing_speed_mps=closing_speed,
            range_m=range_m,
            saturated=not math.isclose(acceleration, raw_acceleration, abs_tol=1e-12),
        )

    def command_from_request(self, request: PlanningRequest) -> PNCommand:
        """Compute PN directly from the reviewed three-dimensional contract."""
        if not isinstance(request, PlanningRequest):
            raise TypeError("request must be PlanningRequest")
        return self.command(
            position_m=request.aircraft.position.horizontal_m,
            heading_rad=request.aircraft.resolved_heading_rad,
            target_m=request.target_xy_m,
            speed_mps=request.horizontal_ground_speed_mps,
            own_velocity_mps=request.ground_velocity_enu_mps[:2],
        )


# --------------------------------------------------------------------------
# Straight release run
# --------------------------------------------------------------------------


def wrap_angle(angle_rad: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    return (float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi


def angle_error(angle_rad: float, reference_rad: float) -> float:
    """Signed shortest difference ``angle - reference``."""
    return wrap_angle(float(angle_rad) - float(reference_rad))


@dataclass(frozen=True, slots=True)
class LateralControlConfig:
    """Bounds and gains for the straight release run.

    ``cross_track_gain_1ps`` has units of 1/s: it is converted into an
    intercept angle by ``atan(gain * cross_track / speed)``, so the same gain
    behaves consistently across the 12-15 m/s ground-speed envelope.
    """

    min_turn_radius_m: float = 40.0
    cross_track_gain_1ps: float = 0.35
    max_intercept_angle_rad: float = math.radians(35.0)
    heading_gain_1ps: float = 1.2
    min_speed_mps: float = 1.0

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = _finite(getattr(self, name), name=name)
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.max_intercept_angle_rad >= math.pi / 2.0:
            raise ValueError("max_intercept_angle_rad must be below 90 degrees")


class StraightRunController:
    """Hold the frozen release line with a bounded intercept-angle law."""

    def __init__(self, config: LateralControlConfig | None = None) -> None:
        self.config = config or LateralControlConfig()

    def cross_track_m(
        self,
        position_xy_m: tuple[float, float],
        line_origin_xy_m: tuple[float, float],
        direction_xy: tuple[float, float],
    ) -> float:
        """Signed offset from the line; positive means left of the direction."""
        direction = _unit_vector(direction_xy)
        left = np.array([-direction[1], direction[0]])
        offset = np.asarray(position_xy_m, dtype=float) - np.asarray(
            line_origin_xy_m, dtype=float
        )
        return float(np.dot(offset, left))

    def command(
        self,
        *,
        issued_at_s: float,
        position_xy_m: tuple[float, float],
        heading_rad: float,
        speed_mps: float,
        line_origin_xy_m: tuple[float, float],
        direction_xy: tuple[float, float],
        aimpoint_xy_m: tuple[float, float],
        target_source: TargetSource,
    ) -> LateralGuidanceCommand:
        speed = _finite(speed_mps, name="speed_mps")
        if speed < self.config.min_speed_mps:
            raise ValueError("speed_mps is below the controllable minimum")
        direction = _unit_vector(direction_xy)
        line_heading = math.atan2(direction[1], direction[0])
        cross = self.cross_track_m(position_xy_m, line_origin_xy_m, direction)

        # Positive cross-track means the aircraft is left of the line, so the
        # intercept angle is subtracted from the line heading to turn right.
        intercept = math.atan2(self.config.cross_track_gain_1ps * cross, speed)
        intercept = float(
            np.clip(
                intercept,
                -self.config.max_intercept_angle_rad,
                self.config.max_intercept_angle_rad,
            )
        )
        desired_heading = wrap_angle(line_heading - intercept)

        rate_limit = speed / self.config.min_turn_radius_m
        heading_rate = float(
            np.clip(
                self.config.heading_gain_1ps
                * angle_error(desired_heading, heading_rad),
                -rate_limit,
                rate_limit,
            )
        )
        return LateralGuidanceCommand(
            issued_at_s=issued_at_s,
            mode=GuidanceMode.STRAIGHT_RELEASE_RUN,
            normal_acceleration_mps2=speed * heading_rate,
            heading_rate_rps=heading_rate,
            desired_heading_rad=desired_heading,
            aimpoint_xy_m=(float(aimpoint_xy_m[0]), float(aimpoint_xy_m[1])),
            target_source=target_source,
        )


def pn_lateral_command(
    command: PNCommand,
    *,
    issued_at_s: float,
    aimpoint_xy_m: tuple[float, float],
    target_source: TargetSource,
) -> LateralGuidanceCommand:
    """Wrap a bounded PN solution as a flight-control lateral command.

    ``desired_heading_rad`` carries the line-of-sight angle. It is a degraded
    fallback for autopilots that only accept a heading setpoint; the primary
    channels remain normal acceleration and heading rate, which already respect
    the minimum-turn-radius limit applied inside PN.
    """
    if not isinstance(command, PNCommand):
        raise TypeError("command must be PNCommand")
    return LateralGuidanceCommand(
        issued_at_s=issued_at_s,
        mode=GuidanceMode.PN_CORRECTION,
        normal_acceleration_mps2=command.normal_acceleration_mps2,
        heading_rate_rps=command.heading_rate_rps,
        desired_heading_rad=wrap_angle(command.line_of_sight_angle_rad),
        aimpoint_xy_m=(float(aimpoint_xy_m[0]), float(aimpoint_xy_m[1])),
        target_source=target_source,
    )


def _unit_vector(direction_xy: tuple[float, float]) -> np.ndarray:
    direction = np.asarray(direction_xy, dtype=float)
    if direction.shape != (2,) or not np.all(np.isfinite(direction)):
        raise ValueError("direction_xy must be a finite 2-vector")
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        raise ValueError("direction_xy must be non-zero")
    return direction / norm
