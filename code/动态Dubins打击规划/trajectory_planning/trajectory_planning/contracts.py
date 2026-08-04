"""Input and output contracts for trajectory planning and strike execution.

The first half is the navigation input contract consumed by the planning core.
The second half is the mission contract: one tick in, one command set out.

World-frame quantities use ENU coordinates: ``x=east``, ``y=north`` and
``z=up``. Wind is a world-frame *toward* velocity. Body-frame velocity uses
FRD axes: ``u=forward``, ``v=right`` and ``w=down``.

The fixed-altitude Dubins core consumes only the horizontal projection. The
full three-dimensional values remain available to terminal guidance and the
bomb model, so upstream integration does not lose information.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .models import PlanarVehicleState, finite_float

if TYPE_CHECKING:
    from .planner import PlanningUpdate
    from .release_point import (
        FrozenReleasePlan,
        ReleaseGateEvaluation,
        ReleaseSolution,
    )


_HORIZONTAL_SPEED_EPSILON_MPS = 1e-6


class VelocityFrame(str, Enum):
    """Coordinate frame used by the aircraft velocity components."""

    ENU = "ENU"
    BODY_FRD = "BODY_FRD"


class VelocityReference(str, Enum):
    """Whether velocity is measured over ground or relative to the air."""

    GROUND = "GROUND"
    AIR_RELATIVE = "AIR_RELATIVE"


@dataclass(frozen=True, slots=True)
class PositionENU:
    """Position in metres in the east-north-up world frame."""

    x_m: float
    y_m: float
    z_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x_m", finite_float(self.x_m, name="x_m"))
        object.__setattr__(self, "y_m", finite_float(self.y_m, name="y_m"))
        object.__setattr__(self, "z_m", finite_float(self.z_m, name="z_m"))

    @property
    def horizontal_m(self) -> tuple[float, float]:
        return self.x_m, self.y_m


@dataclass(frozen=True, slots=True)
class Velocity3D:
    """Three velocity components with an explicit coordinate frame."""

    u_mps: float
    v_mps: float
    w_mps: float
    frame: VelocityFrame
    reference: VelocityReference = VelocityReference.GROUND

    def __post_init__(self) -> None:
        object.__setattr__(self, "u_mps", finite_float(self.u_mps, name="u_mps"))
        object.__setattr__(self, "v_mps", finite_float(self.v_mps, name="v_mps"))
        object.__setattr__(self, "w_mps", finite_float(self.w_mps, name="w_mps"))
        try:
            frame = VelocityFrame(self.frame)
        except ValueError as error:
            raise ValueError(f"unsupported velocity frame: {self.frame}") from error
        object.__setattr__(self, "frame", frame)
        try:
            reference = VelocityReference(self.reference)
        except ValueError as error:
            raise ValueError(
                f"unsupported velocity reference: {self.reference}"
            ) from error
        object.__setattr__(self, "reference", reference)

    def to_enu(self, heading_rad: float | None = None) -> tuple[float, float, float]:
        """Convert to ENU for the planar, zero-roll/zero-pitch planning model."""
        if self.frame is VelocityFrame.ENU:
            return self.u_mps, self.v_mps, self.w_mps
        if heading_rad is None:
            raise ValueError("heading_rad is required for BODY_FRD velocity")
        heading = finite_float(heading_rad, name="heading_rad")
        cos_heading = math.cos(heading)
        sin_heading = math.sin(heading)
        east = self.u_mps * cos_heading - self.v_mps * sin_heading
        north = self.u_mps * sin_heading + self.v_mps * cos_heading
        up = -self.w_mps
        return east, north, up


@dataclass(frozen=True, slots=True)
class AircraftState:
    """Aircraft navigation state at one timestamp."""

    position: PositionENU
    velocity: Velocity3D
    heading_rad: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.position, PositionENU):
            raise TypeError("position must be PositionENU")
        if not isinstance(self.velocity, Velocity3D):
            raise TypeError("velocity must be Velocity3D")
        if self.heading_rad is not None:
            object.__setattr__(
                self,
                "heading_rad",
                finite_float(self.heading_rad, name="heading_rad"),
            )
        if self.velocity.frame is VelocityFrame.BODY_FRD and self.heading_rad is None:
            raise ValueError("heading_rad is required when velocity uses BODY_FRD")

    @property
    def velocity_enu_mps(self) -> tuple[float, float, float]:
        return self.velocity.to_enu(self.heading_rad)

    @property
    def resolved_heading_rad(self) -> float:
        """Use measured heading when present, otherwise derive course from ENU velocity."""
        if self.heading_rad is not None:
            return self.heading_rad
        if self.velocity.reference is VelocityReference.AIR_RELATIVE:
            raise ValueError("heading_rad is required when velocity is AIR_RELATIVE")
        east, north, _ = self.velocity_enu_mps
        if math.hypot(east, north) < _HORIZONTAL_SPEED_EPSILON_MPS:
            raise ValueError("cannot derive heading from near-zero horizontal velocity")
        return math.atan2(north, east)

    @property
    def horizontal_speed_mps(self) -> float:
        east, north, _ = self.velocity_enu_mps
        return math.hypot(east, north)

    def to_planar_state(self) -> PlanarVehicleState:
        if self.velocity.reference is VelocityReference.AIR_RELATIVE:
            raise ValueError(
                "AIR_RELATIVE velocity needs wind; use PlanningRequest.planar_aircraft"
            )
        return PlanarVehicleState(
            position_m=self.position.horizontal_m,
            heading_rad=self.resolved_heading_rad,
            speed_mps=self.horizontal_speed_mps,
            altitude_m=self.position.z_m,
        )


@dataclass(frozen=True, slots=True)
class WindENU:
    """World-frame wind-toward velocity in metres per second."""

    east_mps: float
    north_mps: float
    up_mps: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "east_mps",
            finite_float(self.east_mps, name="wind.east_mps"),
        )
        object.__setattr__(
            self,
            "north_mps",
            finite_float(self.north_mps, name="wind.north_mps"),
        )
        object.__setattr__(
            self,
            "up_mps",
            finite_float(self.up_mps, name="wind.up_mps"),
        )

    @property
    def horizontal_mps(self) -> tuple[float, float]:
        return self.east_mps, self.north_mps

    @property
    def vector_mps(self) -> tuple[float, float, float]:
        return self.east_mps, self.north_mps, self.up_mps


@dataclass(frozen=True, slots=True)
class TargetPoint:
    """Static target position in the ENU world frame."""

    position: PositionENU

    def __post_init__(self) -> None:
        if not isinstance(self.position, PositionENU):
            raise TypeError("position must be PositionENU")


@dataclass(frozen=True, slots=True)
class PlanningRequest:
    """Complete upstream input for one rolling planning update."""

    aircraft: AircraftState
    wind: WindENU
    target: TargetPoint
    timestamp_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.aircraft, AircraftState):
            raise TypeError("aircraft must be AircraftState")
        if not isinstance(self.wind, WindENU):
            raise TypeError("wind must be WindENU")
        if not isinstance(self.target, TargetPoint):
            raise TypeError("target must be TargetPoint")
        object.__setattr__(
            self,
            "timestamp_s",
            finite_float(self.timestamp_s, name="timestamp_s"),
        )

    @property
    def planar_aircraft(self) -> PlanarVehicleState:
        return PlanarVehicleState(
            position_m=self.aircraft.position.horizontal_m,
            heading_rad=self.aircraft.resolved_heading_rad,
            speed_mps=self.horizontal_ground_speed_mps,
            altitude_m=self.aircraft.position.z_m,
        )

    @property
    def target_xy_m(self) -> tuple[float, float]:
        return self.target.position.horizontal_m

    @property
    def wind_xy_mps(self) -> tuple[float, float]:
        return self.wind.horizontal_mps

    @property
    def height_above_target_m(self) -> float:
        return self.aircraft.position.z_m - self.target.position.z_m

    @property
    def ground_velocity_enu_mps(self) -> tuple[float, float, float]:
        """Resolve the reported velocity to world-frame ground velocity."""
        reported = np.asarray(self.aircraft.velocity_enu_mps)
        if self.aircraft.velocity.reference is VelocityReference.AIR_RELATIVE:
            reported = reported + np.asarray(self.wind.vector_mps)
        return float(reported[0]), float(reported[1]), float(reported[2])

    @property
    def horizontal_ground_speed_mps(self) -> float:
        east, north, _ = self.ground_velocity_enu_mps
        return math.hypot(east, north)

    @classmethod
    def from_enu_components(
        cls,
        *,
        x_m: float,
        y_m: float,
        z_m: float,
        u_mps: float,
        v_mps: float,
        w_mps: float,
        wind_x_mps: float,
        wind_y_mps: float,
        wind_z_mps: float,
        target_x_m: float,
        target_y_m: float,
        target_z_m: float,
        timestamp_s: float,
        heading_rad: float | None = None,
        velocity_reference: VelocityReference = VelocityReference.GROUND,
    ) -> "PlanningRequest":
        """Build a request when ``u,v,w`` are already ENU velocity components."""
        return cls(
            aircraft=AircraftState(
                position=PositionENU(x_m, y_m, z_m),
                velocity=Velocity3D(
                    u_mps,
                    v_mps,
                    w_mps,
                    VelocityFrame.ENU,
                    velocity_reference,
                ),
                heading_rad=heading_rad,
            ),
            wind=WindENU(wind_x_mps, wind_y_mps, wind_z_mps),
            target=TargetPoint(PositionENU(target_x_m, target_y_m, target_z_m)),
            timestamp_s=timestamp_s,
        )

    @classmethod
    def from_body_components(
        cls,
        *,
        x_m: float,
        y_m: float,
        z_m: float,
        u_mps: float,
        v_mps: float,
        w_mps: float,
        heading_rad: float,
        wind_x_mps: float,
        wind_y_mps: float,
        wind_z_mps: float,
        target_x_m: float,
        target_y_m: float,
        target_z_m: float,
        timestamp_s: float,
        velocity_reference: VelocityReference = VelocityReference.AIR_RELATIVE,
    ) -> "PlanningRequest":
        """Build a request when ``u,v,w`` use body forward-right-down axes."""
        return cls(
            aircraft=AircraftState(
                position=PositionENU(x_m, y_m, z_m),
                velocity=Velocity3D(
                    u_mps,
                    v_mps,
                    w_mps,
                    VelocityFrame.BODY_FRD,
                    velocity_reference,
                ),
                heading_rad=heading_rad,
            ),
            wind=WindENU(wind_x_mps, wind_y_mps, wind_z_mps),
            target=TargetPoint(PositionENU(target_x_m, target_y_m, target_z_m)),
            timestamp_s=timestamp_s,
        )


# ----------------------------------------------------------------------------
# Mission contracts
# ----------------------------------------------------------------------------

#: The mission layer validates with the same helper as the planning core.
_finite = finite_float


def _vector(value: Sequence[float], size: int, *, name: str) -> tuple[float, ...]:
    if len(value) != size:
        raise ValueError(f"{name} must contain {size} values")
    return tuple(_finite(item, name=f"{name}[{index}]") for index, item in enumerate(value))


class MissionState(str, Enum):
    IDLE = "IDLE"
    DUBINS_APPROACH = "DUBINS_APPROACH"
    PN_ATTACK = "PN_ATTACK"
    RELEASE_RUN = "RELEASE_RUN"
    RELEASE_COMMAND_SENT = "RELEASE_COMMAND_SENT"
    RELEASED = "RELEASED"
    ABORTED = "ABORTED"


class GuidanceMode(str, Enum):
    PN_CORRECTION = "PN_CORRECTION"
    STRAIGHT_RELEASE_RUN = "STRAIGHT_RELEASE_RUN"


class TargetSource(str, Enum):
    NOMINAL = "NOMINAL"
    VISION = "VISION"


class MissionEventType(str, Enum):
    STARTED = "STARTED"
    PN_STARTED = "PN_STARTED"
    RELEASE_SOLUTION_FROZEN = "RELEASE_SOLUTION_FROZEN"
    RELEASE_COMMAND_ISSUED = "RELEASE_COMMAND_ISSUED"
    RELEASE_CONFIRMED = "RELEASE_CONFIRMED"
    REATTACK_STARTED = "REATTACK_STARTED"
    ABORTED = "ABORTED"


@dataclass(frozen=True, slots=True)
class VisionTargetObservation:
    """Vision-owned target estimate already transformed into the ENU world frame.

    Pixel-to-ray projection, camera extrinsics, aircraft attitude compensation and
    geolocation belong to the vision adapter.  The mission core never consumes raw
    pixels or camera-frame vectors.
    """

    target_position: PositionENU
    observed_at_s: float
    confidence: float
    target_velocity_enu_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    track_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.target_position, PositionENU):
            raise TypeError("target_position must be PositionENU")
        object.__setattr__(
            self,
            "observed_at_s",
            _finite(self.observed_at_s, name="observed_at_s"),
        )
        confidence = _finite(self.confidence, name="confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(
            self,
            "target_velocity_enu_mps",
            _vector(
                self.target_velocity_enu_mps,
                3,
                name="target_velocity_enu_mps",
            ),
        )
        if not isinstance(self.track_id, str):
            raise TypeError("track_id must be a string")


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    position: PositionENU
    velocity_enu_mps: tuple[float, float, float]
    source: TargetSource
    observation_age_s: float | None
    vision_rejection_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LateralGuidanceCommand:
    """Frame-neutral lateral command handed to the flight-control adapter."""

    issued_at_s: float
    mode: GuidanceMode
    normal_acceleration_mps2: float
    heading_rate_rps: float
    desired_heading_rad: float
    aimpoint_xy_m: tuple[float, float]
    target_source: TargetSource

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "issued_at_s", _finite(self.issued_at_s, name="issued_at_s")
        )
        if not isinstance(self.mode, GuidanceMode):
            object.__setattr__(self, "mode", GuidanceMode(self.mode))
        for name in (
            "normal_acceleration_mps2",
            "heading_rate_rps",
            "desired_heading_rad",
        ):
            object.__setattr__(self, name, _finite(getattr(self, name), name=name))
        object.__setattr__(
            self,
            "aimpoint_xy_m",
            _vector(self.aimpoint_xy_m, 2, name="aimpoint_xy_m"),
        )
        if not isinstance(self.target_source, TargetSource):
            object.__setattr__(
                self, "target_source", TargetSource(self.target_source)
            )


@dataclass(frozen=True, slots=True)
class PayloadReleaseCommand:
    """One-shot payload command; flight control must acknowledge actual release."""

    command_id: str
    issued_at_s: float
    release_position_enu_m: tuple[float, float, float]
    target_position_enu_m: tuple[float, float, float]
    predicted_landing_xy_m: tuple[float, float]
    predicted_flight_time_s: float

    def __post_init__(self) -> None:
        if not self.command_id:
            raise ValueError("command_id must not be empty")
        object.__setattr__(
            self, "issued_at_s", _finite(self.issued_at_s, name="issued_at_s")
        )
        object.__setattr__(
            self,
            "release_position_enu_m",
            _vector(self.release_position_enu_m, 3, name="release_position_enu_m"),
        )
        object.__setattr__(
            self,
            "target_position_enu_m",
            _vector(self.target_position_enu_m, 3, name="target_position_enu_m"),
        )
        object.__setattr__(
            self,
            "predicted_landing_xy_m",
            _vector(self.predicted_landing_xy_m, 2, name="predicted_landing_xy_m"),
        )
        object.__setattr__(
            self,
            "predicted_flight_time_s",
            _finite(self.predicted_flight_time_s, name="predicted_flight_time_s"),
        )


@dataclass(frozen=True, slots=True)
class MissionEvent:
    event_type: MissionEventType
    timestamp_s: float
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, MissionEventType):
            object.__setattr__(
                self, "event_type", MissionEventType(self.event_type)
            )
        object.__setattr__(
            self, "timestamp_s", _finite(self.timestamp_s, name="timestamp_s")
        )


@dataclass(frozen=True, slots=True)
class MissionTick:
    navigation: PlanningRequest
    vision: VisionTargetObservation | None = None
    payload_armed: bool = False
    release_authorized: bool = False
    payload_released: bool = False
    abort_requested: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.navigation, PlanningRequest):
            raise TypeError("navigation must be PlanningRequest")
        if self.vision is not None and not isinstance(
            self.vision, VisionTargetObservation
        ):
            raise TypeError("vision must be VisionTargetObservation when supplied")


@dataclass(frozen=True, slots=True)
class MissionOutput:
    state: MissionState
    planning_update: PlanningUpdate | None = None
    resolved_target: ResolvedTarget | None = None
    guidance_command: LateralGuidanceCommand | None = None
    release_solution: ReleaseSolution | None = None
    frozen_release_plan: FrozenReleasePlan | None = None
    release_gate: ReleaseGateEvaluation | None = None
    payload_command: PayloadReleaseCommand | None = None
    blockers: tuple[str, ...] = ()
    events: tuple[MissionEvent, ...] = ()
