"""Wind-aligned rolling Dubins planner with explicit lifecycle state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np

from .contracts import PlanningRequest
from .dubins import DubinsPath, SampledPath, enumerate_dubins_paths
from .models import PlanarVehicleState, Pose2D, VectorLike, as_vector2, finite_float


class ApproachMode(str, Enum):
    """Final approach direction relative to the wind-toward vector."""

    HEADWIND = "HEADWIND"
    TAILWIND = "TAILWIND"


class PlannerPhase(str, Enum):
    DUBINS_APPROACH = "DUBINS_APPROACH"
    PN_ATTACK = "PN_ATTACK"
    FROZEN = "FROZEN"


class UpdateStatus(str, Enum):
    INITIAL_PLAN = "INITIAL_PLAN"
    REPLANNED = "REPLANNED"
    REUSED = "REUSED"
    REPLAN_REJECTED = "REPLAN_REJECTED"
    PN_STARTED = "PN_STARTED"
    PN_ACTIVE = "PN_ACTIVE"
    FROZEN = "FROZEN"


@dataclass(frozen=True, slots=True)
class DynamicDubinsConfig:
    """Configuration for wind-aligned dynamic Dubins planning.

    ``attack_axis_distance_m`` defines the target-to-entry distance. It is the
    geometric counterpart of ``R_f`` in the planning description.

    Path length already includes the distance flown on turns. The optional
    ``turn_penalty_m_per_rad`` adds an explicit manoeuvre penalty without hiding
    its calibration units.
    """

    min_turn_radius_m: float = 40.0
    attack_axis_distance_m: float = 70.0
    replan_interval_s: float = 1.0
    entry_capture_radius_m: float = 10.0
    pn_switch_radius_m: float | None = None
    sample_step_m: float = 0.5
    length_weight: float = 1.0
    turn_penalty_m_per_rad: float = 0.0
    approach_switch_penalty_m: float = 0.0
    family_switch_penalty_m: float = 0.0
    max_replan_length_increase_m: float | None = None
    calm_wind_threshold_mps: float = 0.05

    def __post_init__(self) -> None:
        positive_fields = (
            "min_turn_radius_m",
            "attack_axis_distance_m",
            "replan_interval_s",
            "entry_capture_radius_m",
            "sample_step_m",
            "calm_wind_threshold_mps",
        )
        for name in positive_fields:
            value = finite_float(getattr(self, name), name=name)
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)

        non_negative_fields = (
            "length_weight",
            "turn_penalty_m_per_rad",
            "approach_switch_penalty_m",
            "family_switch_penalty_m",
        )
        for name in non_negative_fields:
            value = finite_float(getattr(self, name), name=name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)
        if self.length_weight == 0.0 and self.turn_penalty_m_per_rad == 0.0:
            raise ValueError("at least one path cost weight must be positive")

        for name in ("pn_switch_radius_m", "max_replan_length_increase_m"):
            value = getattr(self, name)
            if value is None:
                continue
            validated = finite_float(value, name=name)
            if validated <= 0.0:
                raise ValueError(f"{name} must be positive when provided")
            object.__setattr__(self, name, validated)


@dataclass(frozen=True, slots=True)
class ApproachAxis:
    mode: ApproachMode
    direction_unit: tuple[float, float]
    entry_position_m: tuple[float, float]
    heading_rad: float


@dataclass(frozen=True, slots=True)
class CandidateTrajectory:
    """One approach-axis and Dubins-family combination."""

    approach_axis: ApproachAxis
    path: DubinsPath
    path_length_cost_m: float
    turn_cost_m: float
    switch_cost_m: float
    total_cost_m: float


@dataclass(frozen=True, slots=True)
class TrajectoryPlan:
    revision: int
    planned_at_s: float
    target_position_m: tuple[float, float]
    target_altitude_m: float
    planned_altitude_m: float
    wind_mps: tuple[float, float]
    selected: CandidateTrajectory
    candidates: tuple[CandidateTrajectory, ...]
    sampled_path: SampledPath

    @property
    def positions_enu_m(self) -> np.ndarray:
        """Return the fixed-altitude path as an ``n x 3`` ENU array."""
        altitude = np.full(
            (len(self.sampled_path.positions_m), 1), self.planned_altitude_m
        )
        positions = np.hstack((self.sampled_path.positions_m, altitude))
        positions.setflags(write=False)
        return positions

    @property
    def target_position_enu_m(self) -> tuple[float, float, float]:
        return *self.target_position_m, self.target_altitude_m


@dataclass(frozen=True, slots=True)
class FrozenTerminalState:
    """Immutable navigation/environment snapshot used after terminal freeze."""

    frozen_at_s: float
    aircraft_position_enu_m: tuple[float, float, float]
    reported_velocity_enu_mps: tuple[float, float, float]
    ground_velocity_enu_mps: tuple[float, float, float]
    heading_rad: float
    wind_enu_mps: tuple[float, float, float]
    target_position_enu_m: tuple[float, float, float]
    approach_heading_rad: float


@dataclass(frozen=True, slots=True)
class PlanningUpdate:
    status: UpdateStatus
    phase: PlannerPhase
    plan: TrajectoryPlan
    frozen_state: FrozenTerminalState | None = None
    reason: str = ""

    @property
    def replanned(self) -> bool:
        return self.status in (UpdateStatus.INITIAL_PLAN, UpdateStatus.REPLANNED)


def build_approach_axes(
    *,
    target_position_m: VectorLike,
    wind_mps: VectorLike,
    attack_axis_distance_m: float,
    reference_position_m: VectorLike | None = None,
    reference_heading_rad: float | None = None,
    calm_wind_threshold_mps: float = 0.05,
) -> tuple[ApproachAxis, ApproachAxis]:
    """Build headwind and tailwind final-entry axes.

    For calm wind, the current line of sight supplies a deterministic axis. If
    position and target coincide, ``reference_heading_rad`` is used instead.
    """
    target = np.asarray(as_vector2(target_position_m, name="target_position_m"))
    wind = np.asarray(as_vector2(wind_mps, name="wind_mps"))
    distance = finite_float(attack_axis_distance_m, name="attack_axis_distance_m")
    threshold = finite_float(calm_wind_threshold_mps, name="calm_wind_threshold_mps")
    if distance <= 0.0 or threshold <= 0.0:
        raise ValueError("axis distance and calm-wind threshold must be positive")

    wind_speed = float(np.linalg.norm(wind))
    if wind_speed >= threshold:
        tailwind_direction = wind / wind_speed
    else:
        if reference_position_m is None:
            raise ValueError("reference_position_m is required when wind is calm")
        reference = np.asarray(
            as_vector2(reference_position_m, name="reference_position_m")
        )
        line_of_sight = target - reference
        line_of_sight_norm = float(np.linalg.norm(line_of_sight))
        if line_of_sight_norm >= 1e-9:
            tailwind_direction = line_of_sight / line_of_sight_norm
        elif reference_heading_rad is not None:
            heading = finite_float(reference_heading_rad, name="reference_heading_rad")
            tailwind_direction = np.array([math.cos(heading), math.sin(heading)])
        else:
            raise ValueError(
                "reference_heading_rad is required when calm-wind position equals target"
            )

    axes: list[ApproachAxis] = []
    for mode, direction in (
        (ApproachMode.HEADWIND, -tailwind_direction),
        (ApproachMode.TAILWIND, tailwind_direction),
    ):
        entry = target - distance * direction
        axes.append(
            ApproachAxis(
                mode=mode,
                direction_unit=(float(direction[0]), float(direction[1])),
                entry_position_m=(float(entry[0]), float(entry[1])),
                heading_rad=float(math.atan2(direction[1], direction[0])),
            )
        )
    return axes[0], axes[1]


def _candidate_trajectories(
    state: PlanarVehicleState,
    target_position_m: VectorLike,
    wind_mps: VectorLike,
    config: DynamicDubinsConfig,
    previous: CandidateTrajectory | None,
) -> tuple[CandidateTrajectory, ...]:
    target = as_vector2(target_position_m, name="target_position_m")
    wind = as_vector2(wind_mps, name="wind_mps")
    axes = build_approach_axes(
        target_position_m=target,
        wind_mps=wind,
        attack_axis_distance_m=config.attack_axis_distance_m,
        reference_position_m=state.position_m,
        reference_heading_rad=state.heading_rad,
        calm_wind_threshold_mps=config.calm_wind_threshold_mps,
    )
    start = state.pose
    candidates: list[CandidateTrajectory] = []
    for axis in axes:
        goal = Pose2D(*axis.entry_position_m, axis.heading_rad)
        for path in enumerate_dubins_paths(start, goal, config.min_turn_radius_m):
            length_cost = config.length_weight * path.length_m
            turn_cost = config.turn_penalty_m_per_rad * path.total_turn_angle_rad
            switch_cost = 0.0
            if previous is not None:
                if axis.mode is not previous.approach_axis.mode:
                    switch_cost += config.approach_switch_penalty_m
                if path.family != previous.path.family:
                    switch_cost += config.family_switch_penalty_m
            candidates.append(
                CandidateTrajectory(
                    approach_axis=axis,
                    path=path,
                    path_length_cost_m=length_cost,
                    turn_cost_m=turn_cost,
                    switch_cost_m=switch_cost,
                    total_cost_m=length_cost + turn_cost + switch_cost,
                )
            )
    return tuple(candidates)


def _make_plan(
    *,
    state: PlanarVehicleState,
    target_position_m: VectorLike,
    target_altitude_m: float,
    wind_mps: VectorLike,
    timestamp_s: float,
    config: DynamicDubinsConfig,
    revision: int,
    previous: CandidateTrajectory | None,
) -> TrajectoryPlan:
    timestamp = finite_float(timestamp_s, name="timestamp_s")
    target = as_vector2(target_position_m, name="target_position_m")
    target_altitude = finite_float(target_altitude_m, name="target_altitude_m")
    if state.altitude_m is None:
        raise ValueError("state altitude is required for a three-dimensional plan")
    wind = as_vector2(wind_mps, name="wind_mps")
    candidates = _candidate_trajectories(state, target, wind, config, previous)
    if not candidates:
        raise RuntimeError("no feasible wind-aligned Dubins trajectory")
    selected = min(
        candidates,
        key=lambda candidate: (
            candidate.total_cost_m,
            candidate.path.length_m,
            candidate.approach_axis.mode.value,
            candidate.path.family,
        ),
    )
    return TrajectoryPlan(
        revision=revision,
        planned_at_s=timestamp,
        target_position_m=target,
        target_altitude_m=target_altitude,
        planned_altitude_m=state.altitude_m,
        wind_mps=wind,
        selected=selected,
        candidates=candidates,
        sampled_path=selected.path.sample(config.sample_step_m),
    )


def plan_dynamic_dubins(
    request: PlanningRequest,
    config: DynamicDubinsConfig | None = None,
) -> TrajectoryPlan:
    """Stateless public planning interface for one three-dimensional request."""
    if not isinstance(request, PlanningRequest):
        raise TypeError("request must be PlanningRequest")
    resolved_config = config or DynamicDubinsConfig()
    return _make_plan(
        state=request.planar_aircraft,
        target_position_m=request.target_xy_m,
        target_altitude_m=request.target.position.z_m,
        wind_mps=request.wind_xy_mps,
        timestamp_s=request.timestamp_s,
        config=resolved_config,
        revision=1,
        previous=None,
    )


class DynamicDubinsPlanner:
    """Stateful rolling planner used by a guidance task loop."""

    def __init__(self, config: DynamicDubinsConfig | None = None) -> None:
        self.config = config or DynamicDubinsConfig()
        self._phase = PlannerPhase.DUBINS_APPROACH
        self._current_plan: TrajectoryPlan | None = None
        self._frozen_state: FrozenTerminalState | None = None
        self._last_timestamp_s: float | None = None

    @property
    def phase(self) -> PlannerPhase:
        return self._phase

    @property
    def current_plan(self) -> TrajectoryPlan | None:
        return self._current_plan

    @property
    def frozen_state(self) -> FrozenTerminalState | None:
        return self._frozen_state

    def reset(self) -> None:
        self._phase = PlannerPhase.DUBINS_APPROACH
        self._current_plan = None
        self._frozen_state = None
        self._last_timestamp_s = None

    def _validate_time(self, timestamp_s: float) -> float:
        timestamp = finite_float(timestamp_s, name="timestamp_s")
        if self._last_timestamp_s is not None and timestamp < self._last_timestamp_s:
            raise ValueError("planning timestamps must be non-decreasing")
        self._last_timestamp_s = timestamp
        return timestamp

    def _pn_entry_reached(self, request: PlanningRequest, plan: TrajectoryPlan) -> bool:
        position = np.asarray(request.aircraft.position.horizontal_m)
        entry = np.asarray(plan.selected.approach_axis.entry_position_m)
        if (
            float(np.linalg.norm(position - entry))
            <= self.config.entry_capture_radius_m
        ):
            return True
        if self.config.pn_switch_radius_m is None:
            return False
        target = np.asarray(request.target_xy_m)
        return (
            float(np.linalg.norm(position - target)) <= self.config.pn_switch_radius_m
        )

    def update(self, request: PlanningRequest) -> PlanningUpdate:
        """Create, reuse or roll a plan and report explicit lifecycle changes."""
        if not isinstance(request, PlanningRequest):
            raise TypeError("request must be PlanningRequest")
        timestamp = self._validate_time(request.timestamp_s)

        if self._phase is PlannerPhase.FROZEN:
            assert self._current_plan is not None
            return PlanningUpdate(
                UpdateStatus.FROZEN,
                self._phase,
                self._current_plan,
                self._frozen_state,
                "terminal state is frozen",
            )
        if self._phase is PlannerPhase.PN_ATTACK:
            assert self._current_plan is not None
            return PlanningUpdate(
                UpdateStatus.PN_ACTIVE,
                self._phase,
                self._current_plan,
                reason="PN attack is active; Dubins replanning is disabled",
            )

        if self._current_plan is not None and self._pn_entry_reached(
            request, self._current_plan
        ):
            self._phase = PlannerPhase.PN_ATTACK
            return PlanningUpdate(
                UpdateStatus.PN_STARTED,
                self._phase,
                self._current_plan,
                reason="PN switch condition reached",
            )

        target_changed = (
            self._current_plan is not None
            and request.target_xy_m != self._current_plan.target_position_m
        )
        plan_due = (
            self._current_plan is None
            or target_changed
            or timestamp - self._current_plan.planned_at_s
            >= self.config.replan_interval_s
        )
        if not plan_due:
            assert self._current_plan is not None
            return PlanningUpdate(
                UpdateStatus.REUSED,
                self._phase,
                self._current_plan,
                reason="minimum replanning interval has not elapsed",
            )

        previous = None if self._current_plan is None else self._current_plan.selected
        revision = 1 if self._current_plan is None else self._current_plan.revision + 1
        candidate_plan = _make_plan(
            state=request.planar_aircraft,
            target_position_m=request.target_xy_m,
            target_altitude_m=request.target.position.z_m,
            wind_mps=request.wind_xy_mps,
            timestamp_s=timestamp,
            config=self.config,
            revision=revision,
            previous=previous,
        )

        if (
            self._current_plan is not None
            and not target_changed
            and self.config.max_replan_length_increase_m is not None
        ):
            remaining = self._current_plan.sampled_path.remaining_length_m(
                request.aircraft.position.horizontal_m
            )
            allowed = remaining + self.config.max_replan_length_increase_m
            if candidate_plan.selected.path.length_m > allowed:
                return PlanningUpdate(
                    UpdateStatus.REPLAN_REJECTED,
                    self._phase,
                    self._current_plan,
                    reason=(
                        f"candidate length {candidate_plan.selected.path.length_m:.3f} m "
                        f"exceeds allowed remaining length {allowed:.3f} m"
                    ),
                )

        self._current_plan = candidate_plan
        status = UpdateStatus.INITIAL_PLAN if revision == 1 else UpdateStatus.REPLANNED
        if self._pn_entry_reached(request, candidate_plan):
            self._phase = PlannerPhase.PN_ATTACK
            status = UpdateStatus.PN_STARTED
        return PlanningUpdate(status, self._phase, candidate_plan)

    def freeze(self, request: PlanningRequest) -> FrozenTerminalState:
        """Freeze aircraft, wind and approach values after the PN release gate."""
        if not isinstance(request, PlanningRequest):
            raise TypeError("request must be PlanningRequest")
        self._validate_time(request.timestamp_s)
        if self._current_plan is None:
            raise RuntimeError("cannot freeze before a trajectory has been planned")
        if self._phase is PlannerPhase.FROZEN:
            assert self._frozen_state is not None
            return self._frozen_state
        if self._phase is not PlannerPhase.PN_ATTACK:
            raise RuntimeError("terminal state can only be frozen during PN_ATTACK")
        aircraft = request.aircraft
        snapshot = FrozenTerminalState(
            frozen_at_s=request.timestamp_s,
            aircraft_position_enu_m=(
                aircraft.position.x_m,
                aircraft.position.y_m,
                aircraft.position.z_m,
            ),
            reported_velocity_enu_mps=aircraft.velocity_enu_mps,
            ground_velocity_enu_mps=request.ground_velocity_enu_mps,
            heading_rad=aircraft.resolved_heading_rad,
            wind_enu_mps=request.wind.vector_mps,
            target_position_enu_m=(
                request.target.position.x_m,
                request.target.position.y_m,
                request.target.position.z_m,
            ),
            approach_heading_rad=self._current_plan.selected.approach_axis.heading_rad,
        )
        self._frozen_state = snapshot
        self._phase = PlannerPhase.FROZEN
        return snapshot
