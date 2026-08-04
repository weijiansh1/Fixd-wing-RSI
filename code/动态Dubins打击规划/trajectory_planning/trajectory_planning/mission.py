"""Strike mission executor: one navigation tick in, one command set out.

This is the application layer that ties the three engineered pieces together:

* ``planner`` supplies the wind-aligned rolling approach plan,
* ``guidance`` supplies the bounded PN terminal law and the frozen-line
  straight run,
* ``release_point`` turns an externally supplied lead into a release point,
* ``vision`` supplies the target they all agree on.

The ballistic model is **not** part of this package. The executor reaches it
only through the ``ReleaseLeadProvider`` seam in ``release_point``, so this
package builds, runs and tests with no bomb model installed.

The executor owns *only* mission logic and lifecycle state. It never touches
hardware, never blocks, never integrates aircraft dynamics and never keeps a
clock of its own: every decision is derived from the timestamp inside the tick,
so the same object runs identically in a simulator, in a replay and on the
aircraft.

Division of labour with the flight controller
---------------------------------------------
During ``DUBINS_APPROACH`` the output carries a *trajectory*
(``planning_update.plan.positions_enu_m``) and no lateral command: path
tracking belongs to the autopilot. Only the two terminal modes issue a direct
``LateralGuidanceCommand``. Payload release is a one-shot command that the
flight controller must acknowledge through ``MissionTick.payload_released``;
the executor never assumes its own command took effect.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import numpy as np

from .contracts import (
    LateralGuidanceCommand,
    MissionEvent,
    MissionEventType,
    MissionOutput,
    MissionState,
    MissionTick,
    PayloadReleaseCommand,
    PlanningRequest,
    PositionENU,
    ResolvedTarget,
    TargetPoint,
    _finite,
)
from .guidance import (
    LateralControlConfig,
    PNConfig,
    ProportionalNavigation,
    StraightRunController,
    pn_lateral_command,
)
from .planner import (
    DynamicDubinsConfig,
    DynamicDubinsPlanner,
    PlannerPhase,
    PlanningUpdate,
)
from .release_point import (
    FrozenReleasePlan,
    ReleaseGate,
    ReleaseGateConfig,
    ReleaseGateEvaluation,
    ReleasePointSolver,
    ReleaseSolution,
)
from .vision import VisionTrackConfig, VisionTargetSelector


TERMINAL_STATES = (MissionState.RELEASED, MissionState.ABORTED)

_GROUND_TRACK_EPSILON_MPS = 1e-6


@dataclass(frozen=True, slots=True)
class MissionConfig:
    """Mission-level policy on top of the component configurations.

    Vision is a terminal sensor, so by default it refines PN aiming and the
    release point but does not re-anchor the approach plan. The Dubins planner
    replans immediately whenever its target moves, and an unfiltered visual
    track moves on every tick; a plan that restarts from the current aircraft
    pose several times a second never converges onto its entry point. Set
    ``vision_updates_approach_plan`` only if the visual track is smoothed
    upstream, and keep ``planning_target_update_threshold_m`` above its noise.
    """

    planner: DynamicDubinsConfig = field(default_factory=DynamicDubinsConfig)
    pn: PNConfig = field(default_factory=PNConfig)
    vision: VisionTrackConfig = field(default_factory=VisionTrackConfig)
    gate: ReleaseGateConfig = field(default_factory=ReleaseGateConfig)
    lateral: LateralControlConfig = field(default_factory=LateralControlConfig)
    max_attack_cycles: int = 2
    release_ack_timeout_s: float = 1.0
    post_release_straight_m: float = 25.0
    freeze_max_heading_rate_rps: float = 0.10
    vision_updates_approach_plan: bool = False
    planning_target_update_threshold_m: float = 5.0

    def __post_init__(self) -> None:
        cycles = int(self.max_attack_cycles)
        if cycles < 1:
            raise ValueError("max_attack_cycles must be at least 1")
        object.__setattr__(self, "max_attack_cycles", cycles)
        for name in (
            "release_ack_timeout_s",
            "post_release_straight_m",
            "freeze_max_heading_rate_rps",
        ):
            value = _finite(getattr(self, name), name=name)
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        threshold = _finite(
            self.planning_target_update_threshold_m,
            name="planning_target_update_threshold_m",
        )
        if threshold < 0.0:
            raise ValueError("planning_target_update_threshold_m must be non-negative")
        object.__setattr__(self, "planning_target_update_threshold_m", threshold)
        object.__setattr__(
            self, "vision_updates_approach_plan", bool(self.vision_updates_approach_plan)
        )


class StrikeMissionExecutor:
    """Drive one strike from approach to release with explicit lifecycle state."""

    def __init__(
        self,
        release_solver: ReleasePointSolver,
        config: MissionConfig | None = None,
    ) -> None:
        if not isinstance(release_solver, ReleasePointSolver):
            raise TypeError("release_solver must be ReleasePointSolver")
        self.config = config or MissionConfig()
        self.release_solver = release_solver
        self._planner = DynamicDubinsPlanner(self.config.planner)
        self._pn = ProportionalNavigation(self.config.pn)
        self._selector = VisionTargetSelector(self.config.vision)
        self._gate = ReleaseGate(self.config.gate)
        self._straight_run = StraightRunController(self.config.lateral)
        self.reset()

    @classmethod
    def from_lead_provider(
        cls,
        provider,
        config: MissionConfig | None = None,
    ) -> "StrikeMissionExecutor":
        """Build an executor directly from a lead provider.

        ``provider`` is anything exposing ``lead(condition) -> ReleaseLead``,
        typically ``bomb_drop_simulation.LeadModel.from_fit_summary()``.
        """
        return cls(ReleasePointSolver(provider), config)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self._planner.reset()
        self._state = MissionState.IDLE
        self._attack_cycle = 0
        self._frozen: FrozenReleasePlan | None = None
        self._previous_along_track_m: float | None = None
        self._payload_command: PayloadReleaseCommand | None = None
        self._release_ack_position_xy_m: tuple[float, float] | None = None
        self._planning_target: PositionENU | None = None
        self._last_timestamp_s: float | None = None
        self._command_counter = 0

    @property
    def state(self) -> MissionState:
        return self._state

    @property
    def attack_cycle(self) -> int:
        """Number of PN attack runs started so far."""
        return self._attack_cycle

    @property
    def frozen_release_plan(self) -> FrozenReleasePlan | None:
        return self._frozen

    @property
    def payload_command(self) -> PayloadReleaseCommand | None:
        return self._payload_command

    @property
    def planner(self) -> DynamicDubinsPlanner:
        return self._planner

    @property
    def is_terminal(self) -> bool:
        return self._state in TERMINAL_STATES

    # ------------------------------------------------------------------
    # Tick
    # ------------------------------------------------------------------

    def step(self, tick: MissionTick) -> MissionOutput:
        """Advance the mission by one navigation update."""
        if not isinstance(tick, MissionTick):
            raise TypeError("tick must be MissionTick")
        timestamp_s = self._validate_time(tick.navigation.timestamp_s)
        events: list[MissionEvent] = []

        if self._state is MissionState.RELEASED:
            return self._released_output(tick, events)
        if self._state is MissionState.ABORTED:
            return MissionOutput(state=self._state, blockers=("MISSION_ABORTED",))

        if tick.abort_requested:
            return self._abort(timestamp_s, "ABORT_REQUESTED", events)

        resolved = self._selector.resolve(tick.navigation, tick.vision)
        request = self._planning_request(tick.navigation, resolved)

        if self._state is MissionState.IDLE:
            self._state = MissionState.DUBINS_APPROACH
            events.append(
                MissionEvent(MissionEventType.STARTED, timestamp_s, "mission started")
            )

        planning_update = self._planner.update(request)

        if self._state is MissionState.DUBINS_APPROACH:
            if planning_update.phase is PlannerPhase.PN_ATTACK:
                self._enter_pn_attack(timestamp_s, events)
            else:
                return self._approach_output(
                    tick, request, resolved, planning_update, events
                )

        if self._state is MissionState.PN_ATTACK:
            return self._run_pn_attack(
                tick, request, resolved, planning_update, events
            )
        if self._state in (
            MissionState.RELEASE_RUN,
            MissionState.RELEASE_COMMAND_SENT,
        ):
            return self._run_release(tick, request, resolved, planning_update, events)
        if self._state is MissionState.RELEASED:
            return self._released_output(tick, events, planning_update)
        raise RuntimeError(f"unhandled mission state: {self._state}")

    # ------------------------------------------------------------------
    # Phase handlers
    # ------------------------------------------------------------------

    def _approach_output(
        self,
        tick: MissionTick,
        request: PlanningRequest,
        resolved: ResolvedTarget,
        planning_update: PlanningUpdate,
        events: list[MissionEvent],
    ) -> MissionOutput:
        """Hand the sampled trajectory over and report the predicted solution."""
        solution = self._solve_release(request, resolved)
        blockers = ["NOT_IN_TERMINAL_PHASE", *self._readiness_blockers(tick, resolved)]
        if solution is not None:
            blockers.extend(solution.reasons)
        return MissionOutput(
            state=self._state,
            planning_update=planning_update,
            resolved_target=resolved,
            release_solution=solution,
            blockers=tuple(dict.fromkeys(blockers)),
            events=tuple(events),
        )

    def _run_pn_attack(
        self,
        tick: MissionTick,
        request: PlanningRequest,
        resolved: ResolvedTarget,
        planning_update: PlanningUpdate,
        events: list[MissionEvent],
    ) -> MissionOutput:
        timestamp_s = request.timestamp_s
        solution = self._solve_release(request, resolved)
        if solution is None:
            return MissionOutput(
                state=self._state,
                planning_update=planning_update,
                resolved_target=resolved,
                blockers=("NO_APPROACH_AXIS",),
                events=tuple(events),
            )

        aimpoint = self._aimpoint_xy_m(request, resolved, solution)
        command = self._pn_command(request, resolved, aimpoint)
        gate = self._gate.evaluate_freeze(
            request,
            solution,
            payload_armed=tick.payload_armed,
            release_authorized=tick.release_authorized,
            target_source=resolved.source,
        )

        settled = command is None or (
            abs(command.heading_rate_rps) <= self.config.freeze_max_heading_rate_rps
        )
        if gate.eligible and not settled:
            # Freezing mid-correction locks a direction the aircraft is still
            # turning away from, so the frozen ballistic solution would not
            # match the straight run that follows it.
            gate = replace_gate_blockers(gate, ("TURN_RATE_TOO_HIGH_TO_FREEZE",))
        elif gate.eligible:
            frozen = self._freeze(request, solution, resolved, gate, events)
            if frozen is not None:
                return self._run_release(
                    tick, request, resolved, planning_update, events
                )
            gate = replace_gate_blockers(gate, ("PLANNER_FREEZE_REJECTED",))
        elif _overshot(gate, self.config.gate.missed_release_overshoot_m):
            return self._restart_or_abort(
                timestamp_s,
                "release point overshot during PN attack",
                tick,
                request,
                resolved,
                events,
            )

        return MissionOutput(
            state=self._state,
            planning_update=planning_update,
            resolved_target=resolved,
            guidance_command=command,
            release_solution=solution,
            release_gate=gate,
            blockers=self._merge_blockers(tick, resolved, gate),
            events=tuple(events),
        )

    def _run_release(
        self,
        tick: MissionTick,
        request: PlanningRequest,
        resolved: ResolvedTarget,
        planning_update: PlanningUpdate,
        events: list[MissionEvent],
    ) -> MissionOutput:
        """Fly the frozen line, gate the release, and wait for the acknowledgement."""
        assert self._frozen is not None
        timestamp_s = request.timestamp_s
        solution = self._frozen.solution
        command = self._straight_run_command(request, resolved, solution)
        gate = self._gate.evaluate_release(
            request,
            self._frozen,
            payload_armed=tick.payload_armed,
            release_authorized=tick.release_authorized,
            previous_along_track_m=self._previous_along_track_m,
        )
        self._previous_along_track_m = gate.along_track_remaining_m

        if self._state is MissionState.RELEASE_COMMAND_SENT:
            return self._await_release_ack(
                tick, request, resolved, planning_update, command, gate, events
            )

        if gate.eligible:
            payload_command = self._issue_release(request, timestamp_s, events)
            return MissionOutput(
                state=self._state,
                planning_update=planning_update,
                resolved_target=resolved,
                guidance_command=command,
                release_solution=solution,
                frozen_release_plan=self._frozen,
                release_gate=gate,
                payload_command=payload_command,
                events=tuple(events),
            )

        if gate.missed_release_window:
            return self._restart_or_abort(
                timestamp_s,
                "release window missed on the frozen line",
                tick,
                request,
                resolved,
                events,
            )

        return MissionOutput(
            state=self._state,
            planning_update=planning_update,
            resolved_target=resolved,
            guidance_command=command,
            release_solution=solution,
            frozen_release_plan=self._frozen,
            release_gate=gate,
            blockers=self._merge_blockers(tick, resolved, gate),
            events=tuple(events),
        )

    def _await_release_ack(
        self,
        tick: MissionTick,
        request: PlanningRequest,
        resolved: ResolvedTarget,
        planning_update: PlanningUpdate,
        command: LateralGuidanceCommand | None,
        gate: ReleaseGateEvaluation,
        events: list[MissionEvent],
    ) -> MissionOutput:
        assert self._frozen is not None and self._payload_command is not None
        timestamp_s = request.timestamp_s
        if tick.payload_released:
            self._state = MissionState.RELEASED
            self._release_ack_position_xy_m = request.aircraft.position.horizontal_m
            events.append(
                MissionEvent(
                    MissionEventType.RELEASE_CONFIRMED,
                    timestamp_s,
                    f"payload release acknowledged for {self._payload_command.command_id}",
                )
            )
            return MissionOutput(
                state=self._state,
                planning_update=planning_update,
                resolved_target=resolved,
                guidance_command=command,
                release_solution=self._frozen.solution,
                frozen_release_plan=self._frozen,
                release_gate=gate,
                payload_command=self._payload_command,
                events=tuple(events),
            )

        elapsed_s = timestamp_s - self._payload_command.issued_at_s
        if elapsed_s > self.config.release_ack_timeout_s:
            return self._abort(
                timestamp_s,
                f"RELEASE_ACK_TIMEOUT after {elapsed_s:.2f} s",
                events,
            )
        return MissionOutput(
            state=self._state,
            planning_update=planning_update,
            resolved_target=resolved,
            guidance_command=command,
            release_solution=self._frozen.solution,
            frozen_release_plan=self._frozen,
            release_gate=gate,
            payload_command=self._payload_command,
            blockers=("AWAITING_RELEASE_ACK",),
            events=tuple(events),
        )

    def _released_output(
        self,
        tick: MissionTick,
        events: list[MissionEvent],
        planning_update: PlanningUpdate | None = None,
    ) -> MissionOutput:
        """Keep the straight run for the safe separation distance, then stop."""
        assert self._frozen is not None
        request = tick.navigation
        command: LateralGuidanceCommand | None = None
        if self._release_ack_position_xy_m is not None:
            direction = np.asarray(self._frozen.solution.attack_direction_xy)
            travelled = float(
                np.dot(
                    np.asarray(request.aircraft.position.horizontal_m)
                    - np.asarray(self._release_ack_position_xy_m),
                    direction,
                )
            )
            if travelled < self.config.post_release_straight_m:
                resolved = ResolvedTarget(
                    position=self._frozen.solution.target_now,
                    velocity_enu_mps=(0.0, 0.0, 0.0),
                    source=self._frozen.target_source,
                    observation_age_s=None,
                )
                command = self._straight_run_command(
                    request, resolved, self._frozen.solution
                )
        return MissionOutput(
            state=self._state,
            planning_update=planning_update,
            guidance_command=command,
            release_solution=self._frozen.solution,
            frozen_release_plan=self._frozen,
            payload_command=self._payload_command,
            events=tuple(events),
        )

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------

    def _enter_pn_attack(
        self, timestamp_s: float, events: list[MissionEvent]
    ) -> None:
        self._state = MissionState.PN_ATTACK
        self._attack_cycle += 1
        events.append(
            MissionEvent(
                MissionEventType.PN_STARTED,
                timestamp_s,
                f"PN attack run {self._attack_cycle}",
            )
        )

    def _freeze(
        self,
        request: PlanningRequest,
        solution: ReleaseSolution,
        resolved: ResolvedTarget,
        gate: ReleaseGateEvaluation,
        events: list[MissionEvent],
    ) -> FrozenReleasePlan | None:
        """Lock the release line; the planner stops rolling from here on."""
        try:
            self._planner.freeze(request)
        except RuntimeError:
            return None
        frozen = FrozenReleasePlan(
            frozen_at_s=request.timestamp_s,
            solution=solution,
            target_source=resolved.source,
        )
        self._frozen = frozen
        self._previous_along_track_m = gate.along_track_remaining_m
        self._state = MissionState.RELEASE_RUN
        assert solution.release_position_enu_m is not None
        events.append(
            MissionEvent(
                MissionEventType.RELEASE_SOLUTION_FROZEN,
                request.timestamp_s,
                (
                    "release point "
                    f"({solution.release_position_enu_m[0]:.2f}, "
                    f"{solution.release_position_enu_m[1]:.2f}) m, "
                    f"lead {solution.longitudinal_lead_m:.2f} m, "
                    f"drift {solution.lateral_drift_m:.2f} m, "
                    f"remaining {gate.along_track_remaining_m:.2f} m"
                ),
            )
        )
        return frozen

    def _issue_release(
        self,
        request: PlanningRequest,
        timestamp_s: float,
        events: list[MissionEvent],
    ) -> PayloadReleaseCommand:
        assert self._frozen is not None
        solution = self._frozen.solution
        assert solution.displacement_xy_m is not None
        assert solution.flight_time_s is not None
        assert solution.target_at_impact_enu_m is not None
        position = np.asarray(request.aircraft.position.horizontal_m)
        # Predict from the *actual* release state, not from the frozen ideal
        # point, so the reported landing includes the along/cross error left at
        # the release instant.
        predicted_landing = position + np.asarray(solution.displacement_xy_m)
        miss_m = float(
            np.linalg.norm(
                predicted_landing - np.asarray(solution.target_at_impact_enu_m[:2])
            )
        )
        self._command_counter += 1
        command = PayloadReleaseCommand(
            command_id=f"RLS-{self._attack_cycle}-{self._command_counter:03d}",
            issued_at_s=timestamp_s,
            release_position_enu_m=(
                request.aircraft.position.x_m,
                request.aircraft.position.y_m,
                request.aircraft.position.z_m,
            ),
            target_position_enu_m=solution.target_at_impact_enu_m,
            predicted_landing_xy_m=(
                float(predicted_landing[0]),
                float(predicted_landing[1]),
            ),
            predicted_flight_time_s=solution.flight_time_s,
        )
        self._payload_command = command
        self._state = MissionState.RELEASE_COMMAND_SENT
        events.append(
            MissionEvent(
                MissionEventType.RELEASE_COMMAND_ISSUED,
                timestamp_s,
                f"{command.command_id}; predicted miss {miss_m:.2f} m",
            )
        )
        return command

    def _restart_or_abort(
        self,
        timestamp_s: float,
        reason: str,
        tick: MissionTick,
        request: PlanningRequest,
        resolved: ResolvedTarget,
        events: list[MissionEvent],
    ) -> MissionOutput:
        """Re-attack while attack cycles remain, otherwise abort."""
        if self._attack_cycle >= self.config.max_attack_cycles:
            return self._abort(
                timestamp_s, f"{reason}; attack cycles exhausted", events
            )
        self._planner.reset()
        self._frozen = None
        self._previous_along_track_m = None
        self._payload_command = None
        self._planning_target = None
        self._state = MissionState.DUBINS_APPROACH
        events.append(
            MissionEvent(
                MissionEventType.REATTACK_STARTED,
                timestamp_s,
                f"{reason}; starting attack run {self._attack_cycle + 1}",
            )
        )
        planning_update = self._planner.update(
            self._planning_request(tick.navigation, resolved)
        )
        return self._approach_output(
            tick, request, resolved, planning_update, events
        )

    def _abort(
        self, timestamp_s: float, reason: str, events: list[MissionEvent]
    ) -> MissionOutput:
        self._state = MissionState.ABORTED
        events.append(
            MissionEvent(MissionEventType.ABORTED, timestamp_s, reason)
        )
        return MissionOutput(
            state=self._state,
            frozen_release_plan=self._frozen,
            payload_command=self._payload_command,
            blockers=("MISSION_ABORTED",),
            events=tuple(events),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_time(self, timestamp_s: float) -> float:
        timestamp = _finite(timestamp_s, name="timestamp_s")
        if self._last_timestamp_s is not None and timestamp < self._last_timestamp_s:
            raise ValueError("mission timestamps must be non-decreasing")
        self._last_timestamp_s = timestamp
        return timestamp

    def _planning_request(
        self, request: PlanningRequest, resolved: ResolvedTarget
    ) -> PlanningRequest:
        """Give the planner a dead-banded target; terminal logic keeps the raw one."""
        if not self.config.vision_updates_approach_plan:
            return request
        held = self._planning_target
        if held is None or math.dist(
            (held.x_m, held.y_m, held.z_m),
            (
                resolved.position.x_m,
                resolved.position.y_m,
                resolved.position.z_m,
            ),
        ) > self.config.planning_target_update_threshold_m:
            held = resolved.position
            self._planning_target = held
        if held == request.target.position:
            return request
        return replace(request, target=TargetPoint(held))

    def _attack_direction_xy(
        self, request: PlanningRequest
    ) -> tuple[float, float] | None:
        """Solve the release along the aircraft's own ground track.

        The payload inherits the aircraft's ground velocity, and the release
        service builds its ``DropInput`` as ``ground_speed * direction``, so
        this is the only direction for which the ballistic solution needs no
        assumption about future manoeuvring.

        The wind-aligned approach axis is deliberately *not* used here. It is a
        commanded line, and PN acquires a point rather than a line: terminal
        guidance converges the aircraft onto the release point while its
        heading settles on the line of sight, which is offset from the axis by
        however much the entry geometry was off. Gating a release on axis
        alignment therefore stalls at a residual heading error that PN has no
        mechanism to remove, and no release is ever authorised. Against the
        ground track the gate's own quantities become exactly the decision
        variables: ``along_track_remaining_m`` is time-to-release and
        ``cross_track_error_m`` is the lateral miss a release right now would
        produce.
        """
        east, north, _ = request.ground_velocity_enu_mps
        if math.hypot(east, north) >= _GROUND_TRACK_EPSILON_MPS:
            return east, north
        heading = request.aircraft.resolved_heading_rad
        return math.cos(heading), math.sin(heading)

    def _solve_release(
        self, request: PlanningRequest, resolved: ResolvedTarget
    ) -> ReleaseSolution | None:
        direction = self._attack_direction_xy(request)
        if direction is None:
            return None
        return self.release_solver.solve(request, direction, resolved)

    def _aimpoint_xy_m(
        self,
        request: PlanningRequest,
        resolved: ResolvedTarget,
        solution: ReleaseSolution,
    ) -> tuple[float, float]:
        """Shift the aimpoint against the predicted lateral drift.

        PN owns the lateral channel and the frozen release point owns the
        longitudinal one. Homing on the target itself would leave exactly the
        crosswind drift as a lateral miss, so PN is given the target displaced
        by ``-lateral_drift`` along the release line's left normal. That point
        lies on the release line, so the freeze cross-track check stays
        meaningful.
        """
        if solution.target_at_impact_enu_m is None or solution.lateral_drift_m is None:
            return resolved.position.horizontal_m
        direction = np.asarray(solution.attack_direction_xy)
        left = np.array([-direction[1], direction[0]])
        aim = np.asarray(solution.target_at_impact_enu_m[:2]) - (
            solution.lateral_drift_m * left
        )
        return float(aim[0]), float(aim[1])

    def _pn_command(
        self,
        request: PlanningRequest,
        resolved: ResolvedTarget,
        aimpoint_xy_m: tuple[float, float],
    ) -> LateralGuidanceCommand | None:
        speed = request.horizontal_ground_speed_mps
        if speed < self.config.lateral.min_speed_mps:
            return None
        pn = self._pn.command(
            position_m=request.aircraft.position.horizontal_m,
            heading_rad=request.aircraft.resolved_heading_rad,
            target_m=aimpoint_xy_m,
            speed_mps=speed,
            target_velocity_mps=resolved.velocity_enu_mps[:2],
            own_velocity_mps=request.ground_velocity_enu_mps[:2],
        )
        return pn_lateral_command(
            pn,
            issued_at_s=request.timestamp_s,
            aimpoint_xy_m=aimpoint_xy_m,
            target_source=resolved.source,
        )

    def _straight_run_command(
        self,
        request: PlanningRequest,
        resolved: ResolvedTarget,
        solution: ReleaseSolution,
    ) -> LateralGuidanceCommand | None:
        speed = request.horizontal_ground_speed_mps
        if speed < self.config.lateral.min_speed_mps:
            return None
        assert solution.release_position_enu_m is not None
        return self._straight_run.command(
            issued_at_s=request.timestamp_s,
            position_xy_m=request.aircraft.position.horizontal_m,
            heading_rad=request.aircraft.resolved_heading_rad,
            speed_mps=speed,
            line_origin_xy_m=solution.release_position_enu_m[:2],
            direction_xy=solution.attack_direction_xy,
            aimpoint_xy_m=self._aimpoint_xy_m(request, resolved, solution),
            target_source=resolved.source,
        )

    def _readiness_blockers(
        self, tick: MissionTick, resolved: ResolvedTarget
    ) -> tuple[str, ...]:
        blockers: list[str] = []
        if not tick.payload_armed:
            blockers.append("PAYLOAD_NOT_ARMED")
        if not tick.release_authorized:
            blockers.append("RELEASE_NOT_AUTHORIZED")
        blockers.extend(resolved.vision_rejection_reasons)
        return tuple(blockers)

    def _merge_blockers(
        self,
        tick: MissionTick,
        resolved: ResolvedTarget,
        gate: ReleaseGateEvaluation,
    ) -> tuple[str, ...]:
        merged = [*gate.blockers, *resolved.vision_rejection_reasons]
        if not tick.payload_armed and "PAYLOAD_NOT_ARMED" not in merged:
            merged.append("PAYLOAD_NOT_ARMED")
        return tuple(dict.fromkeys(merged))


def replace_gate_blockers(
    gate: ReleaseGateEvaluation, extra: tuple[str, ...]
) -> ReleaseGateEvaluation:
    """Return the evaluation marked ineligible with additional blockers."""
    return ReleaseGateEvaluation(
        eligible=False,
        along_track_remaining_m=gate.along_track_remaining_m,
        cross_track_error_m=gate.cross_track_error_m,
        heading_error_rad=gate.heading_error_rad,
        crossed_release_plane=gate.crossed_release_plane,
        missed_release_window=gate.missed_release_window,
        blockers=tuple(dict.fromkeys((*gate.blockers, *extra))),
    )


def _overshot(gate: ReleaseGateEvaluation, limit_m: float) -> bool:
    along = gate.along_track_remaining_m
    return math.isfinite(along) and along < -limit_m


__all__ = [
    "MissionConfig",
    "StrikeMissionExecutor",
    "TERMINAL_STATES",
]
