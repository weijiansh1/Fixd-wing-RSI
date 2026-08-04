"""Closed-loop integration run for the strike mission executor.

The executor is the unit under test here; everything else is a stand-in for a
subsystem it talks to:

* a constant-ground-speed point-mass aircraft plus a lookahead path follower
  stands in for the flight controller,
* a noisy, biased ENU track stands in for the vision geolocator,
* a payload interface that acknowledges one tick after the command,
* the lead provider, evaluated once at the true release state, stands in for
  the real drop.

Truth and guidance share one lead provider on purpose. The miss distance this
run reports is therefore attributable entirely to *this* package: release-point
geometry and release timing. Ballistic accuracy belongs to the provider and is
validated in the bomb package.

By default the run uses the uncalibrated ``VacuumLeadProvider`` so the package
is self-contained. If ``bomb_drop_simulation`` is installed it is used instead
and the reported miss becomes the full-fidelity number.

Wind enters the payload trajectory only; the aircraft holds ground speed. The
run prints a mission timeline with no plotting, so it is usable in a container
without Chinese fonts installed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math

import numpy as np

from .contracts import (
    MissionEvent,
    MissionState,
    MissionTick,
    PlanningRequest,
    PositionENU,
    VelocityReference,
    VisionTargetObservation,
)
from .dubins import SampledPath
from .guidance import PNConfig, angle_error, wrap_angle
from .mission import MissionConfig, StrikeMissionExecutor
from .planner import DynamicDubinsConfig
from .release_point import (
    ReleaseCondition,
    ReleaseLead,
    ReleasePointSolver,
    VacuumLeadProvider,
)


def default_lead_provider():
    """Prefer the calibrated bomb package; fall back to the vacuum placeholder."""
    try:
        from bomb_drop_simulation import LeadModel
    except ImportError:
        return VacuumLeadProvider()
    return LeadModel.from_fit_summary()


DEFAULT_TARGET_XY_M = (50.0, 50.0)
DEFAULT_START_XY_M = (0.0, 0.0)


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """One deterministic engagement scenario."""

    dt_s: float = 0.05
    duration_s: float = 120.0
    ground_speed_mps: float = 14.0
    release_altitude_m: float = 30.0
    min_turn_radius_m: float = 40.0
    attack_axis_distance_m: float = 110.0
    replan_interval_s: float = 2.0
    lookahead_m: float = 20.0
    start_xy_m: tuple[float, float] = DEFAULT_START_XY_M
    start_heading_rad: float = math.pi / 2.0
    target_xy_m: tuple[float, float] = DEFAULT_TARGET_XY_M
    target_altitude_m: float = 0.0
    wind_speed_mps: float = 2.0
    wind_speed_amplitude_mps: float = 0.6
    wind_direction_deg: float = 120.0
    wind_direction_amplitude_deg: float = 5.0
    vision_range_m: float = 120.0
    vision_bias_xy_m: tuple[float, float] = (1.5, -1.0)
    vision_noise_m: float = 0.6
    vision_confidence: float = 0.9
    vision_latency_s: float = 0.10
    seed: int = 20260804


@dataclass
class MissionRunResult:
    """Everything a review needs from one run."""

    final_state: MissionState
    events: list[MissionEvent] = field(default_factory=list)
    trajectory_xy_m: list[tuple[float, float]] = field(default_factory=list)
    guidance_modes: list[str] = field(default_factory=list)
    release_position_xy_m: tuple[float, float] | None = None
    release_time_s: float | None = None
    impact_xy_m: tuple[float, float] | None = None
    impact_error_longitudinal_m: float | None = None
    impact_error_lateral_m: float | None = None
    impact_miss_distance_m: float | None = None
    predicted_landing_xy_m: tuple[float, float] | None = None
    flight_time_s: float | None = None
    frozen_lead_longitudinal_m: float | None = None
    frozen_lead_lateral_m: float | None = None
    target_estimate_xy_m: tuple[float, float] | None = None
    target_estimate_error_m: float | None = None
    final_blockers: tuple[str, ...] = ()
    blockers_seen: set[str] = field(default_factory=set)

    @property
    def released(self) -> bool:
        return self.impact_xy_m is not None


def wind_enu_mps(time_s: float, scenario: ScenarioConfig) -> tuple[float, float]:
    """Slowly varying background wind as a world-frame toward vector."""
    speed = scenario.wind_speed_mps + scenario.wind_speed_amplitude_mps * math.sin(
        0.035 * time_s
    )
    direction = math.radians(
        scenario.wind_direction_deg
        + scenario.wind_direction_amplitude_deg * math.sin(0.020 * time_s)
    )
    return speed * math.cos(direction), speed * math.sin(direction)


def follow_path(
    sampled_path: SampledPath,
    position_xy_m: np.ndarray,
    speed_mps: float,
    lookahead_m: float,
    *,
    cross_track_gain_1ps: float = 0.35,
    max_intercept_angle_rad: float = math.radians(45.0),
) -> float:
    """Heading setpoint that tracks a sampled Dubins trajectory.

    The path carries a heading per sample, and this law follows that heading
    profile with a bounded cross-track intercept on top. Plain pure pursuit
    toward a point on the path is not enough here: the rolling planner
    re-anchors every new path to the current aircraft pose, so cross-track
    error is zero by construction and only the path's own curvature tells the
    aircraft how hard to turn. Ignoring ``headings_rad`` makes the aircraft
    settle on a circle far wider than the planned one.
    """
    positions = sampled_path.positions_m
    headings = sampled_path.headings_rad
    arc_lengths = sampled_path.arc_lengths_m
    index = int(np.argmin(np.linalg.norm(positions - position_xy_m, axis=1)))

    nearest_heading = float(headings[index])
    left = np.array([-math.sin(nearest_heading), math.cos(nearest_heading)])
    cross_track_m = float(np.dot(position_xy_m - positions[index], left))

    lookahead_index = int(
        np.clip(
            np.searchsorted(arc_lengths, arc_lengths[index] + lookahead_m),
            0,
            len(arc_lengths) - 1,
        )
    )
    intercept = float(
        np.clip(
            math.atan2(cross_track_gain_1ps * cross_track_m, max(speed_mps, 1e-3)),
            -max_intercept_angle_rad,
            max_intercept_angle_rad,
        )
    )
    return wrap_angle(float(headings[lookahead_index]) - intercept)


def _vision_observation(
    time_s: float,
    target_xy_m: tuple[float, float],
    target_altitude_m: float,
    position_xy_m: np.ndarray,
    scenario: ScenarioConfig,
    rng: np.random.Generator,
) -> VisionTargetObservation | None:
    """Emit a delayed, biased, noisy ENU track once the target is in range."""
    if math.dist(position_xy_m, target_xy_m) > scenario.vision_range_m:
        return None
    noise = rng.normal(0.0, scenario.vision_noise_m, size=2)
    return VisionTargetObservation(
        target_position=PositionENU(
            target_xy_m[0] + scenario.vision_bias_xy_m[0] + float(noise[0]),
            target_xy_m[1] + scenario.vision_bias_xy_m[1] + float(noise[1]),
            target_altitude_m,
        ),
        observed_at_s=time_s - scenario.vision_latency_s,
        confidence=scenario.vision_confidence,
        track_id="sim-track-1",
    )


def run_mission(
    scenario: ScenarioConfig | None = None,
    lead_provider=None,
    *,
    use_vision: bool = True,
    payload_armed: bool = True,
    release_authorized: bool = True,
    mission_config: MissionConfig | None = None,
) -> MissionRunResult:
    """Fly one engagement and return the mission outcome."""
    scenario = scenario or ScenarioConfig()
    provider = lead_provider if lead_provider is not None else default_lead_provider()
    config = mission_config or MissionConfig(
        planner=DynamicDubinsConfig(
            min_turn_radius_m=scenario.min_turn_radius_m,
            # The entry point has to sit far enough out that PN can settle
            # cross-track, heading and turn rate inside the freeze window
            # before the release point arrives. 70 m leaves under 3 s of
            # settling once the lead is subtracted, which is not enough.
            attack_axis_distance_m=scenario.attack_axis_distance_m,
            # The planner re-anchors every new path to the current aircraft
            # pose, so a 1 s cadence lets small tracking lag compound into a
            # different Dubins family on each cycle.
            replan_interval_s=scenario.replan_interval_s,
            entry_capture_radius_m=10.0,
            max_replan_length_increase_m=45.0,
        ),
        pn=PNConfig(
            navigation_constant=4.0,
            min_turn_radius_m=scenario.min_turn_radius_m,
        ),
    )
    executor = StrikeMissionExecutor(ReleasePointSolver(provider), config)
    rng = np.random.default_rng(scenario.seed)

    position = np.array(scenario.start_xy_m, dtype=float)
    heading = float(scenario.start_heading_rad)
    time_s = 0.0
    payload_released = False
    pending_release = False
    result = MissionRunResult(final_state=MissionState.IDLE)

    heading_rate_limit = scenario.ground_speed_mps / scenario.min_turn_radius_m
    steps = int(round(scenario.duration_s / scenario.dt_s))

    for _ in range(steps):
        wind = wind_enu_mps(time_s, scenario)
        request = PlanningRequest.from_enu_components(
            x_m=float(position[0]),
            y_m=float(position[1]),
            z_m=scenario.release_altitude_m + scenario.target_altitude_m,
            u_mps=scenario.ground_speed_mps * math.cos(heading),
            v_mps=scenario.ground_speed_mps * math.sin(heading),
            w_mps=0.0,
            heading_rad=heading,
            wind_x_mps=wind[0],
            wind_y_mps=wind[1],
            wind_z_mps=0.0,
            target_x_m=scenario.target_xy_m[0],
            target_y_m=scenario.target_xy_m[1],
            target_z_m=scenario.target_altitude_m,
            timestamp_s=time_s,
            velocity_reference=VelocityReference.GROUND,
        )
        observation = (
            _vision_observation(
                time_s,
                scenario.target_xy_m,
                scenario.target_altitude_m,
                position,
                scenario,
                rng,
            )
            if use_vision
            else None
        )
        tick = MissionTick(
            navigation=request,
            vision=observation,
            payload_armed=payload_armed,
            release_authorized=release_authorized,
            payload_released=payload_released,
        )
        output = executor.step(tick)
        result.events.extend(output.events)
        result.final_state = output.state
        result.final_blockers = output.blockers
        result.blockers_seen.update(output.blockers)

        # Payload interface: acknowledge one tick after the one-shot command,
        # and evaluate the true drop at the state the command was issued in.
        if output.payload_command is not None and not pending_release:
            pending_release = True
            result.release_position_xy_m = (float(position[0]), float(position[1]))
            result.release_time_s = time_s
            result.predicted_landing_xy_m = output.payload_command.predicted_landing_xy_m
            true_direction = (math.cos(heading), math.sin(heading))
            true_lead = provider.lead(
                ReleaseCondition(
                    height_m=scenario.release_altitude_m,
                    ground_speed_mps=scenario.ground_speed_mps,
                    direction_xy=true_direction,
                    wind_xy_mps=wind,
                    vertical_speed_mps=0.0,
                )
            )
            if not math.isfinite(true_lead.flight_time_s):
                raise RuntimeError(f"lead provider failed at release: {true_lead.reasons}")
            # Re-wrap into this package's own type: the seam guarantees the five
            # field names and nothing else, so a provider's return value must
            # never be relied on for methods.
            impact = position + np.asarray(
                ReleaseLead(
                    longitudinal_m=float(true_lead.longitudinal_m),
                    lateral_m=float(true_lead.lateral_m),
                    flight_time_s=float(true_lead.flight_time_s),
                ).displacement_xy_m(true_direction)
            )
            direction = np.asarray(
                output.frozen_release_plan.solution.attack_direction_xy
            )
            left = np.array([-direction[1], direction[0]])
            error = impact - np.asarray(scenario.target_xy_m)
            result.impact_xy_m = (float(impact[0]), float(impact[1]))
            result.impact_error_longitudinal_m = float(np.dot(error, direction))
            result.impact_error_lateral_m = float(np.dot(error, left))
            result.impact_miss_distance_m = float(np.linalg.norm(error))
            result.flight_time_s = true_lead.flight_time_s
            frozen_solution = output.frozen_release_plan.solution
            result.frozen_lead_longitudinal_m = frozen_solution.longitudinal_lead_m
            result.frozen_lead_lateral_m = frozen_solution.lateral_drift_m
            # The mission aims at the target it was given. Any bias in that
            # estimate shows up one-for-one in the miss distance, so it is
            # reported separately from the guidance error.
            estimate = output.frozen_release_plan.solution.target_now
            result.target_estimate_xy_m = (estimate.x_m, estimate.y_m)
            result.target_estimate_error_m = float(
                math.dist(estimate.horizontal_m, scenario.target_xy_m)
            )
        elif pending_release:
            payload_released = True

        # Flight controller stand-in.
        mode = output.state.value
        if output.guidance_command is not None:
            mode = output.guidance_command.mode.value
            heading += float(
                np.clip(
                    output.guidance_command.heading_rate_rps,
                    -heading_rate_limit,
                    heading_rate_limit,
                )
            ) * scenario.dt_s
        elif output.planning_update is not None:
            heading_command = follow_path(
                output.planning_update.plan.sampled_path,
                position,
                scenario.ground_speed_mps,
                scenario.lookahead_m,
            )
            heading += float(
                np.clip(
                    angle_error(heading_command, heading),
                    -heading_rate_limit * scenario.dt_s,
                    heading_rate_limit * scenario.dt_s,
                )
            )
        heading = wrap_angle(heading)

        position = position + scenario.ground_speed_mps * scenario.dt_s * np.array(
            [math.cos(heading), math.sin(heading)]
        )
        result.trajectory_xy_m.append((float(position[0]), float(position[1])))
        result.guidance_modes.append(mode)
        time_s += scenario.dt_s

        if executor.is_terminal and output.guidance_command is None:
            break

    return result


def format_report(result: MissionRunResult) -> str:
    """Render a review-ready text summary of one run."""
    lines = ["=== 任务事件 ==="]
    for event in result.events:
        detail = f"  {event.detail}" if event.detail else ""
        lines.append(f"{event.timestamp_s:7.2f} s  {event.event_type.value}{detail}")

    lines.append("")
    lines.append("=== 结果 ===")
    lines.append(f"终止状态：{result.final_state.value}")
    if result.released:
        assert result.release_position_xy_m is not None
        lines.append(
            "投放点："
            f"({result.release_position_xy_m[0]:.2f}, "
            f"{result.release_position_xy_m[1]:.2f}) m，"
            f"t={result.release_time_s:.2f} s"
        )
        lines.append(
            "预测落点："
            f"({result.predicted_landing_xy_m[0]:.2f}, "
            f"{result.predicted_landing_xy_m[1]:.2f}) m"
        )
        lines.append(
            f"实际落点：({result.impact_xy_m[0]:.2f}, {result.impact_xy_m[1]:.2f}) m，"
            f"弹道飞行时间 {result.flight_time_s:.2f} s"
        )
        lines.append(
            f"纵向误差：{result.impact_error_longitudinal_m:+.2f} m（正=落点偏前）"
        )
        lines.append(
            f"横向误差：{result.impact_error_lateral_m:+.2f} m（正=攻击方向左侧）"
        )
        lines.append(f"脱靶量：{result.impact_miss_distance_m:.2f} m")
        if result.target_estimate_error_m is not None:
            lines.append(
                "其中目标估计偏差："
                f"{result.target_estimate_error_m:.2f} m"
                "（制导瞄准的是估计目标，该偏差直接计入脱靶量）"
            )
    else:
        lines.append("未投放")
        if result.final_blockers:
            lines.append("阻塞原因：" + "、".join(result.final_blockers))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vacuum-lead",
        action="store_true",
        help="force the built-in uncalibrated vacuum lead, ignoring any bomb package",
    )
    parser.add_argument(
        "--no-vision",
        action="store_true",
        help="run on the nominal target only, without a visual track",
    )
    defaults = ScenarioConfig()
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--wind-speed", type=float, default=defaults.wind_speed_mps)
    parser.add_argument(
        "--ground-speed", type=float, default=defaults.ground_speed_mps
    )
    arguments = parser.parse_args()

    scenario = ScenarioConfig(
        seed=arguments.seed,
        wind_speed_mps=arguments.wind_speed,
        ground_speed_mps=arguments.ground_speed,
    )
    provider = (
        VacuumLeadProvider() if arguments.vacuum_lead else default_lead_provider()
    )
    print(f"提前量提供方：{type(provider).__name__}")
    if isinstance(provider, VacuumLeadProvider):
        print("⚠ 未标定的真空弹道，仅用于演示；真实投放必须接入标定弹道模型。")
    print()
    result = run_mission(scenario, provider, use_vision=not arguments.no_vision)
    print(format_report(result))


if __name__ == "__main__":
    main()
