import math
import unittest

from trajectory_planning import (
    ConstantLeadProvider,
    DynamicDubinsConfig,
    GuidanceMode,
    MissionConfig,
    MissionEventType,
    MissionState,
    MissionTick,
    PNConfig,
    StrikeMissionExecutor,
    TargetSource,
    VacuumLeadProvider,
)

try:  # ``discover -s tests`` imports these as top-level modules.
    from .mission_support import TARGET_XY_M, observation_at, request_at
except ImportError:  # pragma: no cover - depends on the discovery root
    from mission_support import TARGET_XY_M, observation_at, request_at


def terminal_config(**overrides) -> MissionConfig:
    """Enter PN on the first tick so the terminal logic can be tested directly."""
    settings = {
        "planner": DynamicDubinsConfig(
            min_turn_radius_m=40.0,
            attack_axis_distance_m=70.0,
            replan_interval_s=1.0,
            entry_capture_radius_m=10.0,
            pn_switch_radius_m=500.0,
        ),
        "pn": PNConfig(navigation_constant=4.0, min_turn_radius_m=40.0),
    }
    settings.update(overrides)
    return MissionConfig(**settings)


def approach_config(**overrides) -> MissionConfig:
    settings = {
        "planner": DynamicDubinsConfig(
            min_turn_radius_m=40.0,
            attack_axis_distance_m=70.0,
            replan_interval_s=1.0,
            entry_capture_radius_m=10.0,
        ),
        "pn": PNConfig(navigation_constant=4.0, min_turn_radius_m=40.0),
    }
    settings.update(overrides)
    return MissionConfig(**settings)


def tick_at(timestamp_s, **kwargs):
    request_kwargs = {
        key: kwargs.pop(key)
        for key in ("x_m", "y_m", "z_m", "heading_rad", "speed_mps", "wind_xy_mps")
        if key in kwargs
    }
    defaults = {"payload_armed": True, "release_authorized": True}
    defaults.update(kwargs)
    return MissionTick(navigation=request_at(timestamp_s, **request_kwargs), **defaults)


class MissionConfigTest(unittest.TestCase):
    def test_rejects_a_zero_attack_budget(self) -> None:
        with self.assertRaises(ValueError):
            MissionConfig(max_attack_cycles=0)

    def test_rejects_a_non_positive_ack_timeout(self) -> None:
        with self.assertRaises(ValueError):
            MissionConfig(release_ack_timeout_s=0.0)


class ApproachPhaseTest(unittest.TestCase):
    """Start far from a wind-derived entry point so the approach really runs.

    With calm wind the approach axes are built from the line of sight, which
    puts the tailwind entry point right on top of the aircraft and switches
    straight to PN; a real wind keeps the two phases separate.
    """

    def setUp(self) -> None:
        self.executor = StrikeMissionExecutor.from_lead_provider(VacuumLeadProvider(), approach_config())

    def approach_tick(self, timestamp_s, **kwargs):
        return tick_at(
            timestamp_s,
            x_m=0.0,
            y_m=0.0,
            heading_rad=math.pi / 2,
            wind_xy_mps=(2.0, 0.0),
            **kwargs,
        )

    def test_first_tick_starts_the_mission_and_plans(self) -> None:
        output = self.executor.step(self.approach_tick(0.0))
        self.assertIs(output.state, MissionState.DUBINS_APPROACH)
        self.assertEqual(
            [event.event_type for event in output.events], [MissionEventType.STARTED]
        )
        self.assertIsNotNone(output.planning_update)
        self.assertGreater(len(output.planning_update.plan.positions_enu_m), 1)

    def test_approach_hands_over_a_trajectory_and_no_lateral_command(self) -> None:
        output = self.executor.step(self.approach_tick(0.0))
        self.assertIsNone(output.guidance_command)
        self.assertIn("NOT_IN_TERMINAL_PHASE", output.blockers)

    def test_vision_does_not_move_the_planner_target_by_default(self) -> None:
        far = observation_at(0.0, x_m=TARGET_XY_M[0] + 20.0, y_m=TARGET_XY_M[1])
        output = self.executor.step(
            MissionTick(
                navigation=request_at(
                    0.0,
                    x_m=0.0,
                    y_m=0.0,
                    heading_rad=math.pi / 2,
                    wind_xy_mps=(2.0, 0.0),
                ),
                vision=far,
                payload_armed=True,
                release_authorized=True,
            )
        )
        self.assertIs(output.resolved_target.source, TargetSource.VISION)
        self.assertEqual(
            output.planning_update.plan.target_position_m, TARGET_XY_M
        )

    def test_vision_can_be_allowed_to_drive_the_plan(self) -> None:
        executor = StrikeMissionExecutor.from_lead_provider(
            VacuumLeadProvider(),
            approach_config(
                vision_updates_approach_plan=True,
                planning_target_update_threshold_m=1.0,
            ),
        )
        far = observation_at(0.0, x_m=TARGET_XY_M[0] + 20.0, y_m=TARGET_XY_M[1])
        output = executor.step(
            MissionTick(
                navigation=request_at(
                    0.0,
                    x_m=0.0,
                    y_m=0.0,
                    heading_rad=math.pi / 2,
                    wind_xy_mps=(2.0, 0.0),
                ),
                vision=far,
                payload_armed=True,
                release_authorized=True,
            )
        )
        self.assertAlmostEqual(
            output.planning_update.plan.target_position_m[0], TARGET_XY_M[0] + 20.0
        )

    def test_timestamps_must_not_go_backwards(self) -> None:
        self.executor.step(self.approach_tick(1.0))
        with self.assertRaises(ValueError):
            self.executor.step(self.approach_tick(0.5))

    def test_rejects_a_foreign_tick_type(self) -> None:
        with self.assertRaises(TypeError):
            self.executor.step(object())


class TerminalPhaseTest(unittest.TestCase):
    """Fly an eastbound run-in at y=50 straight through the target."""

    def setUp(self) -> None:
        self.executor = StrikeMissionExecutor.from_lead_provider(VacuumLeadProvider(), terminal_config())

    def run_in(self, timestamp_s, x_m, **kwargs):
        return self.executor.step(
            tick_at(timestamp_s, x_m=x_m, y_m=50.0, heading_rad=0.0, **kwargs)
        )

    def test_pn_starts_and_commands_a_lateral_correction(self) -> None:
        output = self.run_in(0.0, -100.0)
        self.assertIs(output.state, MissionState.PN_ATTACK)
        self.assertIn(
            MissionEventType.PN_STARTED,
            [event.event_type for event in output.events],
        )
        self.assertIsNotNone(output.guidance_command)
        self.assertIs(output.guidance_command.mode, GuidanceMode.PN_CORRECTION)
        self.assertEqual(self.executor.attack_cycle, 1)

    def test_aligned_run_in_freezes_the_release_solution(self) -> None:
        output = self.run_in(0.0, 0.0)
        self.assertIs(output.state, MissionState.RELEASE_RUN)
        self.assertIsNotNone(output.frozen_release_plan)
        self.assertIs(
            output.guidance_command.mode, GuidanceMode.STRAIGHT_RELEASE_RUN
        )
        self.assertIn(
            MissionEventType.RELEASE_SOLUTION_FROZEN,
            [event.event_type for event in output.events],
        )

    def test_release_point_is_reached_and_the_payload_is_commanded(self) -> None:
        frozen = self.run_in(0.0, 0.0)
        release_x_m = frozen.frozen_release_plan.solution.release_position_enu_m[0]
        output = self.run_in(1.0, release_x_m)
        self.assertIs(output.state, MissionState.RELEASE_COMMAND_SENT)
        self.assertIsNotNone(output.payload_command)
        self.assertAlmostEqual(
            output.payload_command.release_position_enu_m[0], release_x_m
        )
        self.assertGreater(output.payload_command.predicted_flight_time_s, 0.0)

    def test_acknowledgement_completes_the_mission(self) -> None:
        frozen = self.run_in(0.0, 0.0)
        release_x_m = frozen.frozen_release_plan.solution.release_position_enu_m[0]
        self.run_in(1.0, release_x_m)
        output = self.run_in(1.1, release_x_m + 1.4, payload_released=True)
        self.assertIs(output.state, MissionState.RELEASED)
        self.assertIn(
            MissionEventType.RELEASE_CONFIRMED,
            [event.event_type for event in output.events],
        )
        self.assertTrue(self.executor.is_terminal)

    def test_a_missing_acknowledgement_aborts(self) -> None:
        frozen = self.run_in(0.0, 0.0)
        release_x_m = frozen.frozen_release_plan.solution.release_position_enu_m[0]
        self.run_in(1.0, release_x_m)
        waiting = self.run_in(1.5, release_x_m + 7.0)
        self.assertIs(waiting.state, MissionState.RELEASE_COMMAND_SENT)
        self.assertIn("AWAITING_RELEASE_ACK", waiting.blockers)
        output = self.run_in(2.5, release_x_m + 21.0)
        self.assertIs(output.state, MissionState.ABORTED)
        self.assertIn(
            MissionEventType.ABORTED,
            [event.event_type for event in output.events],
        )

    def test_unarmed_payload_blocks_the_freeze(self) -> None:
        output = self.run_in(0.0, 0.0, payload_armed=False)
        self.assertIs(output.state, MissionState.PN_ATTACK)
        self.assertIn("PAYLOAD_NOT_ARMED", output.blockers)
        self.assertIsNone(output.frozen_release_plan)

    def test_unauthorized_release_blocks_the_freeze(self) -> None:
        output = self.run_in(0.0, 0.0, release_authorized=False)
        self.assertIs(output.state, MissionState.PN_ATTACK)
        self.assertIn("RELEASE_NOT_AUTHORIZED", output.blockers)

    def test_an_invalid_lead_blocks_the_freeze_with_its_own_reasons(self) -> None:
        """The calibration envelope lives behind the seam; blockers propagate."""
        executor = StrikeMissionExecutor.from_lead_provider(
            ConstantLeadProvider(
                longitudinal_m=30.0,
                flight_time_s=2.5,
                valid=False,
                reasons=("HEIGHT_OUTSIDE_MODEL_ENVELOPE",),
            ),
            terminal_config(),
        )
        output = executor.step(tick_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0))
        self.assertIs(output.state, MissionState.PN_ATTACK)
        self.assertIn("HEIGHT_OUTSIDE_MODEL_ENVELOPE", output.blockers)
        self.assertIsNone(output.frozen_release_plan)

    def test_a_release_below_the_target_is_rejected(self) -> None:
        output = self.executor.step(
            tick_at(0.0, x_m=0.0, y_m=50.0, z_m=-5.0, heading_rad=0.0)
        )
        self.assertIn("AIRCRAFT_NOT_ABOVE_TARGET", output.blockers)
        self.assertIsNone(output.frozen_release_plan)

    def test_a_hard_turn_blocks_the_freeze(self) -> None:
        """A lateral lead offsets the aimpoint, so PN is still correcting.

        Everything else about this run-in is inside tolerance, so the only
        difference between the two executors is the turn-rate limit itself.
        """
        turning = ConstantLeadProvider(
            longitudinal_m=30.0, lateral_m=2.0, flight_time_s=2.5
        )
        blocked = StrikeMissionExecutor.from_lead_provider(
            turning, terminal_config(freeze_max_heading_rate_rps=1e-6)
        ).step(tick_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0))
        self.assertIs(blocked.state, MissionState.PN_ATTACK)
        self.assertIn("TURN_RATE_TOO_HIGH_TO_FREEZE", blocked.blockers)
        self.assertNotEqual(blocked.guidance_command.heading_rate_rps, 0.0)

        allowed = StrikeMissionExecutor.from_lead_provider(
            turning, terminal_config()
        ).step(tick_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0))
        self.assertIs(allowed.state, MissionState.RELEASE_RUN)

    def test_overshooting_the_release_point_starts_a_new_attack_run(self) -> None:
        self.run_in(0.0, -100.0)
        output = self.run_in(1.0, 200.0)
        self.assertIs(output.state, MissionState.DUBINS_APPROACH)
        self.assertIn(
            MissionEventType.REATTACK_STARTED,
            [event.event_type for event in output.events],
        )
        self.assertIsNotNone(output.planning_update)

    def test_the_attack_budget_is_finite(self) -> None:
        executor = StrikeMissionExecutor.from_lead_provider(
            VacuumLeadProvider(), terminal_config(max_attack_cycles=1)
        )
        executor.step(tick_at(0.0, x_m=-100.0, y_m=50.0, heading_rad=0.0))
        output = executor.step(tick_at(1.0, x_m=200.0, y_m=50.0, heading_rad=0.0))
        self.assertIs(output.state, MissionState.ABORTED)

    def test_abort_request_is_honoured_immediately(self) -> None:
        self.run_in(0.0, -100.0)
        output = self.run_in(1.0, -80.0, abort_requested=True)
        self.assertIs(output.state, MissionState.ABORTED)
        self.assertIsNone(output.guidance_command)
        self.assertEqual(output.blockers, ("MISSION_ABORTED",))
        follow_up = self.run_in(2.0, -60.0)
        self.assertIs(follow_up.state, MissionState.ABORTED)

    def test_reset_returns_the_executor_to_idle(self) -> None:
        self.run_in(0.0, 0.0)
        self.executor.reset()
        self.assertIs(self.executor.state, MissionState.IDLE)
        self.assertIsNone(self.executor.frozen_release_plan)
        self.assertEqual(self.executor.attack_cycle, 0)
        output = self.run_in(0.0, -100.0)
        self.assertIs(output.state, MissionState.PN_ATTACK)


if __name__ == "__main__":
    unittest.main()
