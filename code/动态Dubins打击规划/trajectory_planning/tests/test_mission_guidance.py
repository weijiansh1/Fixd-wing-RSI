import math
import unittest

from trajectory_planning import PNConfig, ProportionalNavigation

from trajectory_planning import (
    GuidanceMode,
    LateralControlConfig,
    StraightRunController,
    TargetSource,
    angle_error,
    pn_lateral_command,
    wrap_angle,
)


class AngleHelperTest(unittest.TestCase):
    def test_wrap_angle_maps_into_a_single_turn(self) -> None:
        self.assertAlmostEqual(wrap_angle(3.0 * math.pi), -math.pi)
        self.assertAlmostEqual(wrap_angle(0.5), 0.5)

    def test_angle_error_takes_the_short_way_round(self) -> None:
        self.assertAlmostEqual(
            angle_error(math.radians(-179.0), math.radians(179.0)),
            math.radians(2.0),
        )


class StraightRunControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = LateralControlConfig(
            min_turn_radius_m=40.0,
            cross_track_gain_1ps=0.35,
            max_intercept_angle_rad=math.radians(35.0),
            heading_gain_1ps=1.2,
        )
        self.controller = StraightRunController(self.config)

    def command(self, position_xy_m, heading_rad):
        return self.controller.command(
            issued_at_s=1.0,
            position_xy_m=position_xy_m,
            heading_rad=heading_rad,
            speed_mps=14.0,
            line_origin_xy_m=(50.0, 0.0),
            direction_xy=(1.0, 0.0),
            aimpoint_xy_m=(50.0, 0.0),
            target_source=TargetSource.NOMINAL,
        )

    def test_on_the_line_and_aligned_commands_nothing(self) -> None:
        command = self.command((0.0, 0.0), 0.0)
        self.assertIs(command.mode, GuidanceMode.STRAIGHT_RELEASE_RUN)
        self.assertAlmostEqual(command.desired_heading_rad, 0.0)
        self.assertAlmostEqual(command.heading_rate_rps, 0.0)
        self.assertAlmostEqual(command.normal_acceleration_mps2, 0.0)

    def test_left_of_the_line_turns_right(self) -> None:
        command = self.command((0.0, 5.0), 0.0)
        self.assertLess(command.desired_heading_rad, 0.0)
        self.assertLess(command.heading_rate_rps, 0.0)

    def test_right_of_the_line_turns_left(self) -> None:
        command = self.command((0.0, -5.0), 0.0)
        self.assertGreater(command.desired_heading_rad, 0.0)
        self.assertGreater(command.heading_rate_rps, 0.0)

    def test_intercept_angle_is_bounded(self) -> None:
        command = self.command((0.0, 500.0), 0.0)
        self.assertAlmostEqual(
            command.desired_heading_rad, -self.config.max_intercept_angle_rad
        )

    def test_heading_rate_respects_the_minimum_turn_radius(self) -> None:
        command = self.command((0.0, 500.0), math.pi)
        limit = 14.0 / self.config.min_turn_radius_m
        self.assertLessEqual(abs(command.heading_rate_rps), limit + 1e-12)
        self.assertAlmostEqual(
            command.normal_acceleration_mps2, 14.0 * command.heading_rate_rps
        )

    def test_cross_track_sign_is_positive_to_the_left(self) -> None:
        self.assertAlmostEqual(
            self.controller.cross_track_m((0.0, 5.0), (50.0, 0.0), (1.0, 0.0)), 5.0
        )
        self.assertAlmostEqual(
            self.controller.cross_track_m((0.0, 5.0), (0.0, 0.0), (0.0, 1.0)), 0.0
        )

    def test_rejects_a_stopped_aircraft(self) -> None:
        with self.assertRaises(ValueError):
            self.controller.command(
                issued_at_s=0.0,
                position_xy_m=(0.0, 0.0),
                heading_rad=0.0,
                speed_mps=0.0,
                line_origin_xy_m=(50.0, 0.0),
                direction_xy=(1.0, 0.0),
                aimpoint_xy_m=(50.0, 0.0),
                target_source=TargetSource.NOMINAL,
            )

    def test_rejects_a_degenerate_direction(self) -> None:
        with self.assertRaises(ValueError):
            self.controller.command(
                issued_at_s=0.0,
                position_xy_m=(0.0, 0.0),
                heading_rad=0.0,
                speed_mps=14.0,
                line_origin_xy_m=(50.0, 0.0),
                direction_xy=(0.0, 0.0),
                aimpoint_xy_m=(50.0, 0.0),
                target_source=TargetSource.NOMINAL,
            )


class PNLateralCommandTest(unittest.TestCase):
    def test_pn_solution_is_carried_through_unchanged(self) -> None:
        pn = ProportionalNavigation(
            PNConfig(navigation_constant=4.0, min_turn_radius_m=40.0)
        ).command(
            position_m=(0.0, 0.0),
            heading_rad=0.0,
            target_m=(50.0, 10.0),
            speed_mps=14.0,
        )
        command = pn_lateral_command(
            pn,
            issued_at_s=2.0,
            aimpoint_xy_m=(50.0, 10.0),
            target_source=TargetSource.VISION,
        )
        self.assertIs(command.mode, GuidanceMode.PN_CORRECTION)
        self.assertIs(command.target_source, TargetSource.VISION)
        self.assertEqual(command.issued_at_s, 2.0)
        self.assertEqual(
            command.normal_acceleration_mps2, pn.normal_acceleration_mps2
        )
        self.assertEqual(command.heading_rate_rps, pn.heading_rate_rps)
        self.assertAlmostEqual(
            command.desired_heading_rad, pn.line_of_sight_angle_rad
        )
        self.assertEqual(command.aimpoint_xy_m, (50.0, 10.0))

    def test_rejects_a_foreign_command_type(self) -> None:
        with self.assertRaises(TypeError):
            pn_lateral_command(
                object(),
                issued_at_s=0.0,
                aimpoint_xy_m=(0.0, 0.0),
                target_source=TargetSource.NOMINAL,
            )


if __name__ == "__main__":
    unittest.main()
