"""接缝测试：提前量 → 释放点的几何换算，以及冻结/投放门控。"""

import math
import unittest

from trajectory_planning import (
    ConstantLeadProvider,
    PositionENU,
    ReleaseCondition,
    ReleaseGate,
    ReleaseGateConfig,
    ReleaseLead,
    ReleaseLeadProvider,
    ReleasePointSolver,
    ReleaseSolutionStatus,
    ResolvedTarget,
    TargetSource,
    VacuumLeadProvider,
    unit_direction,
)

try:  # ``discover -s tests`` imports these as top-level modules.
    from .mission_support import GROUND_SPEED_MPS, TARGET_XY_M, request_at
except ImportError:  # pragma: no cover - depends on the discovery root
    from mission_support import GROUND_SPEED_MPS, TARGET_XY_M, request_at


def nominal_target(request) -> ResolvedTarget:
    return ResolvedTarget(
        position=request.target.position,
        velocity_enu_mps=(0.0, 0.0, 0.0),
        source=TargetSource.NOMINAL,
        observation_age_s=None,
    )


class ReleaseConditionTest(unittest.TestCase):
    def test_direction_is_normalised(self) -> None:
        condition = ReleaseCondition(
            height_m=30.0, ground_speed_mps=14.0, direction_xy=(3.0, 4.0)
        )
        self.assertAlmostEqual(condition.direction_xy[0], 0.6)
        self.assertAlmostEqual(condition.direction_xy[1], 0.8)
        self.assertEqual(condition.left_normal_xy, (-0.8, 0.6))

    def test_built_from_a_navigation_request(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, z_m=30.0, heading_rad=0.0)
        condition = ReleaseCondition.from_request(
            request, (1.0, 0.0), PositionENU(*TARGET_XY_M, 0.0)
        )
        self.assertAlmostEqual(condition.height_m, 30.0)
        self.assertAlmostEqual(condition.ground_speed_mps, GROUND_SPEED_MPS)
        self.assertAlmostEqual(condition.vertical_speed_mps, 0.0)

    def test_rejects_a_zero_direction(self) -> None:
        with self.assertRaises(ValueError):
            ReleaseCondition(
                height_m=30.0, ground_speed_mps=14.0, direction_xy=(0.0, 0.0)
            )

    def test_unit_direction_rejects_a_wrong_shape(self) -> None:
        with self.assertRaises(ValueError):
            unit_direction((1.0, 0.0, 0.0))


class ReleaseLeadTest(unittest.TestCase):
    def test_displacement_projects_back_onto_the_flight_frame(self) -> None:
        lead = ReleaseLead(longitudinal_m=20.0, lateral_m=3.0, flight_time_s=2.5)
        east = lead.displacement_xy_m((1.0, 0.0))
        self.assertAlmostEqual(east[0], 20.0)
        self.assertAlmostEqual(east[1], 3.0)
        north = lead.displacement_xy_m((0.0, 1.0))
        self.assertAlmostEqual(north[0], -3.0)
        self.assertAlmostEqual(north[1], 20.0)


class BuiltInProviderTest(unittest.TestCase):
    def test_vacuum_lead_matches_the_closed_form(self) -> None:
        provider = VacuumLeadProvider()
        lead = provider.lead(
            ReleaseCondition(
                height_m=30.0, ground_speed_mps=14.0, direction_xy=(1.0, 0.0)
            )
        )
        expected_time = math.sqrt(2.0 * 30.0 / 9.80665)
        self.assertAlmostEqual(lead.flight_time_s, expected_time)
        self.assertAlmostEqual(lead.longitudinal_m, 14.0 * expected_time)
        self.assertEqual(lead.lateral_m, 0.0)
        self.assertTrue(lead.valid)

    def test_vacuum_lead_ignores_wind(self) -> None:
        provider = VacuumLeadProvider()
        still = provider.lead(
            ReleaseCondition(
                height_m=30.0, ground_speed_mps=14.0, direction_xy=(1.0, 0.0)
            )
        )
        windy = provider.lead(
            ReleaseCondition(
                height_m=30.0,
                ground_speed_mps=14.0,
                direction_xy=(1.0, 0.0),
                wind_xy_mps=(4.0, 4.0),
            )
        )
        self.assertEqual(still.longitudinal_m, windy.longitudinal_m)

    def test_a_valid_lead_carries_no_blocking_reason(self) -> None:
        """有效解不得附带提示性 reason，否则门控会被永久阻塞。"""
        lead = VacuumLeadProvider().lead(
            ReleaseCondition(
                height_m=30.0, ground_speed_mps=14.0, direction_xy=(1.0, 0.0)
            )
        )
        self.assertTrue(lead.valid)
        self.assertEqual(lead.reasons, ())

    def test_release_below_the_target_is_invalid(self) -> None:
        lead = VacuumLeadProvider().lead(
            ReleaseCondition(
                height_m=-1.0, ground_speed_mps=14.0, direction_xy=(1.0, 0.0)
            )
        )
        self.assertFalse(lead.valid)
        self.assertEqual(lead.reasons, ("AIRCRAFT_NOT_ABOVE_TARGET",))

    def test_built_in_providers_satisfy_the_protocol(self) -> None:
        self.assertIsInstance(VacuumLeadProvider(), ReleaseLeadProvider)
        self.assertIsInstance(ConstantLeadProvider(longitudinal_m=1.0), ReleaseLeadProvider)


class ReleasePointSolverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.solver = ReleasePointSolver(
            ConstantLeadProvider(
                longitudinal_m=20.0, lateral_m=3.0, flight_time_s=2.5
            )
        )

    def test_release_point_is_the_target_minus_the_lead(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        solution = self.solver.solve(request, (1.0, 0.0), nominal_target(request))
        self.assertIs(solution.status, ReleaseSolutionStatus.VALID)
        self.assertAlmostEqual(
            solution.release_position_enu_m[0], TARGET_XY_M[0] - 20.0
        )
        self.assertAlmostEqual(
            solution.release_position_enu_m[1], TARGET_XY_M[1] - 3.0
        )
        self.assertAlmostEqual(solution.release_position_enu_m[2], 30.0)

    def test_solution_reports_the_lead_it_was_given(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        solution = self.solver.solve(request, (1.0, 0.0), nominal_target(request))
        self.assertAlmostEqual(solution.longitudinal_lead_m, 20.0)
        self.assertAlmostEqual(solution.lateral_drift_m, 3.0)
        self.assertAlmostEqual(solution.flight_time_s, 2.5)
        self.assertAlmostEqual(solution.displacement_xy_m[0], 20.0)
        self.assertAlmostEqual(solution.displacement_xy_m[1], 3.0)

    def test_geometry_rotates_with_the_attack_direction(self) -> None:
        request = request_at(0.0, x_m=50.0, y_m=0.0, heading_rad=math.pi / 2)
        solution = self.solver.solve(request, (0.0, 1.0), nominal_target(request))
        self.assertAlmostEqual(
            solution.release_position_enu_m[0], TARGET_XY_M[0] + 3.0
        )
        self.assertAlmostEqual(
            solution.release_position_enu_m[1], TARGET_XY_M[1] - 20.0
        )

    def test_moving_target_is_led_by_the_flight_time(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        moving = ResolvedTarget(
            position=PositionENU(*TARGET_XY_M, 0.0),
            velocity_enu_mps=(0.0, 4.0, 0.0),
            source=TargetSource.VISION,
            observation_age_s=0.0,
        )
        solution = self.solver.solve(request, (1.0, 0.0), moving)
        self.assertAlmostEqual(
            solution.target_at_impact_enu_m[1], TARGET_XY_M[1] + 4.0 * 2.5
        )

    def test_aircraft_below_the_target_is_invalid_geometry(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, z_m=-5.0)
        solution = self.solver.solve(request, (1.0, 0.0), nominal_target(request))
        self.assertIs(solution.status, ReleaseSolutionStatus.INVALID_GEOMETRY)
        self.assertEqual(solution.reasons, ("AIRCRAFT_NOT_ABOVE_TARGET",))
        self.assertIsNone(solution.release_position_enu_m)

    def test_an_invalid_lead_still_reports_geometry_but_is_not_releasable(self) -> None:
        solver = ReleasePointSolver(
            ConstantLeadProvider(
                longitudinal_m=20.0,
                flight_time_s=2.5,
                valid=False,
                reasons=("HEIGHT_OUTSIDE_MODEL_ENVELOPE",),
            )
        )
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        solution = solver.solve(request, (1.0, 0.0), nominal_target(request))
        self.assertIs(solution.status, ReleaseSolutionStatus.LEAD_UNAVAILABLE)
        self.assertFalse(solution.valid_for_release)
        self.assertIn("HEIGHT_OUTSIDE_MODEL_ENVELOPE", solution.reasons)
        self.assertIsNotNone(solution.release_position_enu_m)

    def test_a_non_finite_lead_is_reported_as_unavailable(self) -> None:
        solver = ReleasePointSolver(
            ConstantLeadProvider(
                longitudinal_m=math.nan, flight_time_s=math.nan, valid=False
            )
        )
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        solution = solver.solve(request, (1.0, 0.0), nominal_target(request))
        self.assertIs(solution.status, ReleaseSolutionStatus.LEAD_UNAVAILABLE)
        self.assertEqual(solution.reasons, ("LEAD_NOT_AVAILABLE",))
        self.assertIsNone(solution.release_position_enu_m)

    def test_rejects_a_provider_without_the_seam_method(self) -> None:
        with self.assertRaises(TypeError):
            ReleasePointSolver(object())

    def test_rejects_a_degenerate_attack_direction(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0)
        with self.assertRaises(ValueError):
            self.solver.solve(request, (0.0, 0.0), nominal_target(request))


class ReleaseGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.solver = ReleasePointSolver(
            ConstantLeadProvider(longitudinal_m=20.0, flight_time_s=2.5)
        )
        self.gate = ReleaseGate(ReleaseGateConfig())

    def solution_from(self, request):
        return self.solver.solve(request, (1.0, 0.0), nominal_target(request))

    def test_freeze_is_eligible_on_a_clean_run_in(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        evaluation = self.gate.evaluate_freeze(
            request,
            self.solution_from(request),
            payload_armed=True,
            release_authorized=True,
            target_source=TargetSource.NOMINAL,
        )
        self.assertTrue(evaluation.eligible, evaluation.blockers)
        self.assertAlmostEqual(evaluation.along_track_remaining_m, 30.0)
        self.assertAlmostEqual(evaluation.cross_track_error_m, 0.0)

    def test_freeze_is_blocked_without_arming_or_authorization(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        evaluation = self.gate.evaluate_freeze(
            request,
            self.solution_from(request),
            payload_armed=False,
            release_authorized=False,
            target_source=TargetSource.NOMINAL,
        )
        self.assertFalse(evaluation.eligible)
        self.assertIn("PAYLOAD_NOT_ARMED", evaluation.blockers)
        self.assertIn("RELEASE_NOT_AUTHORIZED", evaluation.blockers)

    def test_freeze_is_blocked_when_the_release_point_is_too_far_ahead(self) -> None:
        request = request_at(0.0, x_m=-200.0, y_m=50.0, heading_rad=0.0)
        evaluation = self.gate.evaluate_freeze(
            request,
            self.solution_from(request),
            payload_armed=True,
            release_authorized=True,
            target_source=TargetSource.NOMINAL,
        )
        self.assertFalse(evaluation.eligible)
        self.assertIn("RELEASE_POINT_OUTSIDE_FREEZE_WINDOW", evaluation.blockers)

    def test_freeze_is_blocked_by_heading_misalignment(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=math.radians(30.0))
        evaluation = self.gate.evaluate_freeze(
            request,
            self.solver.solve(request, (1.0, 0.0), nominal_target(request)),
            payload_armed=True,
            release_authorized=True,
            target_source=TargetSource.NOMINAL,
        )
        self.assertFalse(evaluation.eligible)
        self.assertIn("FREEZE_HEADING_ERROR", evaluation.blockers)

    def test_freeze_is_blocked_by_cross_track_error(self) -> None:
        solver = ReleasePointSolver(
            ConstantLeadProvider(
                longitudinal_m=20.0, lateral_m=8.0, flight_time_s=2.5
            )
        )
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        evaluation = self.gate.evaluate_freeze(
            request,
            solver.solve(request, (1.0, 0.0), nominal_target(request)),
            payload_armed=True,
            release_authorized=True,
            target_source=TargetSource.NOMINAL,
        )
        self.assertFalse(evaluation.eligible)
        self.assertIn("FREEZE_CROSS_TRACK_ERROR", evaluation.blockers)

    def test_an_invalid_solution_contributes_its_own_reasons(self) -> None:
        solver = ReleasePointSolver(
            ConstantLeadProvider(
                longitudinal_m=20.0,
                flight_time_s=2.5,
                valid=False,
                reasons=("WIND_OUTSIDE_MODEL_ENVELOPE",),
            )
        )
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        evaluation = self.gate.evaluate_freeze(
            request,
            solver.solve(request, (1.0, 0.0), nominal_target(request)),
            payload_armed=True,
            release_authorized=True,
            target_source=TargetSource.NOMINAL,
        )
        self.assertFalse(evaluation.eligible)
        self.assertIn("WIND_OUTSIDE_MODEL_ENVELOPE", evaluation.blockers)

    def test_vision_can_be_required_for_release(self) -> None:
        request = request_at(0.0, x_m=0.0, y_m=50.0, heading_rad=0.0)
        gate = ReleaseGate(ReleaseGateConfig(require_vision_for_release=True))
        evaluation = gate.evaluate_freeze(
            request,
            self.solution_from(request),
            payload_armed=True,
            release_authorized=True,
            target_source=TargetSource.NOMINAL,
        )
        self.assertFalse(evaluation.eligible)
        self.assertIn("VISION_REQUIRED", evaluation.blockers)


if __name__ == "__main__":
    unittest.main()
