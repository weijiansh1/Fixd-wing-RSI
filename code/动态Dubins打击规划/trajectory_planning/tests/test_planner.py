import math
import unittest

import numpy as np

from trajectory_planning import (
    ApproachMode,
    DynamicDubinsConfig,
    DynamicDubinsPlanner,
    PlannerPhase,
    PlanningRequest,
    UpdateStatus,
    build_approach_axes,
    plan_dynamic_dubins,
)


def request_at(
    timestamp_s,
    *,
    x_m=0.0,
    y_m=0.0,
    heading_rad=math.pi / 2.0,
    wind_x_mps=-1.0,
    wind_y_mps=math.sqrt(3.0),
):
    speed_mps = 15.0
    return PlanningRequest.from_enu_components(
        x_m=x_m,
        y_m=y_m,
        z_m=30.0,
        u_mps=speed_mps * math.cos(heading_rad),
        v_mps=speed_mps * math.sin(heading_rad),
        w_mps=0.0,
        heading_rad=heading_rad,
        wind_x_mps=wind_x_mps,
        wind_y_mps=wind_y_mps,
        wind_z_mps=0.0,
        target_x_m=50.0,
        target_y_m=50.0,
        target_z_m=0.0,
        timestamp_s=timestamp_s,
    )


class DynamicPlannerTests(unittest.TestCase):
    def test_headwind_and_tailwind_axes_follow_wind(self):
        headwind, tailwind = build_approach_axes(
            target_position_m=(100.0, 50.0),
            wind_mps=(2.0, 0.0),
            attack_axis_distance_m=20.0,
            reference_position_m=(0.0, 0.0),
        )
        self.assertEqual(headwind.mode, ApproachMode.HEADWIND)
        self.assertEqual(tailwind.mode, ApproachMode.TAILWIND)
        np.testing.assert_allclose(headwind.direction_unit, (-1.0, 0.0))
        np.testing.assert_allclose(headwind.entry_position_m, (120.0, 50.0))
        np.testing.assert_allclose(tailwind.direction_unit, (1.0, 0.0))
        np.testing.assert_allclose(tailwind.entry_position_m, (80.0, 50.0))

    def test_calm_wind_uses_line_of_sight_axis(self):
        headwind, tailwind = build_approach_axes(
            target_position_m=(10.0, 0.0),
            wind_mps=(0.0, 0.0),
            attack_axis_distance_m=5.0,
            reference_position_m=(0.0, 0.0),
            reference_heading_rad=math.pi / 2.0,
        )
        np.testing.assert_allclose(tailwind.direction_unit, (1.0, 0.0))
        np.testing.assert_allclose(headwind.direction_unit, (-1.0, 0.0))

    def test_stateless_plan_exposes_all_cost_terms(self):
        config = DynamicDubinsConfig(turn_penalty_m_per_rad=2.0)
        plan = plan_dynamic_dubins(request_at(0.0), config)
        self.assertGreaterEqual(len(plan.candidates), 2)
        selected = plan.selected
        self.assertAlmostEqual(
            selected.total_cost_m,
            selected.path_length_cost_m + selected.turn_cost_m + selected.switch_cost_m,
        )
        np.testing.assert_allclose(
            plan.sampled_path.positions_m[0],
            [selected.path.start.x_m, selected.path.start.y_m],
        )
        np.testing.assert_allclose(
            plan.sampled_path.positions_m[-1],
            selected.approach_axis.entry_position_m,
        )
        self.assertEqual(plan.positions_enu_m.shape[1], 3)
        np.testing.assert_allclose(plan.positions_enu_m[:, 2], 30.0)
        self.assertEqual(plan.target_position_enu_m, (50.0, 50.0, 0.0))

    def test_replanning_interval_and_revision(self):
        planner = DynamicDubinsPlanner(DynamicDubinsConfig(replan_interval_s=1.0))
        initial = planner.update(request_at(0.0))
        reused = planner.update(request_at(0.5, x_m=0.2))
        replanned = planner.update(request_at(1.0, x_m=0.4))

        self.assertEqual(initial.status, UpdateStatus.INITIAL_PLAN)
        self.assertEqual(initial.plan.revision, 1)
        self.assertEqual(reused.status, UpdateStatus.REUSED)
        self.assertIs(reused.plan, initial.plan)
        self.assertEqual(replanned.status, UpdateStatus.REPLANNED)
        self.assertEqual(replanned.plan.revision, 2)

    def test_pn_transition_stops_dubins_replanning_then_freeze_is_immutable(self):
        planner = DynamicDubinsPlanner(DynamicDubinsConfig(replan_interval_s=1.0))
        initial = planner.update(request_at(0.0))
        entry_x, entry_y = initial.plan.selected.approach_axis.entry_position_m
        entry_heading = initial.plan.selected.approach_axis.heading_rad

        pn_request = request_at(
            0.2,
            x_m=entry_x,
            y_m=entry_y,
            heading_rad=entry_heading,
            wind_x_mps=3.0,
            wind_y_mps=0.0,
        )
        pn_update = planner.update(pn_request)
        self.assertEqual(pn_update.status, UpdateStatus.PN_STARTED)
        self.assertEqual(planner.phase, PlannerPhase.PN_ATTACK)

        later = planner.update(
            request_at(
                2.0,
                x_m=entry_x + 1.0,
                y_m=entry_y,
                heading_rad=entry_heading,
                wind_x_mps=-3.0,
                wind_y_mps=0.0,
            )
        )
        self.assertEqual(later.status, UpdateStatus.PN_ACTIVE)
        self.assertIs(later.plan, initial.plan)

        freeze_request = request_at(
            2.1,
            x_m=entry_x + 1.0,
            y_m=entry_y,
            heading_rad=entry_heading,
            wind_x_mps=3.0,
            wind_y_mps=0.0,
        )
        frozen = planner.freeze(freeze_request)
        frozen_update = planner.update(
            request_at(
                3.0,
                x_m=entry_x + 2.0,
                y_m=entry_y,
                heading_rad=entry_heading,
                wind_x_mps=0.0,
                wind_y_mps=-4.0,
            )
        )
        self.assertEqual(frozen_update.status, UpdateStatus.FROZEN)
        self.assertIs(frozen_update.frozen_state, frozen)
        self.assertEqual(frozen.wind_enu_mps, (3.0, 0.0, 0.0))

    def test_out_of_order_timestamp_is_rejected(self):
        planner = DynamicDubinsPlanner()
        planner.update(request_at(1.0))
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            planner.update(request_at(0.9))

    def test_freeze_is_only_allowed_during_pn_and_is_idempotent(self):
        planner = DynamicDubinsPlanner()
        initial_request = request_at(0.0)
        planner.update(initial_request)
        with self.assertRaisesRegex(RuntimeError, "PN_ATTACK"):
            planner.freeze(initial_request)

        entry_x, entry_y = planner.current_plan.selected.approach_axis.entry_position_m
        entry_heading = planner.current_plan.selected.approach_axis.heading_rad
        pn_request = request_at(
            0.2,
            x_m=entry_x,
            y_m=entry_y,
            heading_rad=entry_heading,
        )
        planner.update(pn_request)
        first = planner.freeze(pn_request)
        second = planner.freeze(
            request_at(
                0.3,
                x_m=entry_x + 1.0,
                y_m=entry_y,
                heading_rad=entry_heading,
                wind_x_mps=4.0,
                wind_y_mps=0.0,
            )
        )
        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()
