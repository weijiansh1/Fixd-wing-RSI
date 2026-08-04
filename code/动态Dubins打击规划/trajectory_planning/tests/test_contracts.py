import math
import unittest

from trajectory_planning import (
    AircraftState,
    PlanningRequest,
    PositionENU,
    Velocity3D,
    VelocityFrame,
    VelocityReference,
)


class InputContractTests(unittest.TestCase):
    def test_enu_velocity_derives_course_and_height(self):
        request = PlanningRequest.from_enu_components(
            x_m=1.0,
            y_m=2.0,
            z_m=35.0,
            u_mps=3.0,
            v_mps=4.0,
            w_mps=-0.5,
            wind_x_mps=1.0,
            wind_y_mps=-2.0,
            wind_z_mps=0.2,
            target_x_m=50.0,
            target_y_m=60.0,
            target_z_m=5.0,
            timestamp_s=7.0,
        )

        self.assertAlmostEqual(
            request.aircraft.resolved_heading_rad, math.atan2(4.0, 3.0)
        )
        self.assertAlmostEqual(request.aircraft.horizontal_speed_mps, 5.0)
        self.assertEqual(request.aircraft.velocity_enu_mps, (3.0, 4.0, -0.5))
        self.assertAlmostEqual(request.height_above_target_m, 30.0)

    def test_body_frd_velocity_requires_heading_and_converts_to_enu(self):
        request = PlanningRequest.from_body_components(
            x_m=0.0,
            y_m=0.0,
            z_m=30.0,
            u_mps=10.0,
            v_mps=2.0,
            w_mps=1.0,
            heading_rad=math.pi / 2.0,
            wind_x_mps=0.0,
            wind_y_mps=1.0,
            wind_z_mps=0.0,
            target_x_m=50.0,
            target_y_m=50.0,
            target_z_m=0.0,
            timestamp_s=0.0,
        )

        east, north, up = request.aircraft.velocity_enu_mps
        self.assertAlmostEqual(east, -2.0)
        self.assertAlmostEqual(north, 10.0)
        self.assertAlmostEqual(up, -1.0)
        ground_east, ground_north, ground_up = request.ground_velocity_enu_mps
        self.assertAlmostEqual(ground_east, -2.0)
        self.assertAlmostEqual(ground_north, 11.0)
        self.assertAlmostEqual(ground_up, -1.0)
        self.assertAlmostEqual(request.aircraft.resolved_heading_rad, math.pi / 2.0)

        with self.assertRaisesRegex(ValueError, "heading_rad"):
            AircraftState(
                PositionENU(0.0, 0.0, 0.0),
                Velocity3D(10.0, 0.0, 0.0, VelocityFrame.BODY_FRD),
            )

    def test_zero_enu_velocity_needs_explicit_heading(self):
        state = AircraftState(
            PositionENU(0.0, 0.0, 30.0),
            Velocity3D(0.0, 0.0, 0.0, VelocityFrame.ENU),
        )
        with self.assertRaisesRegex(ValueError, "derive heading"):
            _ = state.resolved_heading_rad

        state_with_heading = AircraftState(
            PositionENU(0.0, 0.0, 30.0),
            Velocity3D(0.0, 0.0, 0.0, VelocityFrame.ENU),
            heading_rad=0.25,
        )
        self.assertEqual(state_with_heading.resolved_heading_rad, 0.25)
        self.assertEqual(state_with_heading.to_planar_state().speed_mps, 0.0)

    def test_air_relative_enu_velocity_adds_wind_for_ground_speed(self):
        request = PlanningRequest.from_enu_components(
            x_m=0.0,
            y_m=0.0,
            z_m=30.0,
            u_mps=12.0,
            v_mps=0.0,
            w_mps=0.0,
            heading_rad=0.0,
            velocity_reference=VelocityReference.AIR_RELATIVE,
            wind_x_mps=2.0,
            wind_y_mps=1.0,
            wind_z_mps=0.0,
            target_x_m=50.0,
            target_y_m=0.0,
            target_z_m=0.0,
            timestamp_s=0.0,
        )
        self.assertEqual(request.ground_velocity_enu_mps, (14.0, 1.0, 0.0))
        self.assertAlmostEqual(
            request.horizontal_ground_speed_mps, math.hypot(14.0, 1.0)
        )


if __name__ == "__main__":
    unittest.main()
