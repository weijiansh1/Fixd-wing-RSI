"""接缝测试：提前量接口的语义、符号约定和输入域判据。"""

import math
import unittest

from bomb_drop_simulation import (
    BombParameters,
    DropInput,
    LeadEnvelope,
    LeadModel,
    LeadStatus,
    ReleaseCondition,
    compute_lead,
    load_fitted_parameters,
    predict_landing,
    unit_direction,
)


def condition(**overrides) -> ReleaseCondition:
    settings = {
        "height_m": 30.0,
        "ground_speed_mps": 14.0,
        "direction_xy": (1.0, 0.0),
        "wind_xy_mps": (0.0, 0.0),
        "vertical_speed_mps": 0.0,
    }
    settings.update(overrides)
    return ReleaseCondition(**settings)


class ReleaseConditionTest(unittest.TestCase):
    def test_direction_is_normalised(self) -> None:
        resolved = condition(direction_xy=(3.0, 4.0))
        self.assertAlmostEqual(resolved.direction_xy[0], 0.6)
        self.assertAlmostEqual(resolved.direction_xy[1], 0.8)

    def test_left_normal_is_a_quarter_turn_counterclockwise(self) -> None:
        self.assertEqual(condition(direction_xy=(1.0, 0.0)).left_normal_xy, (0.0, 1.0))

    def test_rejects_a_zero_direction(self) -> None:
        with self.assertRaises(ValueError):
            condition(direction_xy=(0.0, 0.0))

    def test_rejects_a_non_finite_input(self) -> None:
        with self.assertRaises(ValueError):
            condition(height_m=float("nan"))

    def test_rejects_a_negative_ground_speed(self) -> None:
        with self.assertRaises(ValueError):
            condition(ground_speed_mps=-1.0)

    def test_unit_direction_rejects_a_wrong_shape(self) -> None:
        with self.assertRaises(ValueError):
            unit_direction((1.0, 0.0, 0.0))


class LeadEnvelopeTest(unittest.TestCase):
    def test_loads_the_declared_envelope_from_the_packaged_fit_summary(self) -> None:
        envelope = LeadEnvelope.from_fit_summary()
        self.assertEqual(envelope.min_height_m, 25.0)
        self.assertEqual(envelope.max_height_m, 35.0)
        self.assertEqual(envelope.min_horizontal_speed_mps, 12.0)
        self.assertEqual(envelope.max_horizontal_speed_mps, 15.0)
        self.assertEqual(envelope.max_horizontal_wind_mps, 4.0)

    def test_accepts_a_condition_inside_the_envelope(self) -> None:
        self.assertEqual(LeadEnvelope().rejection_reasons(condition()), ())

    def test_reports_every_violated_bound(self) -> None:
        reasons = LeadEnvelope().rejection_reasons(
            condition(
                height_m=50.0,
                ground_speed_mps=25.0,
                wind_xy_mps=(9.0, 0.0),
                vertical_speed_mps=3.0,
            )
        )
        self.assertEqual(
            set(reasons),
            {
                "HEIGHT_OUTSIDE_MODEL_ENVELOPE",
                "SPEED_OUTSIDE_MODEL_ENVELOPE",
                "WIND_OUTSIDE_MODEL_ENVELOPE",
                "VERTICAL_SPEED_OUTSIDE_MODEL_ENVELOPE",
            },
        )


class ComputeLeadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.parameters = load_fitted_parameters()

    def test_lead_is_positive_and_flight_time_is_finite(self) -> None:
        lead = compute_lead(condition(), self.parameters)
        self.assertIs(lead.status, LeadStatus.VALID)
        self.assertTrue(lead.valid)
        self.assertGreater(lead.longitudinal_m, 0.0)
        self.assertGreater(lead.flight_time_s, 0.0)

    def test_without_wind_the_drift_is_only_the_calibration_bias(self) -> None:
        lead = compute_lead(condition(direction_xy=(1.0, 0.0)), self.parameters)
        self.assertAlmostEqual(
            lead.lateral_m, self.parameters.landing_bias_y_m, places=9
        )

    def test_lead_is_invariant_to_the_frame_orientation(self) -> None:
        """同一物理条件在旋转坐标系下必须给出同一组提前量。"""
        unbiased = BombParameters(
            **{
                **vars(self.parameters),
                "landing_bias_x_m": 0.0,
                "landing_bias_y_m": 0.0,
            }
        )
        angle = math.radians(37.0)
        rotated_direction = (math.cos(angle), math.sin(angle))
        rotated_wind = (
            2.0 * math.cos(angle) - 1.0 * math.sin(angle),
            2.0 * math.sin(angle) + 1.0 * math.cos(angle),
        )
        east = compute_lead(
            condition(direction_xy=(1.0, 0.0), wind_xy_mps=(2.0, 1.0)), unbiased
        )
        turned = compute_lead(
            condition(direction_xy=rotated_direction, wind_xy_mps=rotated_wind),
            unbiased,
        )
        self.assertAlmostEqual(east.longitudinal_m, turned.longitudinal_m, places=6)
        self.assertAlmostEqual(east.lateral_m, turned.lateral_m, places=6)
        self.assertAlmostEqual(east.flight_time_s, turned.flight_time_s, places=9)

    def test_tailwind_lengthens_and_headwind_shortens_the_lead(self) -> None:
        still = compute_lead(condition(), self.parameters)
        tailwind = compute_lead(condition(wind_xy_mps=(3.0, 0.0)), self.parameters)
        headwind = compute_lead(condition(wind_xy_mps=(-3.0, 0.0)), self.parameters)
        self.assertGreater(tailwind.longitudinal_m, still.longitudinal_m)
        self.assertLess(headwind.longitudinal_m, still.longitudinal_m)

    def test_crosswind_drifts_the_payload_downwind(self) -> None:
        lead = compute_lead(condition(wind_xy_mps=(0.0, 3.0)), self.parameters)
        # 风向北吹，东向投放时弹体向航向左侧漂移。
        self.assertGreater(lead.lateral_m, 0.5)

    def test_higher_release_gives_a_longer_flight_time(self) -> None:
        low = compute_lead(condition(height_m=25.0), self.parameters)
        high = compute_lead(condition(height_m=35.0), self.parameters)
        self.assertGreater(high.flight_time_s, low.flight_time_s)

    def test_displacement_matches_the_predicted_landing_point(self) -> None:
        """提前量向量必须与弹道模型的落点位移一致。"""
        release = (123.0, -45.0)
        lead = compute_lead(condition(direction_xy=(0.0, 1.0)), self.parameters)
        displacement = lead.displacement_xy_m((0.0, 1.0))
        drop = predict_landing(
            DropInput(
                height_m=30.0,
                speed_x_mps=0.0,
                speed_y_mps=14.0,
                release_x_m=release[0],
                release_y_m=release[1],
            ),
            self.parameters,
        )
        self.assertAlmostEqual(release[0] + displacement[0], drop.landing_x_m, places=9)
        self.assertAlmostEqual(release[1] + displacement[1], drop.landing_y_m, places=9)

    def test_release_below_the_target_is_invalid_geometry(self) -> None:
        lead = compute_lead(condition(height_m=-1.0), self.parameters)
        self.assertIs(lead.status, LeadStatus.INVALID_GEOMETRY)
        self.assertFalse(lead.valid)
        self.assertEqual(lead.reasons, ("AIRCRAFT_NOT_ABOVE_TARGET",))

    def test_out_of_envelope_still_solves_but_is_not_valid(self) -> None:
        lead = compute_lead(condition(height_m=60.0), self.parameters)
        self.assertIs(lead.status, LeadStatus.OUTSIDE_ENVELOPE)
        self.assertFalse(lead.valid)
        self.assertIn("HEIGHT_OUTSIDE_MODEL_ENVELOPE", lead.reasons)
        self.assertTrue(math.isfinite(lead.longitudinal_m))


class LeadModelTest(unittest.TestCase):
    def test_from_fit_summary_loads_parameters_and_envelope(self) -> None:
        model = LeadModel.from_fit_summary()
        self.assertEqual(model.parameters.mass_kg, 0.398)
        self.assertEqual(model.envelope.max_horizontal_wind_mps, 4.0)

    def test_model_matches_the_free_function(self) -> None:
        model = LeadModel.from_fit_summary()
        direct = compute_lead(condition(), model.parameters, model.envelope)
        self.assertEqual(model.lead(condition()).longitudinal_m, direct.longitudinal_m)

    def test_accepts_any_object_with_the_seam_attributes(self) -> None:
        """接缝按字段名定义，规划包可以传自己的条件类型。"""

        class ForeignCondition:
            height_m = 30.0
            ground_speed_mps = 14.0
            direction_xy = (1.0, 0.0)
            wind_xy_mps = (0.0, 0.0)
            vertical_speed_mps = 0.0

        lead = LeadModel.from_fit_summary().lead(ForeignCondition())
        self.assertTrue(lead.valid)
        self.assertGreater(lead.longitudinal_m, 0.0)

    def test_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            LeadModel(BombParameters(mass_kg=-1.0))


if __name__ == "__main__":
    unittest.main()
