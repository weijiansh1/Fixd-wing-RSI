import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

import bomb_drop_simulation.model as model_module
from bomb_drop_simulation import (
    BombParameters,
    DropInput,
    load_fitted_parameters,
    predict_landing,
)
from bomb_drop_simulation.model import (
    _vertical_propagate,
    _vertical_time_for_distance,
    deployment_fraction_for_constant_airspeed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIT_SUMMARY = PROJECT_ROOT / "bomb_drop_simulation" / "fit_results" / "fit_summary.json"


def analytic_parameters(**overrides):
    params = BombParameters(
        ribbon_tension_distance_m=0.3,
        ribbon_tension_bias_s=1.8,
    )
    return replace(params, **overrides)


class BombModelTests(unittest.TestCase):
    def test_drag_free_prediction_matches_projectile_equations(self):
        params = analytic_parameters(
            cx0_kg_m=0.0,
            cz_kg_m=0.0,
            ribbon_tension_distance_m=0.0,
            ribbon_tension_bias_s=0.0,
        )
        drop = DropInput(
            height_m=30.0,
            speed_x_mps=13.0,
            speed_y_mps=-2.0,
            wind_x_mps=4.0,
            wind_y_mps=-3.0,
            wind_z_mps=8.0,
            release_x_m=7.0,
            release_y_m=-5.0,
        )

        result = predict_landing(drop, params)
        expected_time = math.sqrt(2.0 * drop.height_m / model_module.GRAVITY_MPS2)

        self.assertTrue(result.success)
        self.assertAlmostEqual(result.flight_time_s, expected_time)
        self.assertAlmostEqual(
            result.landing_x_m,
            drop.release_x_m + drop.speed_x_mps * expected_time,
        )
        self.assertAlmostEqual(
            result.landing_y_m,
            drop.release_y_m + drop.speed_y_mps * expected_time,
        )
        self.assertAlmostEqual(result.impact_vx_mps, drop.speed_x_mps)
        self.assertAlmostEqual(result.impact_vy_mps, drop.speed_y_mps)
        self.assertAlmostEqual(
            result.impact_vz_mps, -model_module.GRAVITY_MPS2 * expected_time
        )

    def test_horizontal_dynamics_are_rotation_invariant(self):
        params = analytic_parameters()
        original = DropInput(
            height_m=30.0,
            speed_x_mps=12.0,
            speed_y_mps=5.0,
            wind_x_mps=2.0,
            wind_y_mps=-1.0,
            release_x_m=10.0,
            release_y_m=-4.0,
        )
        rotated = DropInput(
            height_m=30.0,
            speed_x_mps=-5.0,
            speed_y_mps=12.0,
            wind_x_mps=1.0,
            wind_y_mps=2.0,
            release_x_m=4.0,
            release_y_m=10.0,
        )

        first = predict_landing(original, params)
        second = predict_landing(rotated, params)
        first_displacement = np.array(
            [
                first.landing_x_m - original.release_x_m,
                first.landing_y_m - original.release_y_m,
            ]
        )
        second_displacement = np.array(
            [
                second.landing_x_m - rotated.release_x_m,
                second.landing_y_m - rotated.release_y_m,
            ]
        )

        np.testing.assert_allclose(
            second_displacement,
            [-first_displacement[1], first_displacement[0]],
            rtol=1e-12,
            atol=1e-12,
        )
        self.assertAlmostEqual(second.flight_time_s, first.flight_time_s)
        self.assertAlmostEqual(second.impact_vx_mps, -first.impact_vy_mps)
        self.assertAlmostEqual(second.impact_vy_mps, first.impact_vx_mps)

    def test_vertical_wind_is_explicitly_ignored_by_current_model(self):
        params = analytic_parameters()
        still_air = predict_landing(DropInput(30.0, 13.0), params)
        vertical_wind = predict_landing(
            DropInput(30.0, 13.0, wind_z_mps=20.0), params
        )

        self.assertEqual(still_air, vertical_wind)
        self.assertIn("vertical wind ignored", still_air.message)

    def test_short_drop_lands_before_ribbon_tensions(self):
        params = analytic_parameters(
            ribbon_tension_distance_m=0.0,
            ribbon_tension_bias_s=2.0,
        )
        result = predict_landing(DropInput(0.1, 13.0), params)

        self.assertTrue(result.success)
        self.assertFalse(result.deployed)
        self.assertLess(result.flight_time_s, 2.0)

    def test_deployment_diagnostic_uses_speed_dependent_tension_time(self):
        params = analytic_parameters(
            ribbon_tension_distance_m=10.0,
            ribbon_tension_bias_s=0.5,
            ribbon_transition_duration_s=0.1,
        )
        slow_tension_time = 10.0 / 5.0 + 0.5
        fast_tension_time = 10.0 / 10.0 + 0.5

        slow_fraction = deployment_fraction_for_constant_airspeed(
            slow_tension_time, params, 5.0
        )
        fast_fraction = deployment_fraction_for_constant_airspeed(
            fast_tension_time, params, 10.0
        )

        self.assertAlmostEqual(float(slow_fraction), 0.5)
        self.assertAlmostEqual(float(fast_fraction), 0.5)
        self.assertLess(fast_tension_time, slow_tension_time)

    def test_max_flight_time_returns_structured_failure(self):
        result = predict_landing(
            DropInput(30.0, 13.0),
            analytic_parameters(),
            max_flight_time_s=1.0,
        )

        self.assertFalse(result.success)
        self.assertTrue(math.isnan(result.landing_x_m))
        self.assertIn("max_flight_time_s=1", result.message)

    def test_current_analytic_model_does_not_require_scipy(self):
        with patch.object(model_module, "solve_ivp", None):
            result = predict_landing(DropInput(30.0, 13.0), analytic_parameters())

        self.assertTrue(result.success)

    def test_signed_vertical_closed_form_round_trips_distance(self):
        for initial_down_speed in (-20.0, -1.0, 0.0, 3.0, 20.0):
            with self.subTest(initial_down_speed=initial_down_speed):
                time_s = _vertical_time_for_distance(
                    initial_down_speed, drag_per_mass=0.25, distance_m=30.0
                )
                _, distance_m = _vertical_propagate(
                    initial_down_speed, drag_per_mass=0.25, duration_s=time_s
                )
                self.assertGreater(time_s, 0.0)
                self.assertAlmostEqual(distance_m, 30.0, places=10)

    def test_release_and_parameter_inputs_must_be_finite(self):
        invalid_drops = (
            DropInput(math.nan, 13.0),
            DropInput(30.0, math.inf),
            DropInput(30.0, 13.0, wind_y_mps=-math.inf),
        )
        for drop in invalid_drops:
            with self.subTest(drop=drop), self.assertRaisesRegex(
                ValueError, "finite number"
            ):
                predict_landing(drop, analytic_parameters())

        with self.assertRaisesRegex(ValueError, "finite number"):
            predict_landing(
                DropInput(30.0, 13.0), analytic_parameters(cx0_kg_m=math.nan)
            )

    def test_deployment_parameterizations_cannot_be_mixed(self):
        params = analytic_parameters(ribbon_deployment_efficiency=1.0)

        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            predict_landing(DropInput(30.0, 13.0), params)

    def test_checked_in_fit_has_stable_reference_prediction(self):
        with FIT_SUMMARY.open(encoding="utf-8") as file:
            expected_params = BombParameters(**json.load(file)["parameters"])
        params = load_fitted_parameters()

        self.assertEqual(params, expected_params)
        result = predict_landing(DropInput(30.0, 13.0), params)

        self.assertAlmostEqual(result.landing_x_m, 12.432762804442973, places=10)
        self.assertAlmostEqual(result.landing_y_m, -0.05111950107829801, places=10)
        self.assertAlmostEqual(result.flight_time_s, 3.7717283390972756, places=10)
        self.assertAlmostEqual(result.impact_speed_mps, 6.321920415850806, places=10)


if __name__ == "__main__":
    unittest.main()
