import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import Workbook

from bomb_drop_simulation.fit import (
    OUTPUT_NAMES,
    Observation,
    _number,
    load_observations,
    predict_matrix,
    robust_covariance,
    vector_to_parameters,
    write_predictions,
)
from bomb_drop_simulation.model import DropInput


WORKBOOK_HEADERS = (
    "run_number",
    "status",
    "landing_x_m",
    "landing_y_m",
    "landing_time_s",
    "impact_speed_mps",
    "sampled_release_height_m",
    "initial_x_m",
    "initial_y_m",
    "initial_vx_mps",
    "initial_vy_mps",
    "initial_vz_mps",
    "background_wind_x_mps",
    "background_wind_y_mps",
    "background_wind_z_mps",
    "time_mean_total_wind_x_mps",
    "time_mean_total_wind_y_mps",
    "time_mean_total_wind_z_mps",
)


def workbook_row(run_number, status="landed"):
    values = {
        "run_number": run_number,
        "status": status,
        "landing_x_m": 14.0,
        "landing_y_m": -2.0,
        "landing_time_s": 4.0,
        "impact_speed_mps": 6.5,
        "sampled_release_height_m": 30.0,
        "initial_x_m": 1.0,
        "initial_y_m": 2.0,
        "initial_vx_mps": 13.0,
        "initial_vy_mps": 0.5,
        "initial_vz_mps": -0.1,
        "background_wind_x_mps": 2.0,
        "background_wind_y_mps": -1.0,
        "background_wind_z_mps": 0.2,
        "time_mean_total_wind_x_mps": 2.5,
        "time_mean_total_wind_y_mps": -1.5,
        "time_mean_total_wind_z_mps": 0.4,
    }
    return [values[name] for name in WORKBOOK_HEADERS]


class BombFitTests(unittest.TestCase):
    def test_load_observations_maps_release_state_and_selected_wind(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drops.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.title = "Runs"
            sheet.append(WORKBOOK_HEADERS)
            sheet.append(workbook_row(1))
            sheet.append(workbook_row(2, status="failed"))
            workbook.save(path)
            workbook.close()

            background = load_observations(path, "background")
            oracle = load_observations(path, "total_mean")

        self.assertEqual(len(background), 1)
        self.assertEqual(background[0].run_number, 1)
        self.assertEqual(background[0].drop.wind_x_mps, 2.0)
        self.assertEqual(background[0].drop.wind_y_mps, -1.0)
        self.assertEqual(oracle[0].drop.wind_x_mps, 2.5)
        self.assertEqual(oracle[0].drop.wind_y_mps, -1.5)
        np.testing.assert_array_equal(background[0].observed, [14.0, -2.0, 4.0, 6.5])

    def test_load_observations_rejects_nonpositive_limit(self):
        with self.assertRaisesRegex(ValueError, "limit must be positive"):
            load_observations(Path("unused.xlsx"), "background", limit=0)

    def test_numeric_workbook_fields_must_be_finite(self):
        for value in (math.nan, math.inf, "not-a-number"):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "finite number"
            ):
                _number({"field": value}, "field")

    def test_parameter_vector_maps_current_deployment_law(self):
        params = vector_to_parameters(
            np.array([0.3, 0.1, 18.0, 0.4, -0.2, 0.1, 0.05]),
            mass_kg=0.398,
            fit_time_bias=True,
        )

        self.assertEqual(params.cx0_kg_m, 0.3)
        self.assertEqual(params.cz_kg_m, 0.1)
        self.assertEqual(params.ribbon_tension_distance_m, 18.0)
        self.assertEqual(params.ribbon_tension_bias_s, 0.4)
        self.assertEqual(params.time_measurement_bias_s, 0.05)

        with self.assertRaisesRegex(ValueError, "shape"):
            vector_to_parameters(np.ones(5), mass_kg=0.398, fit_time_bias=False)

    def test_covariance_is_symmetric_positive_definite(self):
        residual = np.array(
            [
                [1.0, 2.0, 0.1, -0.2],
                [-1.0, -2.0, -0.1, 0.2],
                [0.5, 1.0, 0.05, -0.1],
            ]
        )

        covariance = robust_covariance(residual)

        np.testing.assert_allclose(covariance, covariance.T)
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0.0))
        with self.assertRaisesRegex(ValueError, "at least two rows"):
            robust_covariance(residual[:1])

    def test_prediction_matrix_has_stable_empty_shape(self):
        params = vector_to_parameters(
            np.array([0.3, 0.1, 18.0, 0.4, 0.0, 0.0]),
            mass_kg=0.398,
            fit_time_bias=False,
        )

        predicted = predict_matrix([], params)

        self.assertEqual(predicted.shape, (0, len(OUTPUT_NAMES)))

    def test_prediction_writer_rejects_row_mismatch(self):
        observation = Observation(
            run_number=1,
            drop=DropInput(30.0, 13.0),
            observed=np.zeros(len(OUTPUT_NAMES)),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            with self.assertRaisesRegex(ValueError, "shape"):
                write_predictions(
                    path,
                    [observation],
                    np.empty((0, len(OUTPUT_NAMES))),
                    np.empty((0, len(OUTPUT_NAMES))),
                )
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
