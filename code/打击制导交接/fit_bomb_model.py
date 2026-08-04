"""Fit ``bomb_model.py`` to the MuJoCo random-drop workbook.

The fitter has two stages:
1. Fit physical mean parameters to each run's conditional outputs.
2. Estimate a residual covariance matrix, then refit with that covariance as
   a feasible GLS weight.  The covariance is the fitted stochastic part of the
   model; no second, arbitrary Gaussian wind perturbation is injected.

Run a full fit yourself (it evaluates the analytic model for every sample):
    python fit_bomb_model.py --xlsx "1000次随机仿真结果.xlsx"
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from openpyxl import load_workbook
try:
    from scipy.linalg import solve_triangular
    from scipy.optimize import least_squares
    _SCIPY_IMPORT_ERROR: Exception | None = None
except (ImportError, ValueError) as error:  # ValueError covers NumPy ABI mismatch.
    solve_triangular = None
    least_squares = None
    _SCIPY_IMPORT_ERROR = error

from bomb_model import BombParameters, DropInput, predict_landing


OUTPUT_NAMES = ("landing_x_m", "landing_y_m", "flight_time_s", "impact_speed_mps")
# The simulator workbook calls the third observed quantity ``landing_time_s``;
# the model calls its corresponding prediction ``flight_time_s``.
WORKBOOK_OUTPUT_COLUMNS = ("landing_x_m", "landing_y_m", "landing_time_s", "impact_speed_mps")


@dataclass(frozen=True)
class Observation:
    run_number: int
    drop: DropInput
    observed: np.ndarray


class EvaluationProgress:
    """Lightweight progress reporter for optimizer model evaluations."""

    def __init__(self, stage: str, max_nfev: int | None, parameter_count: int) -> None:
        self.stage = stage
        self.max_nfev = max_nfev
        # Numerical finite differences generally need one base + one evaluation
        # per parameter.  It is an estimate, not a guaranteed total.
        self.estimated_calls = None if max_nfev is None else max_nfev * (parameter_count + 1)
        self.calls = 0
        self.started_s = time.perf_counter()
        self.last_report_s = -float("inf")

    def tick(self) -> None:
        self.calls += 1
        now = time.perf_counter()
        if self.calls == 1 or now - self.last_report_s >= 2.0:
            elapsed = now - self.started_s
            if self.estimated_calls:
                percent = min(100.0, 100.0 * self.calls / self.estimated_calls)
                suffix = f"{self.calls}/{self.estimated_calls} estimated calls ({percent:.0f}%)"
            else:
                suffix = f"{self.calls} residual calls"
            print(f"[{self.stage}] {suffix}; elapsed {elapsed:.1f} s", flush=True)
            self.last_report_s = now

    def finish(self) -> None:
        elapsed = time.perf_counter() - self.started_s
        print(f"[{self.stage}] finished: {self.calls} residual calls in {elapsed:.1f} s", flush=True)


def _number(row: dict[str, object], name: str) -> float:
    value = row.get(name)
    if value is None:
        raise ValueError(f"missing required column/value: {name}")
    return float(value)


def load_observations(path: Path, wind_source: str, limit: int | None = None) -> list[Observation]:
    """Read landed runs and use each run's known release state as an input.

    ``background`` is the operational input: it is known before release but
    the particular Dryden gust realisation is not.  ``total_mean`` is retained
    only as an *oracle diagnostic*: it reveals the best fit attainable if a
    model were incorrectly given the future, flight-averaged gust history.
    """

    workbook = load_workbook(path, read_only=True, data_only=True)
    if "Runs" not in workbook.sheetnames:
        raise ValueError("workbook must contain a 'Runs' sheet")
    sheet = workbook["Runs"]
    rows = sheet.iter_rows(values_only=True)
    headers = [str(value) for value in next(rows)]
    required = {
        "run_number", "status", "landing_x_m", "landing_y_m", "landing_time_s", "impact_speed_mps",
        "sampled_release_height_m", "initial_x_m", "initial_y_m", "initial_vx_mps", "initial_vy_mps", "initial_vz_mps",
    }
    if wind_source == "total_mean":
        required |= {"time_mean_total_wind_x_mps", "time_mean_total_wind_y_mps", "time_mean_total_wind_z_mps"}
        wind_columns = ("time_mean_total_wind_x_mps", "time_mean_total_wind_y_mps", "time_mean_total_wind_z_mps")
    elif wind_source == "background":
        required |= {"background_wind_x_mps", "background_wind_y_mps", "background_wind_z_mps"}
        wind_columns = ("background_wind_x_mps", "background_wind_y_mps", "background_wind_z_mps")
    else:
        raise ValueError(f"unknown wind source: {wind_source}")
    missing = required - set(headers)
    if missing:
        raise ValueError(f"missing workbook columns: {sorted(missing)}")

    observations: list[Observation] = []
    for values in rows:
        row = dict(zip(headers, values))
        if row.get("status") != "landed":
            continue
        drop = DropInput(
            height_m=_number(row, "sampled_release_height_m"),
            speed_x_mps=_number(row, "initial_vx_mps"),
            speed_y_mps=_number(row, "initial_vy_mps"),
            speed_z_mps=_number(row, "initial_vz_mps"),
            wind_x_mps=_number(row, wind_columns[0]),
            wind_y_mps=_number(row, wind_columns[1]),
            wind_z_mps=_number(row, wind_columns[2]),
            release_x_m=_number(row, "initial_x_m"),
            release_y_m=_number(row, "initial_y_m"),
        )
        observed = np.array([_number(row, name) for name in WORKBOOK_OUTPUT_COLUMNS])
        observations.append(Observation(int(_number(row, "run_number")), drop, observed))
        if limit is not None and len(observations) >= limit:
            break
    if not observations:
        raise ValueError("no landed runs available")
    return observations


def vector_to_parameters(vector: np.ndarray, mass_kg: float, fit_time_bias: bool) -> BombParameters:
    """Map bounded optimizer variables to explicitly-unitized model parameters."""

    cx0, cz, tension_distance, tension_bias, bias_x, bias_y = vector[:6]
    time_bias = vector[6] if fit_time_bias else 0.0
    return BombParameters(
        mass_kg=mass_kg,
        cx0_kg_m=float(cx0),
        cx1_kg_s_m2=0.0,
        cz_kg_m=float(cz),
        # The earlier full fit pushed transition duration to its 0.01 s lower
        # bound. Keep that identified sharp transition fixed, rather than add
        # an uninformative seventh shape parameter.
        ribbon_transition_duration_s=0.01,
        ribbon_tension_distance_m=float(tension_distance),
        ribbon_tension_bias_s=float(tension_bias),
        landing_bias_x_m=float(bias_x),
        landing_bias_y_m=float(bias_y),
        time_measurement_bias_s=float(time_bias),
    )


def predict_matrix(observations: Iterable[Observation], params: BombParameters) -> np.ndarray:
    predicted = []
    for observation in observations:
        result = predict_landing(observation.drop, params)
        if not result.success:
            raise RuntimeError(result.message)
        predicted.append([result.landing_x_m, result.landing_y_m, result.flight_time_s, result.impact_speed_mps])
    return np.asarray(predicted, dtype=float)


def make_residual_function(
    observations: list[Observation],
    observed: np.ndarray,
    mass_kg: float,
    fit_time_bias: bool,
    whitening: np.ndarray,
    progress: EvaluationProgress,
):
    def residuals(vector: np.ndarray) -> np.ndarray:
        progress.tick()
        try:
            params = vector_to_parameters(vector, mass_kg, fit_time_bias)
            raw = predict_matrix(observations, params) - observed
            if not np.all(np.isfinite(raw)):
                return np.full(raw.size, 1e6)
            return (raw @ whitening.T).ravel()
        except (ValueError, RuntimeError, FloatingPointError):
            return np.full(observed.size, 1e6)

    return residuals


def robust_covariance(residuals: np.ndarray) -> np.ndarray:
    """Residual covariance with a small ridge for a stable Cholesky factor."""

    covariance = np.cov(residuals, rowvar=False, ddof=1)
    scale = max(float(np.trace(covariance) / covariance.shape[0]), 1e-6)
    return covariance + np.eye(covariance.shape[0]) * scale * 1e-6


def fit(
    observations: list[Observation], mass_kg: float, fit_time_bias: bool, max_nfev: int | None,
    initial_tension_distance_m: float | None = None, initial_tension_bias_s: float | None = None,
    landing_bias_bound_m: float = 0.5,
):
    if least_squares is None or solve_triangular is None:
        raise RuntimeError(
            "SciPy could not be imported. Install mutually compatible NumPy/SciPy "
            "versions before running the fitter."
        ) from _SCIPY_IMPORT_ERROR
    observed = np.vstack([item.observed for item in observations])
    # Initial scales only balance output units for the pilot fit.  Stage two
    # uses the estimated full residual covariance, including cross-correlation.
    pilot_scale = np.array([3.0, 3.0, 0.25, 0.5])
    pilot_whitening = np.diag(1.0 / pilot_scale)
    # t_taut = distance / horizontal_relative_speed + bias.  Initial values
    # reproduce the previous 1.84 s transition at about 13 m/s without making
    # its timing independent of wind/airspeed.
    x0 = np.array([0.35, 0.10, 18.0, 0.45, 0.0, 0.0] + ([0.0] if fit_time_bias else []))
    if landing_bias_bound_m <= 0:
        raise ValueError("landing_bias_bound_m must be positive")
    lower = np.array([1e-6, 1e-6, 0.0, -1.0, -landing_bias_bound_m, -landing_bias_bound_m] + ([-2.0] if fit_time_bias else []))
    upper = np.array([3.0, 3.0, 80.0, 3.0, landing_bias_bound_m, landing_bias_bound_m] + ([2.0] if fit_time_bias else []))
    if initial_tension_distance_m is not None:
        x0[2] = initial_tension_distance_m
    if initial_tension_bias_s is not None:
        x0[3] = initial_tension_bias_s
    if np.any(x0 < lower) or np.any(x0 > upper):
        raise ValueError("specified initial tension parameters are outside optimizer bounds")
    parameter_count = len(x0)
    print("Stage 1/2: pilot weighted least squares", flush=True)
    pilot_progress = EvaluationProgress("pilot", max_nfev, parameter_count)
    pilot = least_squares(
        make_residual_function(
            observations, observed, mass_kg, fit_time_bias, pilot_whitening,
            pilot_progress,
        ),
        x0, bounds=(lower, upper), max_nfev=max_nfev, verbose=1, x_scale="jac",
    )
    pilot_progress.finish()
    pilot_params = vector_to_parameters(pilot.x, mass_kg, fit_time_bias)
    pilot_raw = predict_matrix(observations, pilot_params) - observed
    covariance = robust_covariance(pilot_raw)
    # L^-1 converts residuals to an approximately unit-covariance space.
    chol = np.linalg.cholesky(covariance)
    whitening = solve_triangular(chol, np.eye(chol.shape[0]), lower=True)
    print("Stage 2/2: residual-covariance weighted least squares", flush=True)
    gls_progress = EvaluationProgress("GLS", max_nfev, parameter_count)
    final = least_squares(
        make_residual_function(
            observations, observed, mass_kg, fit_time_bias, whitening,
            gls_progress,
        ),
        pilot.x, bounds=(lower, upper), max_nfev=max_nfev, verbose=1, x_scale="jac",
    )
    gls_progress.finish()
    params = vector_to_parameters(final.x, mass_kg, fit_time_bias)
    predicted = predict_matrix(observations, params)
    residual = predicted - observed
    return params, predicted, residual, robust_covariance(residual), final


def write_predictions(path: Path, observations: list[Observation], predicted: np.ndarray, residual: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["run_number"]
            + [f"observed_{name}" for name in WORKBOOK_OUTPUT_COLUMNS]
            + [f"predicted_{name}" for name in OUTPUT_NAMES]
            + [f"residual_{name}" for name in OUTPUT_NAMES]
        )
        for item, estimate, error in zip(observations, predicted, residual):
            writer.writerow([item.run_number, *item.observed, *estimate, *error])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, default=next(Path(".").glob("*.xlsx"), None), help="MuJoCo result workbook")
    parser.add_argument(
        "--wind-source",
        choices=("background", "total_mean"),
        default="background",
        help="background is the production input; total_mean is an oracle diagnostic only",
    )
    parser.add_argument("--mass-kg", type=float, default=0.398)
    parser.add_argument("--fit-time-bias", action="store_true", help="fit timestamp-only calibration bias (not trajectory dynamics)")
    parser.add_argument("--max-rows", type=int, default=None, help="debug subset; do not use for final fit")
    parser.add_argument(
        "--max-nfev", type=int, default=60,
        help="maximum optimizer function evaluations per fitting stage (default: 60)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("bomb_fit_output"))
    parser.add_argument("--initial-tension-distance-m", type=float, help="diagnostic optimizer start for K")
    parser.add_argument("--initial-tension-bias-s", type=float, help="diagnostic optimizer start for b")
    parser.add_argument("--landing-bias-bound-m", type=float, default=0.5, help="symmetric bound for fitted landing-coordinate biases")
    args = parser.parse_args()
    if args.xlsx is None or not args.xlsx.exists():
        raise SystemExit("provide --xlsx path to a valid workbook")

    if least_squares is None or solve_triangular is None:
        raise SystemExit(
            "SciPy/NumPy binary mismatch. In this environment run:\n"
            "  python -m pip install --upgrade --force-reinstall \"numpy<2\" scipy\n"
            "then rerun this script."
        )
    observations = load_observations(args.xlsx, args.wind_source, args.max_rows)
    print(f"Loaded {len(observations)} landed runs; wind source: {args.wind_source}")
    params, predicted, residual, covariance, optimization = fit(
        observations, args.mass_kg, args.fit_time_bias, args.max_nfev,
        args.initial_tension_distance_m, args.initial_tension_bias_s,
        args.landing_bias_bound_m,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(args.output_dir / "predictions.csv", observations, predicted, residual)
    summary = {
        "model_version": "inverse_horizontal_airspeed_tension_time_v4",
        "deployment_law": "t_taut = tension_distance / norm(v_release_xy - wind_xy) + tension_bias",
        "input_workbook": str(args.xlsx),
        "wind_source": args.wind_source,
        "sample_count": len(observations),
        "parameters": asdict(params),
        "residual_mean": dict(zip(OUTPUT_NAMES, np.mean(residual, axis=0).tolist())),
        "residual_std": dict(zip(OUTPUT_NAMES, np.std(residual, axis=0, ddof=1).tolist())),
        "residual_covariance_order": list(OUTPUT_NAMES),
        "residual_covariance": covariance.tolist(),
        "optimizer_cost": float(optimization.cost),
        "optimizer_nfev": int(optimization.nfev),
        "optimizer_status": int(optimization.status),
        "optimizer_message": optimization.message,
    }
    with (args.output_dir / "fit_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {args.output_dir / 'predictions.csv'}")


if __name__ == "__main__":
    main()
