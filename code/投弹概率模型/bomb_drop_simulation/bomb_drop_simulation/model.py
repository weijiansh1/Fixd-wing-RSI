"""Piecewise analytic point-mass model for a ribbon-stabilised dropped payload.

Coordinate convention
---------------------
``x`` and ``y`` are horizontal coordinates and ``z`` is positive upward. Wind
is a *toward* velocity in the same world frame. Therefore the air-relative
velocity is ``v_air = v_ground - wind``.

The bottle has drag from the instant of release. The tethered 1 m × 5 cm ribbon
is represented by a short transition in effective drag when it is pulled taut.
The production v4 model uses a sharp two-segment approximation: horizontal
wind may have arbitrary direction; vertical wind is deliberately ignored.
Each segment has a closed-form quadratic-drag propagation, so no ODE solve is
needed for fitting or release-time prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
try:
    from scipy.integrate import solve_ivp
    _SCIPY_IMPORT_ERROR: Exception | None = None
except (ImportError, ValueError) as error:  # ValueError covers NumPy ABI mismatch.
    solve_ivp = None
    _SCIPY_IMPORT_ERROR = error


GRAVITY_MPS2 = 9.80665


def _require_finite(name: str, value: float) -> None:
    """Reject NaN, infinity, and non-numeric values at the public boundary."""

    try:
        finite = bool(np.isfinite(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not finite:
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True)
class BombParameters:
    """Physical and calibration parameters.

    ``cx0_kg_m`` is the *fully taut-ribbon* coefficient in
    ``F_xy = -cx0 * |u_xy| * u_xy``. ``cz_kg_m`` is the fully taut coefficient
    in ``F_z = -cz * |u_z| * u_z``.  The earlier cubic horizontal correction
    was not supported by the benchmark data and is retained as a fixed zero
    field only for backwards-compatible result files.

    The preferred model makes the ribbon-tension time depend on the release
    horizontal relative-air speed: ``t_taut = K / |v_air,xy| + b``.  ``K`` is
    an effective tautening distance and ``b`` is a speed-independent
    attitude/mechanism bias.  The production predictor treats the identified
    0.01 s transition as a sharp switch.  This stays simple while ensuring
    stronger head/tail/crosswind airflow produces an earlier transition.

    The v2/v3 deployment-state fields remain only for reading older result
    files.  With none supplied, the old time-only logistic model is used.

    The bottle presents
    a larger side area to horizontal flight than its bottom area to vertical
    descent, hence the horizontal and vertical baseline fractions are
    deliberately different fixed geometry-scale surrogates.

    ``landing_bias_*`` is a constant coordinate-frame/calibration bias.  It is
    intentionally separate from release position, which is a measured input.
    ``time_measurement_bias_s`` is only a timestamp calibration term; it never
    changes the trajectory.  It replaces the unphysical legacy ``t1`` term
    (adding time to horizontal integration without a corresponding motion).
    """

    mass_kg: float = 0.398
    cx0_kg_m: float = 0.025
    cx1_kg_s_m2: float = 0.0
    cz_kg_m: float = 0.092
    ribbon_tension_time_s: float = 0.50
    ribbon_transition_duration_s: float = 0.10
    ribbon_deployment_efficiency: Optional[float] = None
    ribbon_length_m: float = 1.0
    ribbon_exposure_threshold_lengths: Optional[float] = None
    ribbon_exposure_transition_lengths: Optional[float] = None
    ribbon_tension_distance_m: Optional[float] = None
    ribbon_tension_bias_s: Optional[float] = None
    horizontal_baseline_drag_fraction: float = 0.15
    vertical_baseline_drag_fraction: float = 0.05
    landing_bias_x_m: float = 0.0
    landing_bias_y_m: float = 0.0
    time_measurement_bias_s: float = 0.0

    def validate(self) -> None:
        scalar_values = {
            "mass_kg": self.mass_kg,
            "cx0_kg_m": self.cx0_kg_m,
            "cx1_kg_s_m2": self.cx1_kg_s_m2,
            "cz_kg_m": self.cz_kg_m,
            "ribbon_tension_time_s": self.ribbon_tension_time_s,
            "ribbon_transition_duration_s": self.ribbon_transition_duration_s,
            "ribbon_length_m": self.ribbon_length_m,
            "horizontal_baseline_drag_fraction": self.horizontal_baseline_drag_fraction,
            "vertical_baseline_drag_fraction": self.vertical_baseline_drag_fraction,
            "landing_bias_x_m": self.landing_bias_x_m,
            "landing_bias_y_m": self.landing_bias_y_m,
            "time_measurement_bias_s": self.time_measurement_bias_s,
        }
        optional_values = {
            "ribbon_deployment_efficiency": self.ribbon_deployment_efficiency,
            "ribbon_exposure_threshold_lengths": self.ribbon_exposure_threshold_lengths,
            "ribbon_exposure_transition_lengths": self.ribbon_exposure_transition_lengths,
            "ribbon_tension_distance_m": self.ribbon_tension_distance_m,
            "ribbon_tension_bias_s": self.ribbon_tension_bias_s,
        }
        for name, value in scalar_values.items():
            _require_finite(name, value)
        for name, value in optional_values.items():
            if value is not None:
                _require_finite(name, value)

        if self.mass_kg <= 0:
            raise ValueError("mass_kg must be positive")
        if self.cx0_kg_m < 0 or self.cz_kg_m < 0:
            raise ValueError("drag coefficients must be non-negative")
        if self.cx1_kg_s_m2 != 0:
            raise ValueError("cx1_kg_s_m2 is fixed at zero in the current model")
        if self.ribbon_tension_time_s < 0:
            raise ValueError("ribbon_tension_time_s must be non-negative")
        if self.ribbon_transition_duration_s <= 0:
            raise ValueError("ribbon_transition_duration_s must be positive")
        if self.ribbon_deployment_efficiency is not None and self.ribbon_deployment_efficiency <= 0:
            raise ValueError("ribbon_deployment_efficiency must be positive when supplied")
        if self.ribbon_length_m <= 0:
            raise ValueError("ribbon_length_m must be positive")
        exposure_values = (self.ribbon_exposure_threshold_lengths, self.ribbon_exposure_transition_lengths)
        if any(value is not None for value in exposure_values):
            if any(value is None for value in exposure_values):
                raise ValueError("both ribbon exposure parameters must be supplied together")
            if self.ribbon_exposure_threshold_lengths < 0 or self.ribbon_exposure_transition_lengths <= 0:
                raise ValueError("ribbon exposure threshold must be non-negative and transition positive")
        timing_values = (self.ribbon_tension_distance_m, self.ribbon_tension_bias_s)
        if any(value is not None for value in timing_values):
            if any(value is None for value in timing_values):
                raise ValueError("both speed-dependent tension parameters must be supplied together")
            if self.ribbon_tension_distance_m < 0:
                raise ValueError("ribbon_tension_distance_m must be non-negative")
        deployment_laws = (
            self.ribbon_deployment_efficiency is not None,
            self.ribbon_exposure_threshold_lengths is not None,
            self.ribbon_tension_distance_m is not None,
        )
        if sum(deployment_laws) > 1:
            raise ValueError("ribbon deployment parameterizations are mutually exclusive")
        if not 0 < self.horizontal_baseline_drag_fraction <= 1:
            raise ValueError("horizontal_baseline_drag_fraction must be in (0, 1]")
        if not 0 < self.vertical_baseline_drag_fraction <= 1:
            raise ValueError("vertical_baseline_drag_fraction must be in (0, 1]")


@dataclass(frozen=True)
class DropInput:
    """Known release condition for one drop."""

    height_m: float
    speed_x_mps: float
    speed_y_mps: float = 0.0
    speed_z_mps: float = 0.0
    wind_x_mps: float = 0.0
    wind_y_mps: float = 0.0
    wind_z_mps: float = 0.0
    release_x_m: float = 0.0
    release_y_m: float = 0.0

    def validate(self) -> None:
        for name, value in vars(self).items():
            _require_finite(name, value)
        if self.height_m <= 0:
            raise ValueError("height_m must be positive")


@dataclass(frozen=True)
class DropResult:
    """Touchdown prediction and integration status."""

    landing_x_m: float
    landing_y_m: float
    flight_time_s: float
    impact_speed_mps: float
    impact_vx_mps: float
    impact_vy_mps: float
    impact_vz_mps: float
    deployed: bool
    success: bool
    message: str


def ribbon_drag_fraction(time_s: float, params: BombParameters, baseline_fraction: float) -> float:
    """Legacy time-only effective drag fraction.

    New fits use the speed-dependent deployment state instead.  This function
    remains public for reading and plotting older fit result files.
    """

    logit_slope = 2.0 * np.log(9.0) / params.ribbon_transition_duration_s
    scaled_time = np.clip(logit_slope * (max(time_s, 0.0) - params.ribbon_tension_time_s), -60.0, 60.0)
    ribbon_fraction = 1.0 / (1.0 + np.exp(-scaled_time))
    return float(baseline_fraction + (1.0 - baseline_fraction) * ribbon_fraction)


def ribbon_tension_time_from_release(drop: DropInput, params: BombParameters) -> float:
    """Return the speed-dependent tension time using release horizontal airflow."""

    if params.ribbon_tension_distance_m is None:
        return params.ribbon_tension_time_s
    relative_xy_speed = float(np.hypot(drop.speed_x_mps - drop.wind_x_mps, drop.speed_y_mps - drop.wind_y_mps))
    return max(0.0, params.ribbon_tension_distance_m / max(relative_xy_speed, 0.1) + params.ribbon_tension_bias_s)


def _drag_fraction_at_tension_time(
    time_s: float, tension_time_s: float, transition_duration_s: float, baseline_fraction: float
) -> float:
    logit_slope = 2.0 * np.log(9.0) / transition_duration_s
    scaled_time = np.clip(logit_slope * (max(time_s, 0.0) - tension_time_s), -60.0, 60.0)
    ribbon_fraction = 1.0 / (1.0 + np.exp(-scaled_time))
    return float(baseline_fraction + (1.0 - baseline_fraction) * ribbon_fraction)


def deployment_fraction_for_constant_airspeed(
    time_s: float | np.ndarray, params: BombParameters, airspeed_mps: float
) -> np.ndarray:
    """Ribbon deployment fraction for a constant relative-air speed.

    This closed form is used only for diagnostics and plots.  The production
    two-segment predictor uses the corresponding tension time as a sharp
    switch; archived models evaluate their deployment state numerically.
    """

    values = np.asarray(time_s, dtype=float)
    if params.ribbon_tension_distance_m is not None:
        tension_time_s = max(
            0.0,
            params.ribbon_tension_distance_m / max(float(airspeed_mps), 0.1)
            + params.ribbon_tension_bias_s,
        )
        slope = 2.0 * np.log(9.0) / params.ribbon_transition_duration_s
        return 1.0 / (
            1.0
            + np.exp(
                -np.clip(
                    slope * (np.maximum(values, 0.0) - tension_time_s),
                    -60.0,
                    60.0,
                )
            )
        )
    if params.ribbon_exposure_threshold_lengths is not None:
        exposure = np.maximum(values, 0.0) * max(float(airspeed_mps), 0.0) / params.ribbon_length_m
        slope = 2.0 * np.log(9.0) / params.ribbon_exposure_transition_lengths
        return 1.0 / (1.0 + np.exp(-np.clip(slope * (exposure - params.ribbon_exposure_threshold_lengths), -60.0, 60.0)))
    if params.ribbon_deployment_efficiency is None:
        return np.asarray(
            [
                (ribbon_drag_fraction(float(t), params, 0.0))
                for t in np.atleast_1d(values)
            ],
            dtype=float,
        ).reshape(values.shape)
    elapsed = np.maximum(values, 0.0)
    rate = params.ribbon_deployment_efficiency * max(float(airspeed_mps), 0.0) / params.ribbon_length_m
    return 1.0 - np.exp(-rate * elapsed)


def _drag_fraction_from_deployment(deployment: float, baseline_fraction: float) -> float:
    return float(baseline_fraction + (1.0 - baseline_fraction) * np.clip(deployment, 0.0, 1.0))


def _flight_rhs(params: BombParameters, wind: np.ndarray, tension_time_s: float):
    def rhs(time_s: float, state: np.ndarray) -> np.ndarray:
        velocity = state[3:6]
        relative_velocity = velocity - wind
        horizontal_relative = relative_velocity[:2]
        horizontal_speed = float(np.linalg.norm(horizontal_relative))
        if params.ribbon_tension_distance_m is not None:
            horizontal_drag_fraction = _drag_fraction_at_tension_time(
                time_s, tension_time_s, params.ribbon_transition_duration_s,
                params.horizontal_baseline_drag_fraction,
            )
            vertical_drag_fraction = _drag_fraction_at_tension_time(
                time_s, tension_time_s, params.ribbon_transition_duration_s,
                params.vertical_baseline_drag_fraction,
            )
            deployment_rate = 0.0
        elif params.ribbon_exposure_threshold_lengths is not None:
            exposure = max(float(state[6]), 0.0)
            exposure_rate = float(np.linalg.norm(relative_velocity)) / params.ribbon_length_m
            slope = 2.0 * np.log(9.0) / params.ribbon_exposure_transition_lengths
            deployment = 1.0 / (1.0 + np.exp(-np.clip(slope * (exposure - params.ribbon_exposure_threshold_lengths), -60.0, 60.0)))
            horizontal_drag_fraction = _drag_fraction_from_deployment(
                deployment, params.horizontal_baseline_drag_fraction
            )
            vertical_drag_fraction = _drag_fraction_from_deployment(
                deployment, params.vertical_baseline_drag_fraction
            )
            deployment_rate = exposure_rate
        elif params.ribbon_deployment_efficiency is None:
            horizontal_drag_fraction = ribbon_drag_fraction(
                time_s, params, params.horizontal_baseline_drag_fraction
            )
            vertical_drag_fraction = ribbon_drag_fraction(
                time_s, params, params.vertical_baseline_drag_fraction
            )
            deployment_rate = 0.0
        else:
            deployment = float(np.clip(state[6], 0.0, 1.0))
            airspeed = float(np.linalg.norm(relative_velocity))
            deployment_rate = (
                params.ribbon_deployment_efficiency
                * airspeed
                / params.ribbon_length_m
                * (1.0 - deployment)
            )
            horizontal_drag_fraction = _drag_fraction_from_deployment(
                deployment, params.horizontal_baseline_drag_fraction
            )
            vertical_drag_fraction = _drag_fraction_from_deployment(
                deployment, params.vertical_baseline_drag_fraction
            )

        # Isotropic horizontal drag: valid for any heading and wind direction.
        horizontal_accel = -(
            horizontal_drag_fraction
            * params.cx0_kg_m
            * horizontal_speed
            / params.mass_kg
            * horizontal_relative
        )

        # Vertical drag is based on vertical air-relative velocity.  This is the
        # direct numerical counterpart of m dv/dt = mg - Cz v^2.
        vertical_relative = float(relative_velocity[2])
        vertical_accel = -GRAVITY_MPS2 - (
            vertical_drag_fraction * params.cz_kg_m / params.mass_kg
        ) * abs(vertical_relative) * vertical_relative
        return np.array(
            [
                velocity[0], velocity[1], velocity[2],
                horizontal_accel[0], horizontal_accel[1], vertical_accel,
                deployment_rate,
            ]
        )

    return rhs


def _ground_event(_: float, state: np.ndarray) -> float:
    return float(state[2])


_ground_event.terminal = True
_ground_event.direction = -1.0


def _integrate_until_ground(rhs, initial: np.ndarray, start_time_s: float, max_time_s: float):
    return solve_ivp(
        rhs,
        (start_time_s, max_time_s),
        initial,
        events=_ground_event,
        rtol=1e-8,
        atol=1e-10,
        max_step=0.02,
    )


def _log_cosh(value: float) -> float:
    """Stable log(cosh(value)) for the vertical displacement formula."""

    magnitude = abs(value)
    return magnitude + np.log1p(np.exp(-2.0 * magnitude)) - np.log(2.0)


def _vertical_propagate(down_speed_mps: float, drag_per_mass: float, duration_s: float) -> tuple[float, float]:
    """Return downward speed and downward distance after one constant-drag segment."""

    if duration_s <= 0:
        return down_speed_mps, 0.0
    if drag_per_mass <= 1e-12:
        return down_speed_mps + GRAVITY_MPS2 * duration_s, down_speed_mps * duration_s + 0.5 * GRAVITY_MPS2 * duration_s**2
    terminal = np.sqrt(GRAVITY_MPS2 / drag_per_mass)
    alpha = np.sqrt(GRAVITY_MPS2 * drag_per_mass)
    ratio = down_speed_mps / terminal
    if ratio < 0.0:
        # For upward motion (negative downward speed), gravity and quadratic
        # drag both accelerate the payload downward: du/dt = g + k*u^2.
        # Propagate that tangent branch to the apex, then continue on the
        # standard downward tanh branch.
        phase = np.arctan(ratio)
        time_to_apex = -phase / alpha
        if duration_s <= time_to_apex:
            end_phase = phase + alpha * duration_s
            end_speed = terminal * np.tan(end_phase)
            distance = (np.log(np.cos(phase)) - np.log(np.cos(end_phase))) / drag_per_mass
            return float(end_speed), float(distance)
        distance_to_apex = np.log(np.cos(phase)) / drag_per_mass
        end_speed, distance_after_apex = _vertical_propagate(
            0.0, drag_per_mass, duration_s - time_to_apex
        )
        return end_speed, float(distance_to_apex + distance_after_apex)
    if ratio < 1.0:
        phase = np.arctanh(np.clip(ratio, -1.0 + 1e-12, 1.0 - 1e-12))
        end_phase = phase + alpha * duration_s
        end_speed = terminal * np.tanh(end_phase)
        distance = (_log_cosh(end_phase) - _log_cosh(phase)) / drag_per_mass
        return float(end_speed), float(distance)
    if ratio == 1.0:
        return float(terminal), float(terminal * duration_s)
    # After the coefficient switches upward, the incoming speed can exceed the
    # new terminal speed.  The coth branch is the exact continuation.
    phase = 0.5 * np.log((ratio + 1.0) / (ratio - 1.0))
    end_phase = phase + alpha * duration_s
    end_speed = terminal / np.tanh(end_phase)
    distance = (np.log(np.sinh(end_phase)) - np.log(np.sinh(phase))) / drag_per_mass
    return float(end_speed), float(distance)


def _vertical_time_for_distance(down_speed_mps: float, drag_per_mass: float, distance_m: float) -> float:
    """Inverse of ``_vertical_propagate`` for a positive downward distance."""

    if distance_m <= 0:
        return 0.0
    if drag_per_mass <= 1e-12:
        return float((-down_speed_mps + np.sqrt(down_speed_mps**2 + 2.0 * GRAVITY_MPS2 * distance_m)) / GRAVITY_MPS2)
    terminal = np.sqrt(GRAVITY_MPS2 / drag_per_mass)
    alpha = np.sqrt(GRAVITY_MPS2 * drag_per_mass)
    ratio = down_speed_mps / terminal
    if ratio < 0.0:
        phase = np.arctan(ratio)
        time_to_apex = -phase / alpha
        upward_distance = -np.log(np.cos(phase)) / drag_per_mass
        return float(
            time_to_apex
            + _vertical_time_for_distance(0.0, drag_per_mass, distance_m + upward_distance)
        )
    if ratio < 1.0:
        phase = np.arctanh(np.clip(ratio, -1.0 + 1e-12, 1.0 - 1e-12))
        end_phase = np.arccosh(np.cosh(phase) * np.exp(drag_per_mass * distance_m))
        return float((end_phase - phase) / alpha)
    if ratio == 1.0:
        return float(distance_m / terminal)
    phase = 0.5 * np.log((ratio + 1.0) / (ratio - 1.0))
    end_phase = np.arcsinh(np.sinh(phase) * np.exp(drag_per_mass * distance_m))
    return float((end_phase - phase) / alpha)


def _horizontal_propagate(relative_velocity: np.ndarray, drag_per_mass: float, duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form horizontal relative velocity and displacement for quadratic drag."""

    speed = float(np.linalg.norm(relative_velocity))
    if duration_s <= 0 or speed <= 1e-12:
        return relative_velocity.copy(), relative_velocity * duration_s
    if drag_per_mass <= 1e-12:
        return relative_velocity.copy(), relative_velocity * duration_s
    scale = 1.0 + drag_per_mass * speed * duration_s
    return relative_velocity / scale, relative_velocity * (np.log(scale) / (drag_per_mass * speed))


def _timeout_result(*, deployed: bool, max_flight_time_s: float) -> DropResult:
    return DropResult(
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        deployed=deployed,
        success=False,
        message=f"touchdown not reached before max_flight_time_s={max_flight_time_s:g}",
    )


def _predict_piecewise_analytic(
    drop: DropInput, params: BombParameters, max_flight_time_s: float
) -> DropResult:
    """Production v4 predictor: two exact constant-drag segments, no vertical wind."""

    tension_time = ribbon_tension_time_from_release(drop, params)
    horizontal_relative_0 = np.array([drop.speed_x_mps - drop.wind_x_mps, drop.speed_y_mps - drop.wind_y_mps], dtype=float)
    horizontal_wind = np.array([drop.wind_x_mps, drop.wind_y_mps], dtype=float)
    down_speed_0 = -drop.speed_z_mps
    k_h0 = params.horizontal_baseline_drag_fraction * params.cx0_kg_m / params.mass_kg
    k_z0 = params.vertical_baseline_drag_fraction * params.cz_kg_m / params.mass_kg
    k_h1 = params.cx0_kg_m / params.mass_kg
    k_z1 = params.cz_kg_m / params.mass_kg

    first_duration = min(tension_time, max_flight_time_s)
    down_speed_at_switch, down_distance_before_switch = _vertical_propagate(
        down_speed_0, k_z0, first_duration
    )
    if down_distance_before_switch >= drop.height_m:
        flight_time = _vertical_time_for_distance(down_speed_0, k_z0, drop.height_m)
        relative_final, relative_displacement = _horizontal_propagate(horizontal_relative_0, k_h0, flight_time)
        impact_down_speed, _ = _vertical_propagate(down_speed_0, k_z0, flight_time)
        deployed = False
    else:
        if tension_time >= max_flight_time_s:
            return _timeout_result(
                deployed=tension_time <= max_flight_time_s,
                max_flight_time_s=max_flight_time_s,
            )
        remaining_height = drop.height_m - down_distance_before_switch
        second_duration = _vertical_time_for_distance(down_speed_at_switch, k_z1, remaining_height)
        flight_time = tension_time + second_duration
        if flight_time > max_flight_time_s:
            return _timeout_result(deployed=True, max_flight_time_s=max_flight_time_s)
        relative_at_switch, first_relative_displacement = _horizontal_propagate(horizontal_relative_0, k_h0, tension_time)
        relative_final, second_relative_displacement = _horizontal_propagate(relative_at_switch, k_h1, second_duration)
        relative_displacement = first_relative_displacement + second_relative_displacement
        impact_down_speed, _ = _vertical_propagate(down_speed_at_switch, k_z1, second_duration)
        deployed = True

    landing_xy = np.array([drop.release_x_m, drop.release_y_m]) + horizontal_wind * flight_time + relative_displacement
    impact_velocity = np.array([relative_final[0] + drop.wind_x_mps, relative_final[1] + drop.wind_y_mps, -impact_down_speed])
    return DropResult(
        landing_x_m=float(landing_xy[0] + params.landing_bias_x_m),
        landing_y_m=float(landing_xy[1] + params.landing_bias_y_m),
        flight_time_s=float(flight_time + params.time_measurement_bias_s),
        impact_speed_mps=float(np.linalg.norm(impact_velocity)),
        impact_vx_mps=float(impact_velocity[0]),
        impact_vy_mps=float(impact_velocity[1]),
        impact_vz_mps=float(impact_velocity[2]),
        deployed=deployed,
        success=True,
        message="ok (piecewise analytic; vertical wind ignored)",
    )


def predict_landing(
    drop: DropInput,
    params: BombParameters,
    *,
    max_flight_time_s: float = 60.0,
) -> DropResult:
    """Predict touchdown for one release condition.

    Bottle drag acts immediately.  Current speed-dependent tension parameters
    use two exact constant-drag segments; archived deployment laws fall back to
    numerical integration. ``max_flight_time_s`` is a failure guard and never
    truncates a successful trajectory.
    """

    drop.validate()
    params.validate()
    _require_finite("max_flight_time_s", max_flight_time_s)
    if max_flight_time_s <= 0:
        raise ValueError("max_flight_time_s must be positive")

    if params.ribbon_tension_distance_m is not None:
        return _predict_piecewise_analytic(drop, params, max_flight_time_s)

    if solve_ivp is None:
        raise RuntimeError(
            "SciPy could not be imported. Install mutually compatible NumPy/SciPy "
            "versions before using an archived numerical deployment model."
        ) from _SCIPY_IMPORT_ERROR

    initial = np.array(
        [
            drop.release_x_m,
            drop.release_y_m,
            drop.height_m,
            drop.speed_x_mps,
            drop.speed_y_mps,
            drop.speed_z_mps,
            0.0,
        ],
        dtype=float,
    )
    wind = np.array([drop.wind_x_mps, drop.wind_y_mps, drop.wind_z_mps], dtype=float)
    tension_time_s = ribbon_tension_time_from_release(drop, params)
    solution = _integrate_until_ground(_flight_rhs(params, wind, tension_time_s), initial, 0.0, max_flight_time_s)
    if not solution.t_events[0].size:
        return _timeout_result(deployed=True, max_flight_time_s=max_flight_time_s)
    landing = solution.y_events[0][0]
    time_s = float(solution.t_events[0][0])
    return _result_from_state(landing, time_s, params, deployed=True, message="ok")


def _result_from_state(state: np.ndarray, physical_time_s: float, params: BombParameters, *, deployed: bool, message: str) -> DropResult:
    speed = float(np.linalg.norm(state[3:6]))
    return DropResult(
        landing_x_m=float(state[0] + params.landing_bias_x_m),
        landing_y_m=float(state[1] + params.landing_bias_y_m),
        flight_time_s=float(physical_time_s + params.time_measurement_bias_s),
        impact_speed_mps=speed,
        impact_vx_mps=float(state[3]),
        impact_vy_mps=float(state[4]),
        impact_vz_mps=float(state[5]),
        deployed=deployed,
        success=True,
        message=message,
    )


if __name__ == "__main__":
    # Small self-contained example; it is intentionally not tied to the guidance simulator.
    example = DropInput(height_m=30.0, speed_x_mps=13.5, wind_x_mps=2.0, wind_y_mps=-1.0)
    print(predict_landing(example, BombParameters()))
