"""Bounded-curvature Dubins path generation and sampling."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal

import numpy as np

from .models import Pose2D


PathFamily = Literal["LSL", "RSR", "LSR", "RSL", "RLR", "LRL"]
PATH_FAMILIES: tuple[PathFamily, ...] = ("LSL", "RSR", "LSR", "RSL", "RLR", "LRL")
_EPS = 1e-10


def mod2pi(angle_rad: float) -> float:
    return float(angle_rad % (2.0 * math.pi))


def angle_difference(angle_rad: float, reference_rad: float) -> float:
    """Return the signed shortest difference ``angle - reference``."""
    return float(
        math.atan2(
            math.sin(angle_rad - reference_rad),
            math.cos(angle_rad - reference_rad),
        )
    )


@dataclass(frozen=True, slots=True)
class SampledPath:
    """Polyline representation of a Dubins path."""

    positions_m: np.ndarray
    headings_rad: np.ndarray
    arc_lengths_m: np.ndarray

    def __post_init__(self) -> None:
        positions = np.array(self.positions_m, dtype=float, copy=True)
        headings = np.array(self.headings_rad, dtype=float, copy=True)
        arc_lengths = np.array(self.arc_lengths_m, dtype=float, copy=True)
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("positions_m must have shape (n, 2)")
        if headings.shape != (len(positions),) or arc_lengths.shape != (
            len(positions),
        ):
            raise ValueError("sample arrays must have the same length")
        if len(positions) == 0 or not np.all(np.isfinite(positions)):
            raise ValueError("sampled path must contain finite positions")
        if not np.all(np.isfinite(headings)) or not np.all(np.isfinite(arc_lengths)):
            raise ValueError("sampled headings and arc lengths must be finite")
        if np.any(np.diff(arc_lengths) < -_EPS):
            raise ValueError("arc_lengths_m must be non-decreasing")
        positions.setflags(write=False)
        headings.setflags(write=False)
        arc_lengths.setflags(write=False)
        object.__setattr__(self, "positions_m", positions)
        object.__setattr__(self, "headings_rad", headings)
        object.__setattr__(self, "arc_lengths_m", arc_lengths)

    @property
    def length_m(self) -> float:
        return float(self.arc_lengths_m[-1])

    def nearest_index(self, position_m: tuple[float, float] | np.ndarray) -> int:
        position = np.asarray(position_m, dtype=float)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must be a finite vector with shape (2,)")
        return int(np.argmin(np.linalg.norm(self.positions_m - position, axis=1)))

    def remaining_length_m(self, position_m: tuple[float, float] | np.ndarray) -> float:
        index = self.nearest_index(position_m)
        return float(self.length_m - self.arc_lengths_m[index])


@dataclass(frozen=True, slots=True)
class DubinsPath:
    """One feasible three-segment Dubins path."""

    family: PathFamily
    segment_lengths_m: tuple[float, float, float]
    start: Pose2D
    goal: Pose2D
    min_turn_radius_m: float

    def __post_init__(self) -> None:
        if self.family not in PATH_FAMILIES:
            raise ValueError(f"unsupported Dubins family: {self.family}")
        radius = float(self.min_turn_radius_m)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("min_turn_radius_m must be positive and finite")
        lengths = tuple(float(value) for value in self.segment_lengths_m)
        if len(lengths) != 3 or any(
            not math.isfinite(value) or value < 0.0 for value in lengths
        ):
            raise ValueError("segment lengths must be three finite non-negative values")
        object.__setattr__(self, "min_turn_radius_m", radius)
        object.__setattr__(self, "segment_lengths_m", lengths)

    @property
    def length_m(self) -> float:
        return float(sum(self.segment_lengths_m))

    @property
    def total_turn_angle_rad(self) -> float:
        return float(
            sum(
                length / self.min_turn_radius_m
                for mode, length in zip(self.family, self.segment_lengths_m)
                if mode != "S"
            )
        )

    @property
    def max_curvature_1pm(self) -> float:
        return 1.0 / self.min_turn_radius_m

    def as_legacy_tuple(self) -> tuple[str, float, float, float]:
        return self.family, *self.segment_lengths_m

    def sample(self, step_m: float = 0.5) -> SampledPath:
        step = float(step_m)
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError("step_m must be positive and finite")

        x, y, heading = self.start.x_m, self.start.y_m, self.start.heading_rad
        positions = [[x, y]]
        headings = [heading]
        arc_lengths = [0.0]
        travelled = 0.0

        for mode, segment_length in zip(self.family, self.segment_lengths_m):
            remaining = segment_length
            while remaining > _EPS:
                distance = min(step, remaining)
                x, y, heading = _advance(
                    x,
                    y,
                    heading,
                    mode,
                    distance,
                    self.min_turn_radius_m,
                )
                travelled += distance
                remaining -= distance
                positions.append([x, y])
                headings.append(heading)
                arc_lengths.append(travelled)

        position_error = math.hypot(x - self.goal.x_m, y - self.goal.y_m)
        heading_error = abs(angle_difference(heading, self.goal.heading_rad))
        tolerance = max(1e-7, self.min_turn_radius_m * 1e-9)
        if position_error > tolerance or heading_error > 1e-8:
            raise RuntimeError(
                "Dubins propagation did not reach its goal: "
                f"position error={position_error:.3e}, heading error={heading_error:.3e}"
            )
        positions[-1] = [self.goal.x_m, self.goal.y_m]
        headings[-1] = self.goal.heading_rad
        arc_lengths[-1] = self.length_m
        return SampledPath(
            np.asarray(positions), np.asarray(headings), np.asarray(arc_lengths)
        )


def _advance(
    x_m: float,
    y_m: float,
    heading_rad: float,
    mode: str,
    distance_m: float,
    radius_m: float,
) -> tuple[float, float, float]:
    if mode == "S":
        return (
            x_m + distance_m * math.cos(heading_rad),
            y_m + distance_m * math.sin(heading_rad),
            heading_rad,
        )
    if mode == "L":
        new_heading = heading_rad + distance_m / radius_m
        return (
            x_m + radius_m * (math.sin(new_heading) - math.sin(heading_rad)),
            y_m + radius_m * (math.cos(heading_rad) - math.cos(new_heading)),
            new_heading,
        )
    if mode == "R":
        new_heading = heading_rad - distance_m / radius_m
        return (
            x_m + radius_m * (math.sin(heading_rad) - math.sin(new_heading)),
            y_m + radius_m * (math.cos(new_heading) - math.cos(heading_rad)),
            new_heading,
        )
    raise ValueError(f"invalid segment mode: {mode}")


def _lsl(
    alpha: float, beta: float, distance: float
) -> tuple[float, float, float] | None:
    value = (
        distance**2
        + 2.0
        - 2.0 * math.cos(alpha - beta)
        + 2.0 * distance * (math.sin(alpha) - math.sin(beta))
    )
    if value < -_EPS:
        return None
    straight = math.sqrt(max(0.0, value))
    first = mod2pi(
        math.atan2(
            math.cos(beta) - math.cos(alpha),
            distance + math.sin(alpha) - math.sin(beta),
        )
        - alpha
    )
    third = mod2pi(beta - alpha - first)
    return first, straight, third


def _rsr(
    alpha: float, beta: float, distance: float
) -> tuple[float, float, float] | None:
    value = (
        distance**2
        + 2.0
        - 2.0 * math.cos(alpha - beta)
        - 2.0 * distance * (math.sin(alpha) - math.sin(beta))
    )
    if value < -_EPS:
        return None
    straight = math.sqrt(max(0.0, value))
    first = mod2pi(
        alpha
        - math.atan2(
            math.cos(alpha) - math.cos(beta),
            distance - math.sin(alpha) + math.sin(beta),
        )
    )
    third = mod2pi(-beta + alpha - first)
    return first, straight, third


def _lsr(
    alpha: float, beta: float, distance: float
) -> tuple[float, float, float] | None:
    value = (
        distance**2
        - 2.0
        + 2.0 * math.cos(alpha - beta)
        + 2.0 * distance * (math.sin(alpha) + math.sin(beta))
    )
    if value < -_EPS:
        return None
    straight = math.sqrt(max(0.0, value))
    auxiliary = math.atan2(
        -math.cos(alpha) - math.cos(beta), distance + math.sin(alpha) + math.sin(beta)
    ) - math.atan2(-2.0, straight)
    return mod2pi(-alpha + auxiliary), straight, mod2pi(-beta + auxiliary)


def _rsl(
    alpha: float, beta: float, distance: float
) -> tuple[float, float, float] | None:
    value = (
        distance**2
        - 2.0
        + 2.0 * math.cos(alpha - beta)
        - 2.0 * distance * (math.sin(alpha) + math.sin(beta))
    )
    if value < -_EPS:
        return None
    straight = math.sqrt(max(0.0, value))
    auxiliary = math.atan2(
        math.cos(alpha) + math.cos(beta), distance - math.sin(alpha) - math.sin(beta)
    ) - math.atan2(2.0, straight)
    return mod2pi(alpha - auxiliary), straight, mod2pi(beta - auxiliary)


def _rlr(
    alpha: float, beta: float, distance: float
) -> tuple[float, float, float] | None:
    value = (
        6.0
        - distance**2
        + 2.0 * math.cos(alpha - beta)
        + 2.0 * distance * (math.sin(alpha) - math.sin(beta))
    ) / 8.0
    if abs(value) > 1.0 + _EPS:
        return None
    middle = mod2pi(2.0 * math.pi - math.acos(np.clip(value, -1.0, 1.0)))
    first = mod2pi(
        alpha
        - math.atan2(
            math.cos(alpha) - math.cos(beta),
            distance - math.sin(alpha) + math.sin(beta),
        )
        + middle / 2.0
    )
    return first, middle, mod2pi(alpha - beta - first + middle)


def _lrl(
    alpha: float, beta: float, distance: float
) -> tuple[float, float, float] | None:
    value = (
        6.0
        - distance**2
        + 2.0 * math.cos(alpha - beta)
        + 2.0 * distance * (-math.sin(alpha) + math.sin(beta))
    ) / 8.0
    if abs(value) > 1.0 + _EPS:
        return None
    middle = mod2pi(2.0 * math.pi - math.acos(np.clip(value, -1.0, 1.0)))
    first = mod2pi(
        -alpha
        - math.atan2(
            math.cos(alpha) - math.cos(beta),
            distance + math.sin(alpha) - math.sin(beta),
        )
        + middle / 2.0
    )
    return first, middle, mod2pi(beta - alpha - first + middle)


_SOLVERS: dict[
    PathFamily, Callable[[float, float, float], tuple[float, float, float] | None]
] = {
    "LSL": _lsl,
    "RSR": _rsr,
    "LSR": _lsr,
    "RSL": _rsl,
    "RLR": _rlr,
    "LRL": _lrl,
}


def enumerate_dubins_paths(
    start: Pose2D,
    goal: Pose2D,
    min_turn_radius_m: float,
    family: PathFamily | None = None,
) -> tuple[DubinsPath, ...]:
    """Return every feasible Dubins family for two boundary poses."""
    radius = float(min_turn_radius_m)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("min_turn_radius_m must be positive and finite")
    if family is not None and family not in _SOLVERS:
        raise ValueError(f"unsupported Dubins family: {family}")

    delta_x = goal.x_m - start.x_m
    delta_y = goal.y_m - start.y_m
    distance_m = math.hypot(delta_x, delta_y)
    bearing = math.atan2(delta_y, delta_x)
    normalized_distance = distance_m / radius
    alpha = mod2pi(start.heading_rad - bearing)
    beta = mod2pi(goal.heading_rad - bearing)
    families = (family,) if family is not None else PATH_FAMILIES

    paths: list[DubinsPath] = []
    for name in families:
        normalized_segments = _SOLVERS[name](alpha, beta, normalized_distance)
        if normalized_segments is None:
            continue
        paths.append(
            DubinsPath(
                family=name,
                segment_lengths_m=tuple(
                    value * radius for value in normalized_segments
                ),
                start=start,
                goal=goal,
                min_turn_radius_m=radius,
            )
        )
    return tuple(paths)


def shortest_dubins_path(
    start: Pose2D,
    goal: Pose2D,
    min_turn_radius_m: float,
    family: PathFamily | None = None,
) -> DubinsPath | None:
    paths = enumerate_dubins_paths(start, goal, min_turn_radius_m, family)
    return min(paths, key=lambda path: path.length_m) if paths else None
