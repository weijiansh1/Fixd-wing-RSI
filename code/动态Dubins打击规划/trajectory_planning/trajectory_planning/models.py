"""Shared input models for trajectory planning and terminal guidance."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence, TypeAlias

import numpy as np


VectorLike: TypeAlias = Sequence[float] | np.ndarray


def as_vector2(value: VectorLike, *, name: str) -> tuple[float, float]:
    """Validate and copy a two-dimensional finite vector."""
    array = np.asarray(value, dtype=float)
    if array.shape != (2,):
        raise ValueError(f"{name} must have shape (2,), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return float(array[0]), float(array[1])


def finite_float(value: float, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class Pose2D:
    """Planar position and heading in an east-north world frame."""

    x_m: float
    y_m: float
    heading_rad: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x_m", finite_float(self.x_m, name="x_m"))
        object.__setattr__(self, "y_m", finite_float(self.y_m, name="y_m"))
        object.__setattr__(
            self,
            "heading_rad",
            finite_float(self.heading_rad, name="heading_rad"),
        )

    @classmethod
    def from_array(cls, pose: Sequence[float] | np.ndarray) -> "Pose2D":
        array = np.asarray(pose, dtype=float)
        if array.shape != (3,) or not np.all(np.isfinite(array)):
            raise ValueError("pose must be a finite vector with shape (3,)")
        return cls(float(array[0]), float(array[1]), float(array[2]))

    @property
    def position_m(self) -> tuple[float, float]:
        return self.x_m, self.y_m

    def as_array(self) -> np.ndarray:
        return np.array([self.x_m, self.y_m, self.heading_rad], dtype=float)


@dataclass(frozen=True, slots=True)
class PlanarVehicleState:
    """Validated two-dimensional state consumed by the planning core.

    External callers should normally build a three-dimensional
    :class:`PlanningRequest` from ``contracts.py`` and let its adapter construct
    this reduced state.
    """

    position_m: VectorLike
    heading_rad: float
    speed_mps: float | None = None
    altitude_m: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "position_m",
            as_vector2(self.position_m, name="position_m"),
        )
        object.__setattr__(
            self,
            "heading_rad",
            finite_float(self.heading_rad, name="heading_rad"),
        )
        if self.speed_mps is not None:
            speed = finite_float(self.speed_mps, name="speed_mps")
            if speed < 0.0:
                raise ValueError("speed_mps must be non-negative")
            object.__setattr__(self, "speed_mps", speed)
        if self.altitude_m is not None:
            object.__setattr__(
                self,
                "altitude_m",
                finite_float(self.altitude_m, name="altitude_m"),
            )

    @property
    def pose(self) -> Pose2D:
        return Pose2D(*self.position_m, self.heading_rad)
