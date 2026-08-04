"""投弹点接口：本包与投弹模拟包之间的接缝。

分包边界就在这里。本包负责**几何**：把提前量向量换算成释放点、判断飞机何时
到达它、门控投放。投弹模拟包负责**弹道**：只回答提前量。

.. code-block:: text

    ┌──────────────────────────────┐   ReleaseCondition    ┌────────────────────┐
    │  trajectory_planning         │ ────────────────────► │ 投弹模拟包          │
    │  规划 / 制导 / 任务状态机     │                       │ 只算提前量          │
    │                              │ ◄──────────────────── │                    │
    └──────────────────────────────┘      ReleaseLead      └────────────────────┘

    displacement  = longitudinal_m * d + lateral_m * left(d)
    release_point = target_at_impact - displacement          ← 本包完成

接缝按**字段名与单位**定义，不按类型定义：本包只读取 ``ReleaseLead`` 的
``longitudinal_m``、``lateral_m``、``flight_time_s``、``valid``、``reasons``，
提供方不需要 import 本包，本包也不 import 提供方。两个包可以各自独立安装、
独立测试、独立交付。

本模块自带两个内置实现，使本包在没有任何弹道包的情况下也能运行和测试：

* :class:`VacuumLeadProvider` —— 无阻力真空弹道，仅用于演示和单元测试；
* :class:`ConstantLeadProvider` —— 固定提前量，用于台架和回归测试。

**两者都不得用于真实投放。** 生产环境必须接入标定过的弹道模型。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Protocol, runtime_checkable

import numpy as np

from .contracts import (
    PlanningRequest,
    PositionENU,
    ResolvedTarget,
    TargetSource,
    _finite,
)


GRAVITY_MPS2 = 9.80665

_DIRECTION_EPSILON = 1e-9


def unit_direction(direction_xy) -> tuple[float, float]:
    """校验并归一化水平方向向量。"""
    direction = np.asarray(direction_xy, dtype=float)
    if direction.shape != (2,) or not np.all(np.isfinite(direction)):
        raise ValueError("direction_xy must be a finite 2-vector")
    norm = float(np.linalg.norm(direction))
    if norm <= _DIRECTION_EPSILON:
        raise ValueError("direction_xy must be non-zero")
    return float(direction[0] / norm), float(direction[1] / norm)


# ----------------------------------------------------------------------------
# 接缝类型
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReleaseCondition:
    """送往提前量提供方的释放条件（接缝输入）。

    坐标为 ENU：``x=东``、``y=北``、``z=上``；风是世界系中的**去向**速度。

    ``ground_speed_mps`` 必须是地速：弹体继承的是飞机对地速度，不是空速。
    ``direction_xy`` 是水平地速航迹方向，同样不是机体航向——有偏流时两者不同。
    """

    height_m: float
    ground_speed_mps: float
    direction_xy: tuple[float, float]
    wind_xy_mps: tuple[float, float] = (0.0, 0.0)
    vertical_speed_mps: float = 0.0

    def __post_init__(self) -> None:
        for name in ("height_m", "ground_speed_mps", "vertical_speed_mps"):
            object.__setattr__(self, name, _finite(getattr(self, name), name=name))
        if self.ground_speed_mps < 0.0:
            raise ValueError("ground_speed_mps must be non-negative")
        object.__setattr__(self, "direction_xy", unit_direction(self.direction_xy))
        wind = np.asarray(self.wind_xy_mps, dtype=float)
        if wind.shape != (2,) or not np.all(np.isfinite(wind)):
            raise ValueError("wind_xy_mps must be a finite 2-vector")
        object.__setattr__(self, "wind_xy_mps", (float(wind[0]), float(wind[1])))

    @property
    def left_normal_xy(self) -> tuple[float, float]:
        return -self.direction_xy[1], self.direction_xy[0]

    @classmethod
    def from_request(
        cls,
        request: PlanningRequest,
        direction_xy,
        target_position: PositionENU,
    ) -> "ReleaseCondition":
        """由一次导航输入和目标位置构造释放条件。"""
        if not isinstance(request, PlanningRequest):
            raise TypeError("request must be PlanningRequest")
        ground_velocity = request.ground_velocity_enu_mps
        return cls(
            height_m=request.aircraft.position.z_m - target_position.z_m,
            ground_speed_mps=request.horizontal_ground_speed_mps,
            direction_xy=direction_xy,
            wind_xy_mps=request.wind_xy_mps,
            vertical_speed_mps=ground_velocity[2],
        )


@dataclass(frozen=True, slots=True)
class ReleaseLead:
    """提前量解（接缝输出）。

    本包只读取这五个字段，任何具备同名属性的对象都可以充当返回值。

    ``longitudinal_m`` 允许为负：强逆风且弹体相对地面倒退时，预释放点位于目标
    之后，符号必须保留。

    ``reasons`` 只用于说明**为什么不可用**：越界原因、模型失败原因、几何非法
    原因。``valid`` 为真时它应当为空。提供方不要把提示性信息放在这里——门控
    会把它们当作阻塞项，而提示性阻塞项永远不会消失，任务就永远不投放。
    """

    longitudinal_m: float
    lateral_m: float
    flight_time_s: float
    valid: bool = True
    reasons: tuple[str, ...] = ()

    def displacement_xy_m(self, direction_xy) -> tuple[float, float]:
        """把提前量还原成水平位移向量。"""
        direction = np.asarray(unit_direction(direction_xy))
        left = np.array([-direction[1], direction[0]])
        displacement = self.longitudinal_m * direction + self.lateral_m * left
        return float(displacement[0]), float(displacement[1])


@runtime_checkable
class ReleaseLeadProvider(Protocol):
    """提前量提供方协议。

    实现方唯一需要满足的是这个方法签名和 :class:`ReleaseLead` 的字段名。
    投弹模拟包的 ``LeadModel`` 直接满足该协议，无需任何适配代码。
    """

    def lead(self, condition: ReleaseCondition) -> ReleaseLead:
        """给定释放条件，返回提前量。"""
        ...


# ----------------------------------------------------------------------------
# 内置提供方：仅供本包独立运行与测试
# ----------------------------------------------------------------------------


class VacuumLeadProvider:
    """无阻力真空弹道提前量。

    ``t = (v_up + sqrt(v_up^2 + 2 g h)) / g``、``longitudinal = v * t``、
    ``lateral = 0``。真空中风不作用于弹体，因此横向漂移恒为零。

    该实现没有标定输入域，也没有阻力和飘带效应，**不得用于真实投放**；它的
    作用是让本包在不安装任何弹道模型的情况下仍可运行、可测试、可交付。
    """

    def lead(self, condition: ReleaseCondition) -> ReleaseLead:
        if condition.height_m <= 0.0:
            return ReleaseLead(
                longitudinal_m=math.nan,
                lateral_m=math.nan,
                flight_time_s=math.nan,
                valid=False,
                reasons=("AIRCRAFT_NOT_ABOVE_TARGET",),
            )
        vertical = condition.vertical_speed_mps
        flight_time_s = (
            vertical + math.sqrt(vertical**2 + 2.0 * GRAVITY_MPS2 * condition.height_m)
        ) / GRAVITY_MPS2
        return ReleaseLead(
            longitudinal_m=condition.ground_speed_mps * flight_time_s,
            lateral_m=0.0,
            flight_time_s=flight_time_s,
            valid=True,
        )


@dataclass(frozen=True, slots=True)
class ConstantLeadProvider:
    """固定提前量，用于台架与回归测试。"""

    longitudinal_m: float
    lateral_m: float = 0.0
    flight_time_s: float = 1.0
    valid: bool = True
    reasons: tuple[str, ...] = ()

    def lead(self, condition: ReleaseCondition) -> ReleaseLead:
        return ReleaseLead(
            longitudinal_m=self.longitudinal_m,
            lateral_m=self.lateral_m,
            flight_time_s=self.flight_time_s,
            valid=self.valid,
            reasons=self.reasons,
        )


# ----------------------------------------------------------------------------
# 释放点几何：本包的职责
# ----------------------------------------------------------------------------


class ReleaseSolutionStatus(str, Enum):
    VALID = "VALID"
    LEAD_UNAVAILABLE = "LEAD_UNAVAILABLE"
    INVALID_GEOMETRY = "INVALID_GEOMETRY"


@dataclass(frozen=True, slots=True)
class ReleaseSolution:
    """完整的二维释放点解。"""

    status: ReleaseSolutionStatus
    reasons: tuple[str, ...]
    attack_direction_xy: tuple[float, float]
    target_now: PositionENU
    target_at_impact_enu_m: tuple[float, float, float] | None = None
    release_position_enu_m: tuple[float, float, float] | None = None
    displacement_xy_m: tuple[float, float] | None = None
    longitudinal_lead_m: float | None = None
    lateral_drift_m: float | None = None
    flight_time_s: float | None = None

    @property
    def valid_for_release(self) -> bool:
        return self.status is ReleaseSolutionStatus.VALID


class ReleasePointSolver:
    """把提前量换算成释放点。

    这是分包接缝的本包侧：它调用提供方拿到提前量，其余全部是本包的几何工作。

    使用标定模型::

        from bomb_drop_simulation import LeadModel
        solver = ReleasePointSolver(LeadModel.from_fit_summary())

    独立运行（未标定，仅演示）::

        solver = ReleasePointSolver(VacuumLeadProvider())
    """

    def __init__(self, provider: ReleaseLeadProvider) -> None:
        if not hasattr(provider, "lead"):
            raise TypeError("provider must expose a lead(condition) method")
        self.provider = provider

    def solve(
        self,
        request: PlanningRequest,
        attack_direction_xy,
        target: ResolvedTarget | None = None,
    ) -> ReleaseSolution:
        """求解从哪一点释放才能命中目标。"""
        if not isinstance(request, PlanningRequest):
            raise TypeError("request must be PlanningRequest")
        direction_tuple = unit_direction(attack_direction_xy)
        direction = np.asarray(direction_tuple)
        left = np.array([-direction[1], direction[0]])

        resolved = target or ResolvedTarget(
            position=request.target.position,
            velocity_enu_mps=(0.0, 0.0, 0.0),
            source=TargetSource.NOMINAL,
            observation_age_s=None,
        )
        condition = ReleaseCondition.from_request(
            request, direction_tuple, resolved.position
        )
        if condition.height_m <= 0.0:
            return ReleaseSolution(
                status=ReleaseSolutionStatus.INVALID_GEOMETRY,
                reasons=("AIRCRAFT_NOT_ABOVE_TARGET",),
                attack_direction_xy=direction_tuple,
                target_now=resolved.position,
            )

        lead = self.provider.lead(condition)
        longitudinal = float(lead.longitudinal_m)
        lateral = float(lead.lateral_m)
        flight_time = float(lead.flight_time_s)
        reasons = tuple(lead.reasons)
        if not all(math.isfinite(value) for value in (longitudinal, lateral, flight_time)):
            return ReleaseSolution(
                status=ReleaseSolutionStatus.LEAD_UNAVAILABLE,
                reasons=reasons or ("LEAD_NOT_AVAILABLE",),
                attack_direction_xy=direction_tuple,
                target_now=resolved.position,
            )

        displacement = longitudinal * direction + lateral * left
        target_now = np.array(
            [resolved.position.x_m, resolved.position.y_m, resolved.position.z_m]
        )
        target_at_impact = target_now + np.asarray(resolved.velocity_enu_mps) * flight_time
        release_xy = target_at_impact[:2] - displacement
        return ReleaseSolution(
            status=(
                ReleaseSolutionStatus.VALID
                if lead.valid
                else ReleaseSolutionStatus.LEAD_UNAVAILABLE
            ),
            reasons=reasons,
            attack_direction_xy=direction_tuple,
            target_now=resolved.position,
            target_at_impact_enu_m=tuple(float(item) for item in target_at_impact),
            release_position_enu_m=(
                float(release_xy[0]),
                float(release_xy[1]),
                request.aircraft.position.z_m,
            ),
            displacement_xy_m=(float(displacement[0]), float(displacement[1])),
            longitudinal_lead_m=longitudinal,
            lateral_drift_m=lateral,
            flight_time_s=flight_time,
        )


# ----------------------------------------------------------------------------
# 冻结与投放门控
# ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrozenReleasePlan:
    """冻结后的释放线；此后 Dubins 停止重规划，飞机沿该线直飞。"""

    frozen_at_s: float
    solution: ReleaseSolution
    target_source: TargetSource

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "frozen_at_s", _finite(self.frozen_at_s, name="frozen_at_s")
        )
        if not self.solution.valid_for_release:
            raise ValueError("only a valid release solution can be frozen")
        if self.solution.release_position_enu_m is None:
            raise ValueError("release solution has no release position")


@dataclass(frozen=True, slots=True)
class ReleaseGateConfig:
    freeze_min_ahead_m: float = 0.0
    freeze_max_ahead_m: float = 110.0
    freeze_cross_track_tolerance_m: float = 3.0
    freeze_heading_tolerance_rad: float = math.radians(4.0)
    release_ahead_tolerance_m: float = 1.0
    release_overshoot_tolerance_m: float = 2.0
    crossing_catchup_limit_m: float = 5.0
    release_cross_track_tolerance_m: float = 2.0
    release_heading_tolerance_rad: float = math.radians(4.0)
    missed_release_overshoot_m: float = 10.0
    require_vision_for_release: bool = False

    def __post_init__(self) -> None:
        for name in (
            "freeze_min_ahead_m",
            "freeze_max_ahead_m",
            "freeze_cross_track_tolerance_m",
            "freeze_heading_tolerance_rad",
            "release_ahead_tolerance_m",
            "release_overshoot_tolerance_m",
            "crossing_catchup_limit_m",
            "release_cross_track_tolerance_m",
            "release_heading_tolerance_rad",
            "missed_release_overshoot_m",
        ):
            value = _finite(getattr(self, name), name=name)
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)
        if self.freeze_max_ahead_m <= self.freeze_min_ahead_m:
            raise ValueError("freeze ahead interval must be increasing")
        if self.missed_release_overshoot_m <= self.release_overshoot_tolerance_m:
            raise ValueError("missed release threshold must exceed release overshoot")


@dataclass(frozen=True, slots=True)
class ReleaseGateEvaluation:
    eligible: bool
    along_track_remaining_m: float
    cross_track_error_m: float
    heading_error_rad: float
    crossed_release_plane: bool
    missed_release_window: bool
    blockers: tuple[str, ...]


def _angle_error(angle: float, reference: float) -> float:
    return (angle - reference + math.pi) % (2.0 * math.pi) - math.pi


class ReleaseGate:
    """冻结门控与投放门控。"""

    def __init__(self, config: ReleaseGateConfig | None = None) -> None:
        self.config = config or ReleaseGateConfig()

    @staticmethod
    def geometry(
        request: PlanningRequest, solution: ReleaseSolution
    ) -> tuple[float, float, float]:
        """返回沿航迹剩余距离、横向误差和航向误差。"""
        if solution.release_position_enu_m is None:
            raise ValueError("release solution has no release position")
        direction = np.asarray(solution.attack_direction_xy)
        left = np.array([-direction[1], direction[0]])
        position = np.asarray(request.aircraft.position.horizontal_m)
        release = np.asarray(solution.release_position_enu_m[:2])
        remaining = release - position
        along = float(np.dot(remaining, direction))
        cross = float(np.dot(position - release, left))
        desired_heading = math.atan2(direction[1], direction[0])
        heading_error = abs(
            _angle_error(request.aircraft.resolved_heading_rad, desired_heading)
        )
        return along, cross, heading_error

    def evaluate_freeze(
        self,
        request: PlanningRequest,
        solution: ReleaseSolution,
        *,
        payload_armed: bool,
        release_authorized: bool,
        target_source: TargetSource,
    ) -> ReleaseGateEvaluation:
        if solution.release_position_enu_m is None:
            return ReleaseGateEvaluation(
                False, math.nan, math.nan, math.nan, False, False,
                tuple(solution.reasons or ("NO_RELEASE_SOLUTION",)),
            )
        along, cross, heading_error = self.geometry(request, solution)
        # Only an *invalid* solution contributes its reasons. A provider that
        # attaches an advisory string to a valid lead would otherwise deadlock
        # the mission: the blocker can never clear, so nothing is ever released.
        blockers: list[str] = []
        if not solution.valid_for_release:
            blockers.extend(solution.reasons or ("RELEASE_SOLUTION_INVALID",))
        if not payload_armed:
            blockers.append("PAYLOAD_NOT_ARMED")
        if not release_authorized:
            blockers.append("RELEASE_NOT_AUTHORIZED")
        if (
            self.config.require_vision_for_release
            and target_source is not TargetSource.VISION
        ):
            blockers.append("VISION_REQUIRED")
        if not self.config.freeze_min_ahead_m <= along <= self.config.freeze_max_ahead_m:
            blockers.append("RELEASE_POINT_OUTSIDE_FREEZE_WINDOW")
        if abs(cross) > self.config.freeze_cross_track_tolerance_m:
            blockers.append("FREEZE_CROSS_TRACK_ERROR")
        if heading_error > self.config.freeze_heading_tolerance_rad:
            blockers.append("FREEZE_HEADING_ERROR")
        return ReleaseGateEvaluation(
            not blockers, along, cross, heading_error, False, False, tuple(blockers)
        )

    def evaluate_release(
        self,
        request: PlanningRequest,
        frozen: FrozenReleasePlan,
        *,
        payload_armed: bool,
        release_authorized: bool,
        previous_along_track_m: float | None,
    ) -> ReleaseGateEvaluation:
        along, cross, heading_error = self.geometry(request, frozen.solution)
        crossed = (
            previous_along_track_m is not None
            and previous_along_track_m > 0.0
            and along <= 0.0
        )
        in_window = (
            -self.config.release_overshoot_tolerance_m
            <= along
            <= self.config.release_ahead_tolerance_m
        )
        caught_crossing = crossed and along >= -self.config.crossing_catchup_limit_m
        missed = along < -self.config.missed_release_overshoot_m
        blockers: list[str] = []
        if not payload_armed:
            blockers.append("PAYLOAD_NOT_ARMED")
        if not release_authorized:
            blockers.append("RELEASE_NOT_AUTHORIZED")
        if not (in_window or caught_crossing):
            blockers.append(
                "RELEASE_WINDOW_MISSED" if missed else "RELEASE_POINT_NOT_REACHED"
            )
        if abs(cross) > self.config.release_cross_track_tolerance_m:
            blockers.append("RELEASE_CROSS_TRACK_ERROR")
        if heading_error > self.config.release_heading_tolerance_rad:
            blockers.append("RELEASE_HEADING_ERROR")
        return ReleaseGateEvaluation(
            not blockers, along, cross, heading_error, crossed, missed, tuple(blockers)
        )


__all__ = [
    "ConstantLeadProvider",
    "FrozenReleasePlan",
    "GRAVITY_MPS2",
    "ReleaseCondition",
    "ReleaseGate",
    "ReleaseGateConfig",
    "ReleaseGateEvaluation",
    "ReleaseLead",
    "ReleaseLeadProvider",
    "ReleasePointSolver",
    "ReleaseSolution",
    "ReleaseSolutionStatus",
    "VacuumLeadProvider",
    "unit_direction",
]
