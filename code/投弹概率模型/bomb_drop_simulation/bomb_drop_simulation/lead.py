"""投弹提前量接口：本包对外的唯一交付面。

这是与轨迹规划包之间的**接缝**。规划包送进一个释放条件，本包只回答提前量：

* ``longitudinal_m`` —— 沿飞行方向的提前量；
* ``lateral_m`` —— 沿飞行方向左法向的横向漂移；
* ``flight_time_s`` —— 弹道飞行时间；
* ``valid`` / ``reasons`` —— 本次条件是否仍落在标定输入域内。

本包**不**计算释放点坐标、不知道目标在哪、不知道航线怎么规划。把提前量向量
换算成释放点是规划包的几何工作：

.. code-block:: text

    displacement   = longitudinal_m * d + lateral_m * left(d)
    release_point  = target_at_impact - displacement

接缝按**字段名与单位**定义，不按类型定义。规划包可以传入它自己的
``ReleaseCondition``，只要具备本模块 ``ReleaseCondition`` 的同名属性即可；两个包
之间没有 import 依赖，任何一方都能单独安装、单独测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path

import numpy as np

from .model import BombParameters, DropInput, DropResult, predict_landing


DEFAULT_FIT_SUMMARY = Path(__file__).resolve().parent / "fit_results" / "fit_summary.json"

_DIRECTION_EPSILON = 1e-9


class LeadStatus(str, Enum):
    """提前量解的状态。"""

    VALID = "VALID"
    OUTSIDE_ENVELOPE = "OUTSIDE_ENVELOPE"
    INVALID_GEOMETRY = "INVALID_GEOMETRY"
    MODEL_FAILURE = "MODEL_FAILURE"


def _finite(value: float, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def unit_direction(direction_xy) -> tuple[float, float]:
    """校验并归一化水平方向向量。"""
    direction = np.asarray(direction_xy, dtype=float)
    if direction.shape != (2,) or not np.all(np.isfinite(direction)):
        raise ValueError("direction_xy must be a finite 2-vector")
    norm = float(np.linalg.norm(direction))
    if norm <= _DIRECTION_EPSILON:
        raise ValueError("direction_xy must be non-zero")
    return float(direction[0] / norm), float(direction[1] / norm)


@dataclass(frozen=True, slots=True)
class ReleaseCondition:
    """一次投放的释放条件（接缝输入）。

    坐标为 ENU：``x=东``、``y=北``、``z=上``。风是世界系中的**去向**速度。

    Attributes
    ----------
    height_m:
        释放点相对目标平面的高度，必须为正。
    ground_speed_mps:
        水平地速大小。弹体继承飞机地速，所以这里必须是地速而不是空速。
    direction_xy:
        水平地速航迹方向，无需归一化，但不得为零向量。
    wind_xy_mps:
        水平风去向速度。竖直风当前被模型忽略。
    vertical_speed_mps:
        竖直地速，向上为正。平飞投放时为 0。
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
    def wind_speed_mps(self) -> float:
        return math.hypot(*self.wind_xy_mps)

    @property
    def left_normal_xy(self) -> tuple[float, float]:
        """飞行方向的左法向单位向量。"""
        return -self.direction_xy[1], self.direction_xy[0]


@dataclass(frozen=True, slots=True)
class ReleaseLead:
    """提前量解（接缝输出）。

    ``longitudinal_m`` 与 ``lateral_m`` 一起构成弹体在水平面内相对释放点的位移
    向量，分别投影在飞行方向和其左法向上。规划包用它反推释放点。

    ``longitudinal_m`` 允许为负：强逆风且弹体相对地面倒退时，预释放点位于目标
    之后，符号必须保留。
    """

    status: LeadStatus
    longitudinal_m: float
    lateral_m: float
    flight_time_s: float
    impact_speed_mps: float = float("nan")
    reasons: tuple[str, ...] = ()
    drop_result: DropResult | None = None

    @property
    def valid(self) -> bool:
        """是否允许用它驱动自动投放。"""
        return self.status is LeadStatus.VALID

    def displacement_xy_m(self, direction_xy) -> tuple[float, float]:
        """按给定飞行方向把提前量还原成水平位移向量。"""
        direction = np.asarray(unit_direction(direction_xy))
        left = np.array([-direction[1], direction[0]])
        displacement = self.longitudinal_m * direction + self.lateral_m * left
        return float(displacement[0]), float(displacement[1])


@dataclass(frozen=True, slots=True)
class LeadEnvelope:
    """标定输入域。超出该域时均值弹道仍可计算，但不再允许驱动自动投放。"""

    min_height_m: float = 25.0
    max_height_m: float = 35.0
    min_horizontal_speed_mps: float = 12.0
    max_horizontal_speed_mps: float = 15.0
    min_horizontal_wind_mps: float = 0.0
    max_horizontal_wind_mps: float = 4.0
    max_abs_vertical_speed_mps: float = 0.5

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, _finite(getattr(self, name), name=name))
        if not 0.0 < self.min_height_m < self.max_height_m:
            raise ValueError("height envelope must be positive and increasing")
        if not 0.0 <= self.min_horizontal_speed_mps < self.max_horizontal_speed_mps:
            raise ValueError("speed envelope must be non-negative and increasing")
        if not 0.0 <= self.min_horizontal_wind_mps < self.max_horizontal_wind_mps:
            raise ValueError("wind envelope must be non-negative and increasing")
        if self.max_abs_vertical_speed_mps < 0.0:
            raise ValueError("max_abs_vertical_speed_mps must be non-negative")

    @classmethod
    def from_fit_summary(cls, path: str | Path | None = None) -> "LeadEnvelope":
        """从拟合摘要读取标定输入域。"""
        summary_path = DEFAULT_FIT_SUMMARY if path is None else Path(path)
        with summary_path.open(encoding="utf-8") as file:
            summary = json.load(file)
        envelope = summary.get("declared_input_envelope") or summary.get(
            "input_envelope"
        )
        if not isinstance(envelope, dict):
            raise ValueError(f"fit summary has no input envelope: {summary_path}")

        def bounds(name: str) -> tuple[float, float]:
            value = envelope.get(name)
            if not isinstance(value, dict) or "min" not in value or "max" not in value:
                raise ValueError(f"fit summary has invalid {name} envelope")
            return float(value["min"]), float(value["max"])

        height = bounds("release_height_m")
        speed = bounds("horizontal_ground_speed_mps")
        wind = bounds("horizontal_wind_speed_mps")
        return cls(
            min_height_m=height[0],
            max_height_m=height[1],
            min_horizontal_speed_mps=speed[0],
            max_horizontal_speed_mps=speed[1],
            min_horizontal_wind_mps=wind[0],
            max_horizontal_wind_mps=wind[1],
        )

    def rejection_reasons(self, condition) -> tuple[str, ...]:
        """列出释放条件越界的全部原因。"""
        reasons: list[str] = []
        if not self.min_height_m <= condition.height_m <= self.max_height_m:
            reasons.append("HEIGHT_OUTSIDE_MODEL_ENVELOPE")
        if (
            not self.min_horizontal_speed_mps
            <= condition.ground_speed_mps
            <= self.max_horizontal_speed_mps
        ):
            reasons.append("SPEED_OUTSIDE_MODEL_ENVELOPE")
        wind_speed = math.hypot(*condition.wind_xy_mps)
        if (
            not self.min_horizontal_wind_mps
            <= wind_speed
            <= self.max_horizontal_wind_mps
        ):
            reasons.append("WIND_OUTSIDE_MODEL_ENVELOPE")
        if abs(condition.vertical_speed_mps) > self.max_abs_vertical_speed_mps:
            reasons.append("VERTICAL_SPEED_OUTSIDE_MODEL_ENVELOPE")
        return tuple(reasons)


def compute_lead(
    condition,
    parameters: BombParameters,
    envelope: LeadEnvelope | None = None,
) -> ReleaseLead:
    """求解一次释放条件的提前量。

    ``condition`` 只需具备 :class:`ReleaseCondition` 的同名属性，不必是同一个类型。
    """
    direction = np.asarray(unit_direction(condition.direction_xy))
    left = np.array([-direction[1], direction[0]])

    if condition.height_m <= 0.0:
        return ReleaseLead(
            status=LeadStatus.INVALID_GEOMETRY,
            longitudinal_m=math.nan,
            lateral_m=math.nan,
            flight_time_s=math.nan,
            reasons=("AIRCRAFT_NOT_ABOVE_TARGET",),
        )

    resolved_envelope = envelope or LeadEnvelope()
    envelope_reasons = resolved_envelope.rejection_reasons(condition)

    # 释放点取原点：弹道模型对释放位置是平移不变的，位移向量与释放点无关。
    drop = DropInput(
        height_m=condition.height_m,
        speed_x_mps=condition.ground_speed_mps * float(direction[0]),
        speed_y_mps=condition.ground_speed_mps * float(direction[1]),
        speed_z_mps=condition.vertical_speed_mps,
        wind_x_mps=condition.wind_xy_mps[0],
        wind_y_mps=condition.wind_xy_mps[1],
        wind_z_mps=0.0,
        release_x_m=0.0,
        release_y_m=0.0,
    )
    try:
        result = predict_landing(drop, parameters)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        return ReleaseLead(
            status=LeadStatus.MODEL_FAILURE,
            longitudinal_m=math.nan,
            lateral_m=math.nan,
            flight_time_s=math.nan,
            reasons=(f"MODEL_ERROR:{error}",),
        )
    if not result.success:
        return ReleaseLead(
            status=LeadStatus.MODEL_FAILURE,
            longitudinal_m=math.nan,
            lateral_m=math.nan,
            flight_time_s=math.nan,
            reasons=(f"MODEL_FAILURE:{result.message}",),
            drop_result=result,
        )

    displacement = np.array([result.landing_x_m, result.landing_y_m])
    return ReleaseLead(
        status=(
            LeadStatus.OUTSIDE_ENVELOPE if envelope_reasons else LeadStatus.VALID
        ),
        longitudinal_m=float(np.dot(displacement, direction)),
        lateral_m=float(np.dot(displacement, left)),
        flight_time_s=result.flight_time_s,
        impact_speed_mps=result.impact_speed_mps,
        reasons=envelope_reasons,
        drop_result=result,
    )


class LeadModel:
    """标定后的提前量模型：轨迹规划包所需接口的生产实现。

    使用方式::

        from bomb_drop_simulation import LeadModel, ReleaseCondition

        model = LeadModel.from_fit_summary()
        lead = model.lead(ReleaseCondition(
            height_m=30.0,
            ground_speed_mps=14.0,
            direction_xy=(1.0, 0.0),
            wind_xy_mps=(2.0, -1.0),
        ))
        if lead.valid:
            print(lead.longitudinal_m, lead.lateral_m, lead.flight_time_s)
    """

    def __init__(
        self,
        parameters: BombParameters,
        envelope: LeadEnvelope | None = None,
    ) -> None:
        parameters.validate()
        self.parameters = parameters
        self.envelope = envelope or LeadEnvelope()

    @classmethod
    def from_fit_summary(cls, path: str | Path | None = None) -> "LeadModel":
        """从拟合摘要同时载入参数与标定输入域。"""
        return cls(load_fitted_parameters(path), LeadEnvelope.from_fit_summary(path))

    def lead(self, condition) -> ReleaseLead:
        """接缝方法：释放条件进，提前量出。"""
        return compute_lead(condition, self.parameters, self.envelope)


def load_fitted_parameters(path: str | Path | None = None) -> BombParameters:
    """读取并校验拟合摘要中的标定参数。"""
    summary_path = DEFAULT_FIT_SUMMARY if path is None else Path(path)
    try:
        with summary_path.open(encoding="utf-8") as file:
            summary = json.load(file)
        raw_parameters = summary["parameters"]
        if not isinstance(raw_parameters, dict):
            raise TypeError("parameters must be an object")
        params = BombParameters(**raw_parameters)
        params.validate()
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid bomb-model fit summary: {summary_path}") from error
    return params


__all__ = [
    "DEFAULT_FIT_SUMMARY",
    "LeadEnvelope",
    "LeadModel",
    "LeadStatus",
    "ReleaseCondition",
    "ReleaseLead",
    "compute_lead",
    "load_fitted_parameters",
    "unit_direction",
]
