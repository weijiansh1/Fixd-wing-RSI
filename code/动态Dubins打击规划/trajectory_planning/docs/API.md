# `trajectory_planning` API 说明

版本 1.0.0，`API_VERSION = "1"`。所有公开名称均可从包根导入：

```python
from trajectory_planning import StrikeMissionExecutor, MissionTick, ...
```

坐标统一为 ENU：`x=东`、`y=北`、`z=上`，单位 m / m·s⁻¹ / rad / s。风是世界系中的
**去向**速度。角度一律弧度，字段名带单位后缀。

所有数据类均为 `frozen`，在 `__post_init__` 中校验；非法输入抛 `ValueError` 或
`TypeError`，不会静默通过。

---

## 1. 投弹点接缝（`release_point`）

分包边界。规划侧送出 `ReleaseCondition`，投弹侧回 `ReleaseLead`。

### 1.1 `ReleaseCondition`

送往提前量提供方的释放条件。

| 字段 | 类型 | 单位 | 说明 |
|---|---|---|---|
| `height_m` | `float` | m | 释放点相对目标平面的高度，必须为正 |
| `ground_speed_mps` | `float` | m/s | 水平**地速**大小，非空速 |
| `direction_xy` | `tuple[float, float]` | — | 水平**地速航迹**方向；构造时自动归一化，零向量报错 |
| `wind_xy_mps` | `tuple[float, float]` | m/s | 水平风去向速度，默认 `(0, 0)` |
| `vertical_speed_mps` | `float` | m/s | 竖直地速，向上为正，默认 `0` |

| 成员 | 说明 |
|---|---|
| `left_normal_xy -> tuple[float, float]` | 飞行方向的左法向单位向量 |
| `ReleaseCondition.from_request(request, direction_xy, target_position)` | 由 `PlanningRequest` 与目标位置构造 |

### 1.2 `ReleaseLead`

提前量解。本包**只读取下列五个字段**，不依赖返回值上的任何方法。

| 字段 | 类型 | 单位 | 说明 |
|---|---|---|---|
| `longitudinal_m` | `float` | m | 沿 `direction_xy` 的提前量；**允许为负**（强逆风时预释放点在目标之后） |
| `lateral_m` | `float` | m | 沿左法向的横向漂移 |
| `flight_time_s` | `float` | s | 弹道飞行时间 |
| `valid` | `bool` | — | 是否允许驱动自动投放，默认 `True` |
| `reasons` | `tuple[str, ...]` | — | **仅**说明为什么不可用；`valid=True` 时必须为空 |

| 成员 | 说明 |
|---|---|
| `displacement_xy_m(direction_xy) -> tuple[float, float]` | 还原成水平位移向量 |

### 1.3 `ReleaseLeadProvider`（Protocol）

```python
class ReleaseLeadProvider(Protocol):
    def lead(self, condition: ReleaseCondition) -> ReleaseLead: ...
```

`@runtime_checkable`，可用 `isinstance` 检查。实现方不需要 import 本包。

### 1.4 内置提供方

| 类 | 构造 | 说明 |
|---|---|---|
| `VacuumLeadProvider()` | 无参 | 无阻力真空弹道；`drift=0`，风不作用。**不得用于真实投放** |
| `ConstantLeadProvider(longitudinal_m, lateral_m=0.0, flight_time_s=1.0, valid=True, reasons=())` | 数据类 | 固定提前量，测试用 |

### 1.5 `ReleasePointSolver`

```python
ReleasePointSolver(provider: ReleaseLeadProvider)
```

| 方法 | 返回 | 说明 |
|---|---|---|
| `solve(request, attack_direction_xy, target=None)` | `ReleaseSolution` | 把提前量换算成释放点；`target` 省略时用 `request.target` |

构造时若 `provider` 没有 `lead` 方法，抛 `TypeError`。

### 1.6 `ReleaseSolution`

| 字段 | 类型 | 说明 |
|---|---|---|
| `status` | `ReleaseSolutionStatus` | `VALID` / `LEAD_UNAVAILABLE` / `INVALID_GEOMETRY` |
| `reasons` | `tuple[str, ...]` | 不可用原因，透传自提供方 |
| `attack_direction_xy` | `tuple[float, float]` | 归一化后的攻击方向 |
| `target_now` | `PositionENU` | 求解时刻的目标位置 |
| `target_at_impact_enu_m` | `tuple[float,float,float] \| None` | 按飞行时间外推后的目标位置 |
| `release_position_enu_m` | `tuple[float,float,float] \| None` | **释放点**，z 取当前飞行高度 |
| `displacement_xy_m` | `tuple[float,float] \| None` | 释放点到落点的水平位移 |
| `longitudinal_lead_m` / `lateral_drift_m` | `float \| None` | 提前量分量 |
| `flight_time_s` | `float \| None` | 弹道飞行时间 |
| `valid_for_release` | `bool`（属性） | 等价于 `status is VALID` |

### 1.7 门控

| 类型 | 说明 |
|---|---|
| `ReleaseGateConfig` | 冻结窗口 `freeze_min/max_ahead_m`（默认 0/110 m）、冻结容差 `freeze_cross_track_tolerance_m`（3 m）/`freeze_heading_tolerance_rad`（4°）、投放窗口 `release_ahead_tolerance_m`（1 m）/`release_overshoot_tolerance_m`（2 m）、越过补投 `crossing_catchup_limit_m`（5 m）、投放容差（2 m / 4°）、错过阈值 `missed_release_overshoot_m`（10 m）、`require_vision_for_release`（默认 `False`） |
| `ReleaseGate(config=None)` | `geometry(request, solution)`、`evaluate_freeze(...)`、`evaluate_release(...)` |
| `ReleaseGateEvaluation` | `eligible`、`along_track_remaining_m`、`cross_track_error_m`、`heading_error_rad`、`crossed_release_plane`、`missed_release_window`、`blockers` |
| `FrozenReleasePlan(frozen_at_s, solution, target_source)` | 冻结后的释放线；构造非 `VALID` 的解会抛 `ValueError` |

`evaluate_freeze` 只在 `solution.valid_for_release` 为假时采纳 `solution.reasons`。

---

## 2. 任务执行（`mission`）

### 2.1 `StrikeMissionExecutor`

```python
StrikeMissionExecutor(release_solver: ReleasePointSolver, config: MissionConfig | None = None)
StrikeMissionExecutor.from_lead_provider(provider, config=None)   # 便捷构造
```

| 成员 | 类型 | 说明 |
|---|---|---|
| `step(tick: MissionTick) -> MissionOutput` | 方法 | 推进一拍。时间戳必须非递减，否则抛 `ValueError` |
| `reset()` | 方法 | 回到 `IDLE`，清空全部状态 |
| `state` | `MissionState` | 当前状态 |
| `attack_cycle` | `int` | 已开始的 PN 攻击轮次 |
| `frozen_release_plan` | `FrozenReleasePlan \| None` | 冻结解 |
| `payload_command` | `PayloadReleaseCommand \| None` | 已发出的投放指令 |
| `planner` | `DynamicDubinsPlanner` | 内部规划器（只读用途） |
| `is_terminal` | `bool` | 是否处于 `RELEASED` / `ABORTED` |

### 2.2 `MissionConfig`

| 字段 | 默认 | 说明 |
|---|---|---|
| `planner` | `DynamicDubinsConfig()` | 规划器配置 |
| `pn` | `PNConfig()` | PN 配置 |
| `vision` | `VisionTrackConfig()` | 视觉门限 |
| `gate` | `ReleaseGateConfig()` | 投放门控 |
| `lateral` | `LateralControlConfig()` | 冻结直飞航线保持 |
| `max_attack_cycles` | `2` | 最大攻击轮次，≥ 1 |
| `release_ack_timeout_s` | `1.0` | 投放回执超时，超时即中止 |
| `post_release_straight_m` | `25.0` | 投放后安全直飞距离 |
| `freeze_max_heading_rate_rps` | `0.10` | 冻结所允许的最大转弯率 |
| `vision_updates_approach_plan` | `False` | 视觉是否驱动进场规划，见 README 8.2 |
| `planning_target_update_threshold_m` | `5.0` | 规划目标死区，应高于视觉噪声 |

### 2.3 `MissionTick`（单拍输入）

| 字段 | 类型 | 说明 |
|---|---|---|
| `navigation` | `PlanningRequest` | 必填，导航状态 |
| `vision` | `VisionTargetObservation \| None` | 已转换到 ENU 的视觉目标 |
| `payload_armed` | `bool` | 挂载是否解保险 |
| `release_authorized` | `bool` | 是否获得投放授权 |
| `payload_released` | `bool` | **飞控回执**：挂载是否已实际投放 |
| `abort_requested` | `bool` | 中止请求 |

### 2.4 `MissionOutput`（单拍输出）

| 字段 | 类型 | 说明 |
|---|---|---|
| `state` | `MissionState` | 本拍结束时的状态 |
| `planning_update` | `PlanningUpdate \| None` | 轨迹；进场段交给飞控跟踪 |
| `resolved_target` | `ResolvedTarget \| None` | 本拍采用的目标及其来源 |
| `guidance_command` | `LateralGuidanceCommand \| None` | 末端两段的横向指令 |
| `release_solution` | `ReleaseSolution \| None` | 当前释放点解 |
| `frozen_release_plan` | `FrozenReleasePlan \| None` | 冻结解 |
| `release_gate` | `ReleaseGateEvaluation \| None` | 门控评估明细 |
| `payload_command` | `PayloadReleaseCommand \| None` | **一次性**投放指令 |
| `blockers` | `tuple[str, ...]` | 当前不能投放的全部原因 |
| `events` | `tuple[MissionEvent, ...]` | 本拍发生的状态跃迁 |

### 2.5 枚举

| 枚举 | 取值 |
|---|---|
| `MissionState` | `IDLE`、`DUBINS_APPROACH`、`PN_ATTACK`、`RELEASE_RUN`、`RELEASE_COMMAND_SENT`、`RELEASED`、`ABORTED` |
| `GuidanceMode` | `PN_CORRECTION`、`STRAIGHT_RELEASE_RUN` |
| `TargetSource` | `NOMINAL`、`VISION` |
| `MissionEventType` | `STARTED`、`PN_STARTED`、`RELEASE_SOLUTION_FROZEN`、`RELEASE_COMMAND_ISSUED`、`RELEASE_CONFIRMED`、`REATTACK_STARTED`、`ABORTED` |
| `ReleaseSolutionStatus` | `VALID`、`LEAD_UNAVAILABLE`、`INVALID_GEOMETRY` |
| `PlannerPhase` | `DUBINS_APPROACH`、`PN_ATTACK`、`FROZEN` |
| `UpdateStatus` | `INITIAL_PLAN`、`REPLANNED`、`REUSED`、`REPLAN_REJECTED`、`PN_STARTED`、`PN_ACTIVE`、`FROZEN` |
| `ApproachMode` | `HEADWIND`、`TAILWIND` |
| `VelocityFrame` | `ENU`、`BODY_FRD` |
| `VelocityReference` | `GROUND`、`AIR_RELATIVE` |

### 2.6 常见 `blockers`

| 值 | 含义 |
|---|---|
| `NOT_IN_TERMINAL_PHASE` | 仍在进场段 |
| `PAYLOAD_NOT_ARMED` / `RELEASE_NOT_AUTHORIZED` | 未解保险 / 未授权 |
| `VISION_REQUIRED` | 配置要求必须使用视觉目标 |
| `VISION_UNAVAILABLE` / `VISION_STALE` / `VISION_LOW_CONFIDENCE` / `VISION_CORRECTION_TOO_LARGE` / `VISION_FROM_FUTURE` | 视觉被拒的具体原因 |
| `AIRCRAFT_NOT_ABOVE_TARGET` | 飞机不在目标上方 |
| `LEAD_NOT_AVAILABLE` | 提供方返回了非有限值 |
| 提供方自定义（如 `HEIGHT_OUTSIDE_MODEL_ENVELOPE`） | 透传自 `ReleaseLead.reasons` |
| `RELEASE_POINT_OUTSIDE_FREEZE_WINDOW` | 释放点不在冻结窗口内 |
| `FREEZE_CROSS_TRACK_ERROR` / `FREEZE_HEADING_ERROR` | 冻结容差不满足 |
| `TURN_RATE_TOO_HIGH_TO_FREEZE` | 仍在大幅转弯 |
| `RELEASE_POINT_NOT_REACHED` / `RELEASE_WINDOW_MISSED` | 未到 / 已错过释放点 |
| `RELEASE_CROSS_TRACK_ERROR` / `RELEASE_HEADING_ERROR` | 投放容差不满足 |
| `AWAITING_RELEASE_ACK` | 等待飞控回执 |
| `MISSION_ABORTED` | 任务已中止 |

---

## 3. 导航输入契约（`contracts`）

### 3.1 `PlanningRequest`

```python
PlanningRequest(aircraft: AircraftState, wind: WindENU, target: TargetPoint, timestamp_s: float)
```

两个便捷构造器（推荐直接使用）：

```python
PlanningRequest.from_enu_components(
    x_m=, y_m=, z_m=, u_mps=, v_mps=, w_mps=,
    wind_x_mps=, wind_y_mps=, wind_z_mps=,
    target_x_m=, target_y_m=, target_z_m=, timestamp_s=,
    heading_rad=None, velocity_reference=VelocityReference.GROUND)

PlanningRequest.from_body_components(
    ..., heading_rad=, velocity_reference=VelocityReference.AIR_RELATIVE)
```

| 属性 | 说明 |
|---|---|
| `planar_aircraft` | 规划内核使用的约简平面状态 |
| `target_xy_m` / `wind_xy_mps` | 水平投影 |
| `height_above_target_m` | 飞机与目标的 z 差 |
| `ground_velocity_enu_mps` | 换算后的三维地速；`AIR_RELATIVE` 输入会自动加风 |
| `horizontal_ground_speed_mps` | 水平地速大小 |

### 3.2 `AircraftState` / `Velocity3D` / `WindENU` / `PositionENU` / `TargetPoint`

| 类型 | 要点 |
|---|---|
| `PositionENU(x_m, y_m, z_m)` | `horizontal_m` 给出 `(x, y)` |
| `Velocity3D(u_mps, v_mps, w_mps, frame, reference=GROUND)` | `BODY_FRD` 为前/右/下；`to_enu(heading_rad)` 只用航向角，不处理滚转俯仰 |
| `AircraftState(position, velocity, heading_rad=None)` | `BODY_FRD` 或 `AIR_RELATIVE` 必须显式给航向；`resolved_heading_rad` 在 ENU 地速下可由速度推导航迹角 |
| `WindENU(east_mps, north_mps, up_mps=0.0)` | **去向**速度 |
| `TargetPoint(position)` | 静态三维目标点 |

### 3.3 视觉

| 类型 | 要点 |
|---|---|
| `VisionTargetObservation(target_position, observed_at_s, confidence, target_velocity_enu_mps=(0,0,0), track_id="")` | 已转换到 ENU 的目标估计；`confidence ∈ [0,1]`。像素到射线、内外参、姿态补偿、地理定位属于视觉适配层 |
| `VisionTrackConfig(max_age_s=0.5, future_tolerance_s=0.05, min_confidence=0.5, max_nominal_correction_m=25.0)` | 门限 |
| `VisionTargetSelector(config=None).resolve(request, observation) -> ResolvedTarget` | 合格则按时延外推后采用，否则回退标称目标并给出拒绝原因 |
| `ResolvedTarget` | `position`、`velocity_enu_mps`、`source`、`observation_age_s`、`vision_rejection_reasons` |

### 3.4 指令

| 类型 | 字段 |
|---|---|
| `LateralGuidanceCommand` | `issued_at_s`、`mode`、`normal_acceleration_mps2`、`heading_rate_rps`、`desired_heading_rad`、`aimpoint_xy_m`、`target_source` |
| `PayloadReleaseCommand` | `command_id`、`issued_at_s`、`release_position_enu_m`、`target_position_enu_m`、`predicted_landing_xy_m`、`predicted_flight_time_s` |
| `MissionEvent` | `event_type`、`timestamp_s`、`detail` |

`desired_heading_rad` 在 PN 模式下携带视线角，是只接受航向设定的飞控的降级通道；
主通道始终是法向加速度与航向角速率，二者已按最小转弯半径限幅。

---

## 4. 规划内核（`planner` / `dubins` / `models`）

### 4.1 `DynamicDubinsConfig`

| 字段 | 默认 | 说明 |
|---|---|---|
| `min_turn_radius_m` | 40.0 | 最小转弯半径 |
| `attack_axis_distance_m` | 70.0 | 目标到进入点距离 R_f；见 README 8.3 |
| `replan_interval_s` | 1.0 | 最小重规划间隔；见 README 第九节 |
| `entry_capture_radius_m` | 10.0 | 进入点捕获半径 |
| `pn_switch_radius_m` | `None` | 可选：按到目标距离切 PN |
| `sample_step_m` | 0.5 | 路径采样步长 |
| `length_weight` / `turn_penalty_m_per_rad` | 1.0 / 0.0 | 代价权重 |
| `approach_switch_penalty_m` / `family_switch_penalty_m` | 0.0 / 0.0 | 抑制轴线与构型跳变 |
| `max_replan_length_increase_m` | `None` | 拒绝明显加长的新方案 |
| `calm_wind_threshold_mps` | 0.05 | 无风判据 |

综合代价 `J = length_weight·L + turn_penalty·Δψ + 切换惩罚`。默认为经典最短 Dubins。

### 4.2 `DynamicDubinsPlanner`

| 成员 | 说明 |
|---|---|
| `update(request) -> PlanningUpdate` | 创建/复用/滚动规划；时间戳必须非递减 |
| `freeze(request) -> FrozenTerminalState` | 冻结三维快照，仅允许在 `PN_ATTACK` 阶段调用 |
| `reset()` | 回到初始 |
| `phase` / `current_plan` / `frozen_state` | 只读状态 |

`plan_dynamic_dubins(request, config=None) -> TrajectoryPlan` 是无状态版本。

### 4.3 `TrajectoryPlan` / `PlanningUpdate`

| 成员 | 说明 |
|---|---|
| `plan.positions_enu_m` | `n×3` 定高度 ENU 航迹，直接交给跟踪器 |
| `plan.sampled_path` | `SampledPath`：`positions_m`、`headings_rad`、`arc_lengths_m`、`length_m`、`nearest_index()`、`remaining_length_m()` |
| `plan.selected` | 选中的 `CandidateTrajectory`（含 `approach_axis`、`path`、各项代价） |
| `plan.candidates` | 全部候选 |
| `update.status` / `update.phase` / `update.replanned` | 生命周期 |

> **跟踪必须使用 `sampled_path.headings_rad`**，仅追踪位置会稳定在远大于规划值的
> 转弯半径上。见 README 第九节。

### 4.4 Dubins 内核

| 名称 | 说明 |
|---|---|
| `enumerate_dubins_paths(start, goal, radius, family=None)` | 六类构型全枚举 |
| `shortest_dubins_path(start, goal, radius, family=None)` | 最短构型 |
| `DubinsPath` | `family`、`length_m`、`total_turn_angle_rad`、`max_curvature_1pm`、`sample(step_m)` |
| `Pose2D(x_m, y_m, heading_rad)` | 平面位姿，`from_array` / `as_array` |
| `build_approach_axes(...)` | 顺/逆风进入轴线；无风时退化为视线方向 |
| `ApproachAxis` | `mode`、`direction_unit`、`entry_position_m`、`heading_rad` |

---

## 5. 制导律（`guidance`）

| 名称 | 说明 |
|---|---|
| `PNConfig(navigation_constant=4.0, min_turn_radius_m=40.0, range_epsilon_m=1e-8)` | PN 配置 |
| `ProportionalNavigation(config).command(position_m, heading_rad, target_m, speed_mps, target_velocity_mps=(0,0), own_velocity_mps=None)` | 返回 `PNCommand` |
| `PNCommand` | `normal_acceleration_mps2`、`raw_normal_acceleration_mps2`、`acceleration_limit_mps2`、`heading_rate_rps`、`line_of_sight_angle_rad`、`line_of_sight_rate_rps`、`closing_speed_mps`、`range_m`、`saturated` |
| `LateralControlConfig(min_turn_radius_m=40.0, cross_track_gain_1ps=0.35, max_intercept_angle_rad=35°, heading_gain_1ps=1.2, min_speed_mps=1.0)` | 直飞段配置；`cross_track_gain_1ps` 单位 1/s，经 `atan(k·cross/v)` 归一化，跨速度域一致 |
| `StraightRunController(config).command(...)` | 返回 `STRAIGHT_RELEASE_RUN` 指令；`cross_track_m(...)` 单独给出横向偏移（左为正） |
| `pn_lateral_command(pn_command, issued_at_s, aimpoint_xy_m, target_source)` | 把 `PNCommand` 包装成飞控指令 |
| `wrap_angle(a)` / `angle_error(a, ref)` | 角度规约到 `[-π, π)` / 取最短差 |

---

## 6. 仿真入口（`simulation`）

```python
run_mission(scenario=None, lead_provider=None, *, use_vision=True,
            payload_armed=True, release_authorized=True,
            mission_config=None) -> MissionRunResult
```

`lead_provider` 省略时调用 `default_lead_provider()`：已安装 `bomb_drop_simulation`
则使用 `LeadModel.from_fit_summary()`，否则回退 `VacuumLeadProvider()`。

`ScenarioConfig` 关键字段：`dt_s`、`duration_s`、`ground_speed_mps`、
`release_altitude_m`、`min_turn_radius_m`、`attack_axis_distance_m`、
`replan_interval_s`、`lookahead_m`、`start_xy_m`、`start_heading_rad`、
`target_xy_m`、风场参数、视觉参数（`vision_range_m`、`vision_bias_xy_m`、
`vision_noise_m`、`vision_confidence`、`vision_latency_s`）、`seed`。

`MissionRunResult` 关键字段：`final_state`、`events`、`trajectory_xy_m`、
`guidance_modes`、`release_position_xy_m`、`release_time_s`、`impact_xy_m`、
`impact_error_longitudinal_m`、`impact_error_lateral_m`、`impact_miss_distance_m`、
`predicted_landing_xy_m`、`flight_time_s`、`frozen_lead_longitudinal_m`、
`frozen_lead_lateral_m`、`target_estimate_xy_m`、`target_estimate_error_m`、
`final_blockers`、`blockers_seen`、`released`。

`format_report(result) -> str` 渲染中文文本报告；`follow_path(...)` 是航迹跟踪器
替身，演示如何正确使用 `headings_rad`。
