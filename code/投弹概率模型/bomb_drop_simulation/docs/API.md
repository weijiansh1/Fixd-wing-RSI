# `bomb_drop_simulation` API 说明

版本 1.0.0，`API_VERSION = "1"`。所有公开名称均可从包根导入：

```python
from bomb_drop_simulation import LeadModel, ReleaseCondition, ...
```

坐标统一为 ENU：`x=东`、`y=北`、`z=上`，单位 m / m·s⁻¹ / s。风是世界系中的**去向**
速度，故 `v_air = v_ground − wind`。字段名带单位后缀。

---

## 1. 接缝 API（`lead`）——对外主接口

### 1.1 `ReleaseCondition`

一次投放的释放条件。数据类，`frozen`，构造时校验。

| 字段 | 类型 | 单位 | 默认 | 说明 |
|---|---|---|---|---|
| `height_m` | `float` | m | — | 释放点相对目标平面的高度，必须为正 |
| `ground_speed_mps` | `float` | m/s | — | 水平**地速**大小，非空速；必须非负 |
| `direction_xy` | `tuple[float, float]` | — | — | 水平**地速航迹**方向；构造时自动归一化，零向量抛 `ValueError` |
| `wind_xy_mps` | `tuple[float, float]` | m/s | `(0, 0)` | 水平风去向速度 |
| `vertical_speed_mps` | `float` | m/s | `0.0` | 竖直地速，向上为正 |

| 属性 | 说明 |
|---|---|
| `wind_speed_mps` | 水平风速大小 |
| `left_normal_xy` | 飞行方向的左法向单位向量 |

非有限值抛 `ValueError`。

### 1.2 `ReleaseLead`

提前量解。规划侧只读取 `longitudinal_m`、`lateral_m`、`flight_time_s`、`valid`、
`reasons` 五个字段。

| 字段 | 类型 | 单位 | 说明 |
|---|---|---|---|
| `status` | `LeadStatus` | — | 详细状态 |
| `longitudinal_m` | `float` | m | 沿 `direction_xy` 的提前量；**允许为负** |
| `lateral_m` | `float` | m | 沿左法向的横向漂移 |
| `flight_time_s` | `float` | s | 弹道飞行时间 |
| `impact_speed_mps` | `float` | m/s | 撞击速度，默认 `nan` |
| `reasons` | `tuple[str, ...]` | — | **仅**说明为什么不可用；`valid=True` 时为空 |
| `drop_result` | `DropResult \| None` | — | 底层弹道结果，诊断用 |

| 成员 | 说明 |
|---|---|
| `valid -> bool`（属性） | 等价于 `status is LeadStatus.VALID`；是否允许驱动自动投放 |
| `displacement_xy_m(direction_xy) -> tuple[float, float]` | 按飞行方向还原成水平位移向量 |

求解失败时 `longitudinal_m`、`lateral_m`、`flight_time_s` 为 `nan`。

### 1.3 `LeadStatus`

| 取值 | 含义 |
|---|---|
| `VALID` | 在标定输入域内且求解成功 |
| `OUTSIDE_ENVELOPE` | 求解成功但输入越界，提前量可读、不可用于自动投放 |
| `INVALID_GEOMETRY` | 释放高度非正 |
| `MODEL_FAILURE` | 弹道模型异常或未收敛 |

### 1.4 `LeadModel`

标定后的提前量模型，直接满足 `trajectory_planning.ReleaseLeadProvider` 协议。

```python
LeadModel(parameters: BombParameters, envelope: LeadEnvelope | None = None)
LeadModel.from_fit_summary(path: str | Path | None = None)   # 参数与输入域一并载入
```

| 成员 | 说明 |
|---|---|
| `lead(condition) -> ReleaseLead` | **接缝方法**：条件进，提前量出 |
| `parameters` | `BombParameters` |
| `envelope` | `LeadEnvelope` |

`condition` 只需具备 `ReleaseCondition` 的同名属性，不必是同一类型。
构造时参数非法抛 `ValueError`。

### 1.5 `compute_lead`

```python
compute_lead(condition, parameters: BombParameters,
             envelope: LeadEnvelope | None = None) -> ReleaseLead
```

`LeadModel.lead` 的无状态版本。

### 1.6 `LeadEnvelope`

标定输入域。

| 字段 | 默认 |
|---|---|
| `min_height_m` / `max_height_m` | 25.0 / 35.0 |
| `min_horizontal_speed_mps` / `max_horizontal_speed_mps` | 12.0 / 15.0 |
| `min_horizontal_wind_mps` / `max_horizontal_wind_mps` | 0.0 / 4.0 |
| `max_abs_vertical_speed_mps` | 0.5 |

| 成员 | 说明 |
|---|---|
| `LeadEnvelope.from_fit_summary(path=None)` | 从 `declared_input_envelope`（缺失时退回 `input_envelope`）读取前三项 |
| `rejection_reasons(condition) -> tuple[str, ...]` | 列出全部越界项 |

越界原因取值：`HEIGHT_OUTSIDE_MODEL_ENVELOPE`、`SPEED_OUTSIDE_MODEL_ENVELOPE`、
`WIND_OUTSIDE_MODEL_ENVELOPE`、`VERTICAL_SPEED_OUTSIDE_MODEL_ENVELOPE`。

### 1.7 其他

| 名称 | 说明 |
|---|---|
| `load_fitted_parameters(path=None) -> BombParameters` | 读取并校验拟合摘要中的参数；文件缺失或非法抛 `ValueError` |
| `unit_direction(direction_xy) -> tuple[float, float]` | 校验并归一化水平方向向量 |
| `DEFAULT_FIT_SUMMARY` | 随包 `fit_results/fit_summary.json` 的路径 |

---

## 2. 弹道内核（`model`）——需要完整落点时使用

### 2.1 `predict_landing`

```python
predict_landing(drop: DropInput, params: BombParameters, *,
                max_flight_time_s: float = 60.0) -> DropResult
```

`max_flight_time_s` 是失败保护，不会截断正常弹道。当前速度相关拉直参数走两段精确
闭式解；历史部署律回退数值积分（需要 SciPy）。

### 2.2 `DropInput`

| 字段 | 单位 | 默认 | 说明 |
|---|---|---|---|
| `height_m` | m | — | 释放高度，必须为正 |
| `speed_x_mps` | m/s | — | 东向地速分量 |
| `speed_y_mps` | m/s | `0.0` | 北向地速分量 |
| `speed_z_mps` | m/s | `0.0` | 天向地速分量 |
| `wind_x_mps` / `wind_y_mps` | m/s | `0.0` | 水平风去向速度 |
| `wind_z_mps` | m/s | `0.0` | 竖直风；**当前模型忽略** |
| `release_x_m` / `release_y_m` | m | `0.0` | 释放点水平坐标 |

`validate()` 校验有限性与高度为正。

### 2.3 `DropResult`

| 字段 | 说明 |
|---|---|
| `landing_x_m` / `landing_y_m` | 落点水平坐标（已含标定偏置） |
| `flight_time_s` | 飞行时间（已含时间标定偏置） |
| `impact_speed_mps` | 撞击速度大小 |
| `impact_vx_mps` / `impact_vy_mps` / `impact_vz_mps` | 撞击速度分量 |
| `deployed` | 飘带是否已完成拉直 |
| `success` | 是否成功求得触地 |
| `message` | 状态说明 |

### 2.4 `BombParameters`

物理与标定参数，全部有默认值。`validate()` 做完整性与互斥性检查。

| 字段 | 默认 | 说明 |
|---|---|---|
| `mass_kg` | 0.398 | 总质量 |
| `cx0_kg_m` | 0.025 | 飘带**完全拉直后**的水平阻力系数 |
| `cx1_kg_s_m2` | 0.0 | 历史三次项，当前固定为零 |
| `cz_kg_m` | 0.092 | 完全拉直后的竖直阻力系数 |
| `ribbon_tension_time_s` | 0.50 | 仅在未提供速度相关参数时使用 |
| `ribbon_transition_duration_s` | 0.10 | 过渡时长 |
| `ribbon_tension_distance_m` | `None` | 等效拉直距离 `K`；与 `ribbon_tension_bias_s` 必须成对提供 |
| `ribbon_tension_bias_s` | `None` | 姿态/机构偏置 `b` |
| `ribbon_length_m` | 1.0 | 飘带长度 |
| `horizontal_baseline_drag_fraction` | 0.15 | 拉直前水平基线阻力比例，∈ (0,1] |
| `vertical_baseline_drag_fraction` | 0.05 | 拉直前竖直基线阻力比例，∈ (0,1] |
| `landing_bias_x_m` / `landing_bias_y_m` | 0.0 | 常量落点标定偏置 |
| `time_measurement_bias_s` | 0.0 | 时间戳标定偏置，不改变弹道 |
| `ribbon_deployment_efficiency`、`ribbon_exposure_threshold_lengths`、`ribbon_exposure_transition_lengths` | `None` | 历史部署律，仅用于读取旧结果文件；三种部署律互斥 |

随包标定值：`cx0_kg_m ≈ 0.3479`、`cz_kg_m ≈ 0.0987`、
`ribbon_tension_distance_m ≈ 0.2885`、`ribbon_tension_bias_s ≈ 1.8168`、
`ribbon_transition_duration_s = 0.01`、`landing_bias_x_m ≈ −0.500`、
`landing_bias_y_m ≈ −0.051`。

### 2.5 诊断函数

| 名称 | 说明 |
|---|---|
| `ribbon_tension_time_from_release(drop, params)` | 按释放时水平相对空气速度求拉直时间 |
| `ribbon_drag_fraction(time_s, params, baseline_fraction)` | 旧的纯时间有效阻力比例，读取旧结果文件用 |
| `deployment_fraction_for_constant_airspeed(time_s, params, airspeed_mps)` | 恒定相对风速下的展开比例，绘图用 |
| `GRAVITY_MPS2` | 9.80665 |

---

## 3. 拟合与诊断

### 3.1 `fit`

```bash
python -m bomb_drop_simulation.fit --xlsx <workbook> [--wind-source background|total_mean]
    [--mass-kg 0.398] [--fit-time-bias] [--max-nfev N] [--output-dir DIR]
    [--landing-bias-bound-m 0.5] [--max-rows N]
```

写出 `fit_results/fit_summary.json` 与 `fit_results/predictions.csv`。

`fit_summary.json` 关键字段：`model_version`、`deployment_law`、`input_workbook`、
`dataset`（sha256/size）、`wind_source`、`sample_count`、`declared_input_envelope`、
`input_envelope`、`parameters`、`residual_mean`、`residual_std`、
`residual_covariance_order`、`residual_covariance`、优化器状态。

`--wind-source total_mean` 只是**诊断用的先知基线**（使用投放后才可知的风），
不得用于生产标定。

Python 接口：`load_observations`、`load_declared_envelope`、`observation_envelope`。

### 3.2 `plot_results`

```bash
python -m bomb_drop_simulation.plot_results [--fit-dir DIR] [--output-dir DIR]
```

写出 `figures/` 下的拟合一致性、残差、飘带过渡与风响应图。需 `matplotlib` 与中文字体。

### 3.3 `report`

```bash
python -m bomb_drop_simulation.report [--fit-summary PATH] [--height 30]
    [--speed 14] [--wind EAST NORTH] [--vertical-speed 0]
```

打印标定输入域，以及提前量随航向（每 30°）的变化表。无外部依赖，可作自检入口。

Python 接口：`format_lead(model, condition) -> str`。
