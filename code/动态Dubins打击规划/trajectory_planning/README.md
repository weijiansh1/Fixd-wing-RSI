# 轨迹规划包 `trajectory_planning`

固定翼察打无人机打击链的**飞行侧**：进场轨迹规划、末端制导、投放门控与任务状态机。

本包**不含弹道模型**。投弹点通过 `ReleaseLeadProvider` 接口从外部取得——这就是与
投弹模拟包的分包接缝。没有安装任何弹道包时，本包仍可完整构建、运行和通过全部测试。

- 版本：1.0.0，API 版本 1
- Python ≥ 3.10，唯一必需依赖：`numpy`
- 配套包：`bomb_drop_simulation`（可选，提供标定后的提前量）
- API 逐项说明见 [`docs/API.md`](docs/API.md)

## 一、分包边界

```text
┌────────────────────────────────────┐  ReleaseCondition   ┌──────────────────────┐
│  trajectory_planning               │ ──────────────────► │ bomb_drop_simulation │
│                                    │                     │                      │
│  · Dubins 路径与顺/逆风攻击轴线      │                     │  · 解析弹道模型       │
│  · 滚动重规划与 PN 切换             │ ◄────────────────── │  · 只算提前量         │
│  · PN 末制导 / 冻结直飞             │    ReleaseLead      │  · 自带标定输入域      │
│  · 视觉目标门限                     │                     │                      │
│  · 任务状态机与投放门控              │                     │                      │
└────────────────────────────────────┘                     └──────────────────────┘
        释放点几何在本包完成                                      弹道精度在对面负责
```

接缝只传两个结构体，方向单一，两个包互不 import：

| 方向 | 类型 | 内容 |
|---|---|---|
| 规划 → 投弹 | `ReleaseCondition` | 高度、地速大小、地速航迹方向、水平风、垂直地速 |
| 投弹 → 规划 | `ReleaseLead` | 纵向提前量、横向漂移、飞行时间、是否可用、不可用原因 |

释放点由**本包**算出，不由投弹包算：

```text
displacement  = longitudinal_m * d + lateral_m * left(d)
release_point = target_at_impact - displacement
```

这样分的理由：弹道是物理问题，只依赖释放状态；释放点是几何问题，依赖目标位置、
目标运动和攻击方向——后者全部是规划侧的信息。让投弹包去算释放点会把目标坐标、
目标速度和攻击轴线一路灌进弹道模型，接口面积成倍膨胀，且两侧都无法单独测试。

### 接缝按字段名定义，不按类型定义

本包只读取 `ReleaseLead` 的五个字段：`longitudinal_m`、`lateral_m`、
`flight_time_s`、`valid`、`reasons`。任何具备这些同名属性的对象都能直接接入，
**不需要**继承本包的类型，也**不需要** import 本包。`bomb_drop_simulation.LeadModel`
天然满足该协议，无需任何适配代码。

对应地，本包也不依赖返回值上的任何方法。提供方只需保证字段，不必保证行为。

## 二、模块职责

| 模块 | 职责 |
|---|---|
| `contracts.py` | 上半部分是导航输入契约（ENU 位置/速度/风/目标/时间戳），下半部分是任务契约（状态、事件、单拍输入 `MissionTick`、单拍输出 `MissionOutput`、横向制导指令、投放指令）。 |
| `models.py` | 平面位姿与规划内核使用的约简状态。 |
| `dubins.py` | 六类有界曲率 Dubins 路径、最短路径、定步长采样。 |
| `planner.py` | 顺/逆风攻击轴线、综合代价、滚动重规划、PN 切换、冻结快照。 |
| `guidance.py` | 带最小转弯半径限幅的 PN，以及冻结释放线的有界截获角航线保持律。 |
| `release_point.py` | **接缝**：提前量协议、内置提供方、释放点求解、冻结与投放门控。 |
| `vision.py` | 视觉 ENU 目标的时效、置信度、修正量门限；不合格回退标称目标。 |
| `mission.py` | `StrikeMissionExecutor`：唯一的任务状态机。 |
| `simulation.py` | 闭环联调入口，纯文本输出，无需中文字体。 |

## 三、与飞控的职责划分

- **进场段** `DUBINS_APPROACH`：输出里只有轨迹 `planning_update.plan.positions_enu_m`，
  **没有**横向指令。航迹跟踪是飞控的职责。
- **末端两段** `PN_ATTACK` 与 `RELEASE_RUN`：输出 `LateralGuidanceCommand`，含法向
  加速度、航向角速率和期望航向，均已按最小转弯半径限幅。
- **投放**：`PayloadReleaseCommand` 是一次性指令。执行器**不假设**自己的指令已生效，
  必须由飞控通过下一拍的 `MissionTick.payload_released` 回执确认；超时未回执则中止。
- 执行器不控制空速与高度，不接触硬件，不阻塞，也不持有自己的时钟——所有判断都来自
  `MissionTick` 内的时间戳，因此同一对象在仿真、回放和机上行为一致。

## 四、任务状态机

```text
IDLE ──► DUBINS_APPROACH ──► PN_ATTACK ──► RELEASE_RUN ──► RELEASE_COMMAND_SENT ──► RELEASED
              ▲                   │              │                    │
              └──── 重攻 ─────────┴──────────────┘                    └── 回执超时 ──► ABORTED
                 （越过释放点且仍有攻击轮次）
```

任意状态下 `MissionTick.abort_requested` 立即进入 `ABORTED`；`RELEASED` 与 `ABORTED`
为终止态。事件流按序给出 `STARTED → PN_STARTED → RELEASE_SOLUTION_FROZEN →
RELEASE_COMMAND_ISSUED → RELEASE_CONFIRMED`，可直接进日志。

## 五、最小接入

生产接入（配合投弹模拟包）：

```python
from bomb_drop_simulation import LeadModel
from trajectory_planning import MissionTick, StrikeMissionExecutor

executor = StrikeMissionExecutor.from_lead_provider(LeadModel.from_fit_summary())

output = executor.step(MissionTick(
    navigation=request,          # trajectory_planning.PlanningRequest
    vision=observation,          # 可选；VisionTargetObservation 或 None
    payload_armed=True,
    release_authorized=True,
    payload_released=payload.was_released(),
))

if output.guidance_command is not None:
    autopilot.apply_lateral(output.guidance_command)
elif output.planning_update is not None:
    autopilot.follow(output.planning_update.plan.positions_enu_m)

if output.payload_command is not None:
    payload.release(output.payload_command)
```

独立运行（未标定，仅演示与测试）：

```python
from trajectory_planning import StrikeMissionExecutor, VacuumLeadProvider

executor = StrikeMissionExecutor.from_lead_provider(VacuumLeadProvider())
```

`output.blockers` 始终给出“当前为什么还不能投放”的原因清单，可直接展示给操作员。

## 六、内置提前量提供方

| 实现 | 用途 | 能否用于真实投放 |
|---|---|---|
| `VacuumLeadProvider` | 无阻力真空弹道，`t=(v_up+√(v_up²+2gh))/g`、`lead=v·t`、`drift=0` | **不能** |
| `ConstantLeadProvider` | 固定提前量，台架与回归测试 | **不能** |
| `bomb_drop_simulation.LeadModel` | MuJoCo 标定的分段闭式二次阻力模型 | 能（在标定域内） |

内置实现存在的唯一理由是让本包可以独立交付、独立测试。真实投放必须接入标定模型。

## 七、门控条件

投放需要同时满足：

1. 挂载已解保险、已获投放授权（`payload_armed`、`release_authorized`）；
2. 提前量提供方判定 `valid=True`（标定输入域校验在提供方一侧，本包只转发其 `reasons`）；
3. 冻结窗口内（默认剩余 0–110 m）、横向误差 ≤ 3 m、航向误差 ≤ 4°；
4. 转弯率不超过 `freeze_max_heading_rate_rps`（默认 0.10 rad/s）——正在大幅修正时冻结，
   锁定的方向与随后的直飞不一致。

冻结后 Dubins 停止重规划，飞机沿冻结释放线直飞，到达释放点发出一次性投放指令。

> **提供方注意**：`ReleaseLead.reasons` 只能写“为什么不可用”。给一个 `valid=True`
> 的解附带提示性 `reasons` 会让门控出现永远无法清除的阻塞项，任务将永不投放。
> 本包的门控只在 `valid=False` 时采纳 `reasons`，但提供方仍应遵守该约定。

## 八、设计要点

### 8.1 释放方向取地速航迹，不取风轴

弹体继承飞机地速，`ReleaseCondition` 按 `ground_speed * direction` 描述释放状态，
因此 `direction` 只有取**地速航迹方向**时，弹道解才不需要对后续机动做任何假设。

风轴是一条**指令航线**，而 PN 捕获的是**点**不是线：末制导把飞机收敛到释放点上，
其航向收敛到视线方向，与风轴之间会留下由进入几何决定的残差角（实测约 10°）。
以风轴对准作为投放门限会卡在这个 PN 无法消除的残差上，导致**永远不投放**。

改用地速航迹后，门控自身的量就成了决策量：

- `along_track_remaining_m` —— 到释放点的剩余距离，即投放倒计时；
- `cross_track_error_m` —— **当前立即投放会产生的横向脱靶量**，正是 PN 要压到零的量。

PN 的瞄准点在目标基础上按预测横向漂移反向平移（`aimpoint = target_at_impact −
lateral_drift · left`），因此横向由 PN 负责、纵向由释放点负责，两者不重叠。

`freeze_heading_tolerance_rad` / `release_heading_tolerance_rad` 在本设计下度量的是
**航向与地速航迹之差**，即偏流角。用 `VelocityReference.GROUND` 且未显式给航向时它
恒为零；显式给出机体航向时，大侧风下偏流角可能超过 4°，需相应放宽。

### 8.2 视觉默认不驱动进场规划

`MissionConfig.vision_updates_approach_plan` 默认 `False`。规划器在目标变化时立即
重规划，而每条新路径都以当前机体位姿为起点；未平滑的视觉抖动会让规划以数赫兹重锚，
飞机永远收敛不到进入点（实测直接导致任务失败）。视觉只精化 PN 瞄准点和释放点。
若上游已做平滑，可打开该开关，并把 `planning_target_update_threshold_m` 设在其噪声之上。

### 8.3 进入点距离必须留出末制导收敛余量

`attack_axis_distance_m`（R_f）减去提前量，才是 PN 可用的收敛距离。提前量 20–35 m 时，
R_f = 70 m 只剩不到 3 s 用于把横向误差、航向误差和转弯率同时压进冻结容差，实测会
反复越过释放点触发重攻。演示场景取 R_f = 110 m。

## 九、已知集成特性

- **跟踪 Dubins 轨迹必须使用采样点自带的 `headings_rad`。** 仅对位置做纯追踪会稳定在
  远大于规划值的转弯半径上：新路径始终锚定在飞机当前位姿，横向误差恒为零，只有路径
  自身的曲率能告诉飞机该转多急。
- **规划器每次重规划都以当前位姿为起点，不做前段拼接。** 跟踪滞后会在每个周期累积成
  不同的 Dubins 构型，1 s 周期下会出现绕圈。演示场景取 2 s 周期。若上游需要更快的滚动
  周期，建议在规划器中按前视点拼接，或使用低滞后的航迹跟踪器。
- **无风时进场轴线由视线方向构造**，顺风进入点会落在飞机当前位置附近，从而立即切入
  PN。这是既有规划器的定义，不是执行器的行为。

## 十、验证

```bash
python -m pip install -e .
python -m unittest discover -s tests -v          # 93 项，不需要任何弹道包
python -m trajectory_planning.simulation          # 自动使用已安装的标定模型
python -m trajectory_planning.simulation --vacuum-lead --no-vision
```

`simulation.py` 中除执行器外都是外部子系统的替身：定地速质点加航迹跟踪器代表飞控，
带偏置和噪声的 ENU 航迹代表视觉定位，延迟一拍的回执代表挂载接口。真值与制导共用同一个
提前量提供方，因此报告的脱靶量完全归属于本包的职责——释放点几何与投放时机。

参考量级（演示场景，`bomb_drop_simulation` 已安装）：无视觉时脱靶量约 1.2 m；
接入演示用视觉（偏置 1.5/−1.0 m、噪声 σ=0.6 m）后约 2.4 m，其中约 2.8 m 来自目标
估计偏差本身。仅用内置真空提前量时约 1.0 m（真值与制导同源，只反映几何与时机误差）。

## 十一、目录结构

```text
trajectory_planning/
├── README.md                     # 本文档（工程说明）
├── docs/API.md                   # API 说明
├── pyproject.toml
├── requirements.txt
├── trajectory_planning/
│   ├── __init__.py               # 公开 API
│   ├── contracts.py              # 导航输入契约 + 任务契约
│   ├── models.py                 # 平面位姿与约简状态
│   ├── dubins.py                 # 有界曲率路径内核
│   ├── planner.py                # 攻击轴线与滚动规划
│   ├── guidance.py               # PN + 冻结直飞航线保持
│   ├── release_point.py          # ★ 投弹点接缝
│   ├── vision.py                 # 视觉目标门限
│   ├── mission.py                # 任务状态机
│   ├── simulation.py             # 闭环联调入口
│   └── py.typed
└── tests/                        # 93 项单元与集成测试
```
