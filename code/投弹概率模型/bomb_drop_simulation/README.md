# 投弹模拟包 `bomb_drop_simulation`

飘带稳定投放物的解析弹道模型，对外**只回答提前量**。

本包不知道目标在哪、不知道航线怎么规划、不计算释放点坐标，也不依赖任何上层包。
它与轨迹规划包的接缝就是提前量。

- 版本：1.0.0，API 版本 1
- Python ≥ 3.10，运行期依赖：`numpy`、`scipy`
- 配套包：`trajectory_planning`（消费本包的提前量）
- API 逐项说明见 [`docs/API.md`](docs/API.md)

## 一、分包边界

```text
┌──────────────────────┐   ReleaseCondition   ┌────────────────────────────┐
│ trajectory_planning  │ ───────────────────► │ bomb_drop_simulation       │
│                      │                      │                            │
│ 释放点几何在那边完成   │ ◄─────────────────── │ 只算提前量 + 自带标定输入域  │
└──────────────────────┘     ReleaseLead      └────────────────────────────┘
```

| 方向 | 类型 | 内容 |
|---|---|---|
| 规划 → 投弹 | `ReleaseCondition` | 高度、地速大小、地速航迹方向、水平风、垂直地速 |
| 投弹 → 规划 | `ReleaseLead` | 纵向提前量、横向漂移、飞行时间、是否可用、不可用原因 |

规划侧据此反推释放点，这一步**不在本包**：

```text
displacement  = longitudinal_m * d + lateral_m * left(d)
release_point = target_at_impact - displacement
```

这样分的理由：弹道是物理问题，只依赖释放状态；释放点是几何问题，依赖目标位置、
目标运动和攻击方向——那些全是规划侧的信息。让本包去算释放点会把目标坐标、目标速度
和攻击轴线一路灌进弹道模型，接口面积成倍膨胀，两侧都无法单独测试。

### 接缝按字段名定义，不按类型定义

规划包只读取 `ReleaseLead` 的五个字段：`longitudinal_m`、`lateral_m`、
`flight_time_s`、`valid`、`reasons`。本包的 `LeadModel` 天然满足该协议，两边都不需要
import 对方，可各自独立安装、独立测试、独立交付。

`LeadModel.lead()` 同样按字段名接收条件：任何具备 `height_m`、`ground_speed_mps`、
`direction_xy`、`wind_xy_mps`、`vertical_speed_mps` 的对象都能传入，不必是本包的
`ReleaseCondition`。

> **重要约定**：`ReleaseLead.reasons` 只写“为什么不可用”。给一个 `valid=True` 的解
> 附带提示性 `reasons`，会让规划侧的投放门控出现永远无法清除的阻塞项，任务将永不投放。

## 二、模型

### 2.1 结构

分段闭式二次阻力点质量模型，无需 ODE 求解：

- 瓶体自释放瞬间起即有阻力；
- 系留的 1 m × 5 cm 飘带在拉直瞬间使有效阻力发生一次跃变；
- 生产模型把已识别的 0.01 s 过渡近似为**两段常系数**的锐切换，每段有闭式解；
- 水平阻力各向同性，风向任意；**竖直风被刻意忽略**。

飘带拉直时间随释放时的水平相对空气速度变化：

```text
t_taut = K / |v_air,xy| + b
```

`K` 是等效拉直距离，`b` 是与速度无关的姿态/机构偏置。逆流越强，拉直越早。

### 2.2 坐标与符号

- ENU：`x=东`、`y=北`、`z=上`；风是世界系中的**去向**速度，故 `v_air = v_ground − wind`。
- 弹体继承飞机**地速**，因此 `ReleaseCondition.ground_speed_mps` 必须是地速而非空速，
  `direction_xy` 必须是**地速航迹方向**而非机体航向（有偏流时两者不同）。
- `longitudinal_m` **允许为负**：强逆风且弹体相对地面倒退时，预释放点位于目标之后，
  符号必须保留。
- `lateral_m` 以飞行方向的**左法向**为正。

### 2.3 标定

参数由 1000 组 MuJoCo 随机投放样本拟合：先拟合物理均值参数，再估计残差协方差并以其
作为可行 GLS 权重重拟合。残差协方差是模型的随机部分，没有再注入第二个任意高斯扰动。

生产拟合使用的风输入是**释放前可知的** `background_wind_*`；`time_mean_total_wind_*`
在投放结束后才能获得，只允许用于诊断。

当前质量 `0.398 kg`，含约 `0.395 kg` 水瓶与水、约 `0.003 kg` 飘带。

### 2.4 标定输入域

| 量 | 范围 |
|---|---|
| 释放高度 | 25–35 m |
| 水平地速 | 12–15 m/s |
| 水平风速 | 0–4 m/s |
| 垂直地速 | \|v_z\| ≤ 0.5 m/s |

超出该域时均值弹道仍能计算，但 `valid=False`，并在 `reasons` 中给出越界项。
前三项从 `fit_results/fit_summary.json` 的 `declared_input_envelope` 读取，
第四项是本包的默认约束。

## 三、模块职责

| 模块 | 职责 |
|---|---|
| `lead.py` | **接缝**：`ReleaseCondition`、`ReleaseLead`、`LeadEnvelope`、`LeadModel`、`compute_lead`。 |
| `model.py` | 解析弹道内核与 `predict_landing` 落点预测。 |
| `fit.py` | MuJoCo 样本参数拟合，写出 `fit_results/`。 |
| `plot_results.py` | 拟合诊断绘图，写出 `figures/`。 |
| `report.py` | 提前量速查表，不依赖任何上层包的自检入口。 |

## 四、最小接入

```python
from bomb_drop_simulation import LeadModel, ReleaseCondition

model = LeadModel.from_fit_summary()

lead = model.lead(ReleaseCondition(
    height_m=30.0,
    ground_speed_mps=14.0,
    direction_xy=(1.0, 0.0),      # 地速航迹方向，自动归一化
    wind_xy_mps=(2.0, -1.0),      # 去向速度
))

if lead.valid:
    print(lead.longitudinal_m, lead.lateral_m, lead.flight_time_s)
else:
    print("禁止自动投放：", lead.reasons)
```

配合轨迹规划包：

```python
from bomb_drop_simulation import LeadModel
from trajectory_planning import StrikeMissionExecutor

executor = StrikeMissionExecutor.from_lead_provider(LeadModel.from_fit_summary())
```

不需要任何适配代码——`LeadModel` 直接满足规划包的 `ReleaseLeadProvider` 协议。

需要完整落点而不只是提前量时，可直接使用底层接口：

```python
from bomb_drop_simulation import BombParameters, DropInput, predict_landing
```

## 五、验证

```bash
python -m pip install -e .
python -m unittest discover -s tests -v      # 40 项
python -m bomb_drop_simulation.report        # 提前量随航向变化速查表
```

参考量级（高度 30 m、地速 14 m/s、风去向 (2, −1) m/s）：飞行时间约 3.77–3.78 s；
提前量随航向在约 6.3–20.4 m 之间变化，顺风最长、逆风最短；横向漂移在 −5.9 至 +5.9 m
之间，侧风时最大。

重新拟合与诊断图（需 `openpyxl`、`matplotlib`）：

```bash
python -m bomb_drop_simulation.fit --xlsx data/bomb_model/raw/mujoco_random_drops_1000.xlsx --max-nfev 30
python -m bomb_drop_simulation.plot_results
```

诊断图使用中文标注，运行环境需安装 `Microsoft YaHei`、`SimHei` 或 `Arial Unicode MS`
中至少一种字体。`report.py` 与全部测试不依赖字体。

## 六、当前模型边界

- 竖直风被忽略；水平风方向任意。
- 飞机保持设定地速，风只进入弹道，不直接扰动飞机质点（这是规划侧的模型边界，
  本包只按传入的地速与风计算）。
- 模型带常量落点标定偏置：`landing_bias_x_m = −0.50 m`、`landing_bias_y_m = −0.05 m`。
  它直接进入提前量——**无风情况下的“横向漂移”就是该偏置**，不是气动效应。
- 飘带气动力建立偏置来自 MuJoCo 数据拟合，真实投放前仍需使用实测数据重新标定。
- 随包的 `fit_summary.json` 由早于输入域字段的一次拟合产生，其 `declared_input_envelope`
  与 `input_envelope` 已按原始工作簿 `Parameters` 表核对后补齐，拟合参数未改动。
  重新拟合会由 `fit.py` 正常写出这两段。

## 七、目录结构

```text
bomb_drop_simulation/
├── README.md                         # 本文档（工程说明）
├── docs/API.md                       # API 说明
├── pyproject.toml
├── requirements.txt
├── bomb_drop_simulation/
│   ├── __init__.py                   # 公开 API
│   ├── lead.py                       # ★ 提前量接缝
│   ├── model.py                      # 解析弹道内核
│   ├── fit.py                        # 参数拟合
│   ├── plot_results.py               # 拟合诊断绘图
│   ├── report.py                     # 提前量速查表
│   ├── fit_results/                  # 拟合参数、逐样本预测与残差
│   ├── figures/                      # 拟合诊断图
│   └── py.typed
├── data/bomb_model/                  # 只读标定数据与数据清单
└── tests/                            # 40 项单元测试
```
