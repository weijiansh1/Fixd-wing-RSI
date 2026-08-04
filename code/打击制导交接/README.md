# 投弹制导交接包（解析投弹模型版）

本包包含当前可运行版本：滚动 Dubins 进场、PN 横向制导、冻结式纵向投放、投放后返航，以及基于 1,000 次 MuJoCo 随机投放结果拟合的快速解析弹道模型。

## 运行

推荐 Python 3.10+，在包根目录执行：

```powershell
python -m pip install -r requirements.txt
python test.py
```

主仿真读取 `bomb_fit_analytic/fit_summary.json`，并更新 `仿真输出/` 中的两张图：

- `dynamic_dubins_pn_trajectory.png`：进场、攻击、冻结投放和返航局部图；
- `dynamic_guidance_lateral_error.png`：进场路径误差和 PN 虚拟视线误差。

## 核心文件

| 文件 | 用途 |
|---|---|
| `test.py` | 主制导仿真：Dubins、滚动重规划、PN 质点法向加速度、冻结投放与返航。 |
| `bomb_model.py` | 分段解析水瓶—飘带弹道模型。 |
| `bomb_fit_analytic/fit_summary.json` | 当前 1,000 条 MuJoCo 数据的拟合参数和残差协方差；主仿真必需。 |
| `fit_bomb_model.py` | 重新拟合工具。 |
| `plot_bomb_fit_results.py` | 中文拟合结果绘图工具。 |
| `bomb_fit_analytic_figures/` | 当前拟合的中文一致性、残差、风响应和飘带过渡图。 |
| `仿真输出/` | 当前主仿真示例输出。 |

原始 xlsx 数据不包含在本包中。若有原数据，可重新拟合：

```powershell
python fit_bomb_model.py --xlsx "1000次随机仿真结果.xlsx" --max-nfev 30 --output-dir bomb_fit_analytic
python plot_bomb_fit_results.py --fit-dir bomb_fit_analytic --output-dir bomb_fit_analytic_figures
```

## 投弹模型

坐标为东、北、天（z 向上）；水平风是世界坐标中的“去向”速度。投弹模型使用释放瞬间的水平相对气流：

```text
U_rel = || [vx - wx, vy - wy] ||₂
t_taut = max(0, K / U_rel + b)
```

其中 `K` 是等效拉直距离，`b` 是速度无关的有效气动力建立偏置。拉直前后分别采用瓶身基线阻力和完全拉直阻力；水平与竖直二次阻力均使用闭式传播与闭式落地时间反解，因此不依赖 ODE 积分。

当前拟合使用 `mass_kg = 0.398`：0.395 kg 水瓶与水，加上 1 m × 5 cm、面密度 0.06 kg/m² 的飘带约 0.003 kg。

### 明确假设与适用范围

- **竖直风忽略**；水平风可为任意方向。
- 飞机保持设定地速，风仅进入投弹弹道，不直接扰动飞机质点。
- 拟合样本覆盖：高度 25–35 m、地速 12–15 m/s、背景风速不高于 4 m/s。主仿真超出该范围会禁止自动投放。
- 当前 `b ≈ 1.82 s` 是 MuJoCo 数据中的“有效气动力建立延迟”，不是已经验证的真实飘带纯物理拉直时间。实际投放前应以实测数据重新标定 `K`、`b` 与坐标偏置。

## 制导约定

- 初始 Dubins 取最短构型；仅在首次预计时间的三等分前两个时刻滚动更新。
- 更新优先保持现有构型；候选总长不得显著超过当前完整路径，避免航迹跳变。
- PN 段只做横向制导：`a_n = N V_c λ_dot`，法向加速度限制为 `V² / R_turn`。
- 接近目标且航向对齐后进入冻结段；提前量只沿飞行方向计算。到达提前量即投放，随后直飞一段并 Dubins 返回起点。
- 未满足投放门控时，直飞后进入下一次 Dubins 重攻；成功投放则直接返航起点。
- 输出投放落点的纵向/横向误差，不使用二元命中判定。
