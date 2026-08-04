# 投弹模型数据

`raw/mujoco_random_drops_1000.xlsx` 是投弹均值模型与残差协方差的原始 MuJoCo 标定数据，不是运行时依赖。

- 原始文件名：`1000次随机仿真结果.xlsx`
- 数据清单：`dataset.json`
- 有效样本：`Runs` 工作表中的 1000 个 `landed` 样本
- 生产拟合风输入：释放前可知的 `background_wind_*`
- `time_mean_total_wind_*`：投放结束后才能获得，只允许用于诊断

原始数据只读保存。重新拟合应将结果写入 `bomb_drop_simulation/fit_results/`，不得覆盖或修改本目录中的 xlsx：

```bash
python -m bomb_drop_simulation.fit
python -m bomb_drop_simulation.plot_results
```

迁移、替换数据时必须同步更新 `dataset.json` 的路径、大小、SHA-256、工作表结构和输入域，并重新执行全部测试。
