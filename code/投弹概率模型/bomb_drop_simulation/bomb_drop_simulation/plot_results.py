"""Create compact presentation figures from a completed bomb-model fit."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from .model import (
    BombParameters,
    DropInput,
    deployment_fraction_for_constant_airspeed,
    predict_landing,
    ribbon_drag_fraction,
    ribbon_tension_time_from_release,
)


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


MODEL_NAMES = ("landing_x_m", "landing_y_m", "flight_time_s", "impact_speed_mps")
OBSERVED_NAMES = ("landing_x_m", "landing_y_m", "landing_time_s", "impact_speed_mps")
DISPLAY_NAMES = ("落点东向坐标（m）", "落点北向坐标（m）", "下落时间（s）", "撞击速度（m/s）")
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_FIT_DIR = PACKAGE_DIR / "fit_results"
DEFAULT_OUTPUT_DIR = PACKAGE_DIR / "figures"


def read_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    observed = np.array([[float(row[f"observed_{name}"]) for name in OBSERVED_NAMES] for row in rows])
    predicted = np.array([[float(row[f"predicted_{name}"]) for name in MODEL_NAMES] for row in rows])
    return observed, predicted


def equal_limits(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    low = min(float(np.min(a)), float(np.min(b)))
    high = max(float(np.max(a)), float(np.max(b)))
    padding = max((high - low) * 0.05, 0.05)
    return low - padding, high + padding


def plot_parity(observed: np.ndarray, predicted: np.ndarray, output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 8.5), constrained_layout=True)
    for index, axis in enumerate(axes.flat):
        low, high = equal_limits(observed[:, index], predicted[:, index])
        r2 = 1.0 - np.sum((predicted[:, index] - observed[:, index]) ** 2) / np.sum(
            (observed[:, index] - np.mean(observed[:, index])) ** 2
        )
        rmse = float(np.sqrt(np.mean((predicted[:, index] - observed[:, index]) ** 2)))
        axis.scatter(observed[:, index], predicted[:, index], s=10, alpha=0.32, color="#1f77b4", edgecolors="none")
        axis.plot([low, high], [low, high], color="#222222", linewidth=1.2, label="理想一致线")
        axis.set(xlim=(low, high), ylim=(low, high), xlabel=f"MuJoCo 真值：{DISPLAY_NAMES[index]}", ylabel=f"模型预测：{DISPLAY_NAMES[index]}")
        axis.grid(alpha=0.25)
        axis.set_aspect("equal", adjustable="box")
        axis.text(0.04, 0.96, f"$R^2={r2:.3f}$\nRMSE = {rmse:.3f}", transform=axis.transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
    figure.suptitle("投弹模型拟合一致性（1,000 次 MuJoCo 仿真）", fontsize=15)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_residuals(residual: np.ndarray, output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    axis = axes[0, 0]
    axis.scatter(residual[:, 0], residual[:, 1], s=10, alpha=0.3, color="#1f77b4", edgecolors="none")
    covariance = np.cov(residual[:, :2], rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = eigenvalues.argsort()[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    # sqrt(chi-square_2,0.95) = 2.4477
    ellipse = Ellipse(np.mean(residual[:, :2], axis=0), 2 * 2.4477 * np.sqrt(eigenvalues[0]), 2 * 2.4477 * np.sqrt(eigenvalues[1]), angle=angle, fill=False, color="#d62728", linewidth=2, label="95% 误差椭圆")
    axis.add_patch(ellipse)
    axis.axhline(0, color="#222222", linewidth=0.8)
    axis.axvline(0, color="#222222", linewidth=0.8)
    axis.set(xlabel="东向残差（模型 − MuJoCo，m）", ylabel="北向残差（模型 − MuJoCo，m）", title="落点残差分布")
    axis.text(
        0.04, 0.96,
        f"$\\sigma_x={np.std(residual[:, 0], ddof=1):.3f}$ m\n$\\sigma_y={np.std(residual[:, 1], ddof=1):.3f}$ m",
        transform=axis.transAxes, va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    axis.legend(loc="upper right")
    axis.grid(alpha=0.25)
    for index, axis in zip((1, 2, 3), axes.flat[1:]):
        axis.hist(residual[:, index], bins=35, color="#1f77b4", alpha=0.78, edgecolor="white")
        axis.axvline(0, color="#222222", linewidth=1)
        axis.axvline(np.mean(residual[:, index]), color="#d62728", linewidth=1.8, label="均值")
        axis.set(xlabel=f"残差：{DISPLAY_NAMES[index]}", ylabel="样本数", title=f"$\\sigma$ = {np.std(residual[:, index], ddof=1):.3f}")
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("以背景风为输入时的模型残差不确定性", fontsize=15)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_wind_response(params: BombParameters, residual_std: np.ndarray, output: Path) -> None:
    winds = np.linspace(-4.0, 4.0, 81)
    outcomes = [predict_landing(DropInput(height_m=30.0, speed_x_mps=13.0, wind_x_mps=float(wind)), params) for wind in winds]
    landing_x = np.array([item.landing_x_m for item in outcomes])
    time_s = np.array([item.flight_time_s for item in outcomes])
    impact = np.array([item.impact_speed_mps for item in outcomes])
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    axes[0].plot(winds, landing_x, color="#1f77b4", linewidth=2)
    axes[0].fill_between(winds, landing_x - residual_std[0], landing_x + residual_std[0], color="#1f77b4", alpha=0.18, label="±1σ 残差带")
    axes[0].axhline(0, color="#222222", linewidth=0.8)
    axes[0].set(ylabel="纵向落点位移（m）")
    axes[0].legend()
    axes[1].plot(winds, time_s, color="#ff7f0e", linewidth=2)
    axes[1].fill_between(winds, time_s - residual_std[2], time_s + residual_std[2], color="#ff7f0e", alpha=0.18, label="±1σ 残差带")
    axes[1].set(ylabel="下落时间（s）")
    axes[1].legend()
    axes[2].plot(winds, impact, color="#2ca02c", linewidth=2)
    axes[2].fill_between(winds, impact - residual_std[3], impact + residual_std[3], color="#2ca02c", alpha=0.18, label="±1σ 残差带")
    axes[2].set(ylabel="撞击速度（m/s）")
    axes[2].legend()
    for axis in axes:
        axis.axvline(0, color="#222222", linewidth=0.8)
        axis.set(xlabel="纵向背景风（m/s）\n负值：逆风；正值：顺风")
        axis.grid(alpha=0.25)
    figure.suptitle("模型风响应：释放高度 30 m，初始速度 13 m/s", fontsize=15)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_transition(params: BombParameters, output: Path) -> None:
    if params.ribbon_tension_distance_m is not None:
        time_s = np.linspace(0.0, 3.2, 500)
        figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        for airspeed, color in zip((5.0, 10.0, 15.0), ("#1f77b4", "#ff7f0e", "#2ca02c")):
            drop = DropInput(height_m=30.0, speed_x_mps=airspeed)
            tension_time = ribbon_tension_time_from_release(drop, params)
            fraction = [1.0 / (1.0 + np.exp(-np.clip(2.0 * np.log(9.0) / params.ribbon_transition_duration_s * (t - tension_time), -60.0, 60.0))) for t in time_s]
            axis.plot(time_s, fraction, color=color, linewidth=2, label=f"水平相对气流 {airspeed:.0f} m/s（拉直：{tension_time:.2f} s）")
        axis.set(xlabel="释放后时间（s）", ylabel="飘带展开比例", ylim=(-0.03, 1.05), title="拉直时刻随水平相对气流反比变化")
        axis.grid(alpha=0.25)
        axis.legend(loc="lower right")
        figure.savefig(output, dpi=180)
        plt.close(figure)
        return
    if params.ribbon_exposure_threshold_lengths is None and params.ribbon_deployment_efficiency is None:
        # Preserve readable charts for the archived v1 result files.
        time_s = np.linspace(0.0, 3.2, 500)
        horizontal = [ribbon_drag_fraction(t, params, params.horizontal_baseline_drag_fraction) for t in time_s]
        vertical = [ribbon_drag_fraction(t, params, params.vertical_baseline_drag_fraction) for t in time_s]
        figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        axis.plot(time_s, horizontal, color="#1f77b4", linewidth=2, label="水平有效阻力比例")
        axis.plot(time_s, vertical, color="#ff7f0e", linewidth=2, label="竖直有效阻力比例")
        axis.axvline(params.ribbon_tension_time_s, color="#222222", linestyle="--", linewidth=1.2, label=f"旧模型拉直时刻 = {params.ribbon_tension_time_s:.2f} s")
        axis.set(xlabel="释放后时间（s）", ylabel="完全拉直阻力比例", ylim=(-0.03, 1.05), title="旧版固定时间飘带过渡（仅用于历史结果）")
        axis.grid(alpha=0.25)
        axis.legend(loc="lower right")
        figure.savefig(output, dpi=180)
        plt.close(figure)
        return
    time_s = np.linspace(0.0, 3.2, 500)
    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for airspeed, color in zip((5.0, 10.0, 15.0), ("#1f77b4", "#ff7f0e", "#2ca02c")):
        deployment = deployment_fraction_for_constant_airspeed(time_s, params, airspeed)
        if params.ribbon_exposure_threshold_lengths is not None:
            t50 = params.ribbon_exposure_threshold_lengths * params.ribbon_length_m / airspeed
            label = f"相对气流 {airspeed:.0f} m/s（50%：{t50:.2f} s）"
        else:
            t90 = np.log(10.0) * params.ribbon_length_m / (params.ribbon_deployment_efficiency * airspeed)
            label = f"相对气流 {airspeed:.0f} m/s（90%：{t90:.2f} s）"
        axis.plot(time_s, deployment, color=color, linewidth=2, label=label)
    axis.set(xlabel="释放后时间（s）", ylabel="飘带展开比例", ylim=(-0.03, 1.05), title="速度相关的飘带展开：相对气流越大，拉直越快")
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", type=Path, default=DEFAULT_FIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.fit_dir / "fit_summary.json").open(encoding="utf-8") as file:
        summary = json.load(file)
    params = BombParameters(**summary["parameters"])
    observed, predicted = read_predictions(args.fit_dir / "predictions.csv")
    residual = predicted - observed
    plot_parity(observed, predicted, args.output_dir / "fit_parity.png")
    plot_residuals(residual, args.output_dir / "fit_residuals.png")
    plot_wind_response(params, np.std(residual, axis=0, ddof=1), args.output_dir / "wind_response.png")
    plot_transition(params, args.output_dir / "ribbon_transition.png")
    print(f"Wrote figures to {args.output_dir}")


if __name__ == "__main__":
    main()
