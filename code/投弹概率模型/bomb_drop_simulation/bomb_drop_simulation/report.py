"""提前量速查表：不依赖任何上层包的自检入口。

    python -m bomb_drop_simulation.report
    python -m bomb_drop_simulation.report --height 30 --speed 14 --wind 2 -1
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from .lead import LeadModel, ReleaseCondition


def format_lead(model: LeadModel, condition: ReleaseCondition) -> str:
    lead = model.lead(condition)
    heading_deg = math.degrees(math.atan2(*reversed(condition.direction_xy))) % 360.0
    if not lead.valid and not math.isfinite(lead.longitudinal_m):
        return (
            f"航向 {heading_deg:6.1f}°   无解（{'、'.join(lead.reasons)}）"
        )
    flag = "" if lead.valid else f"   ⚠ {'、'.join(lead.reasons)}"
    return (
        f"航向 {heading_deg:6.1f}°   "
        f"提前量 {lead.longitudinal_m:7.2f} m   "
        f"横向漂移 {lead.lateral_m:+6.2f} m   "
        f"飞行时间 {lead.flight_time_s:5.2f} s   "
        f"撞击速度 {lead.impact_speed_mps:5.2f} m/s{flag}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-summary", type=Path, default=None)
    parser.add_argument("--height", type=float, default=30.0, help="释放高度 (m)")
    parser.add_argument("--speed", type=float, default=14.0, help="水平地速 (m/s)")
    parser.add_argument(
        "--wind",
        type=float,
        nargs=2,
        default=(2.0, -1.0),
        metavar=("EAST", "NORTH"),
        help="水平风去向速度 (m/s)",
    )
    parser.add_argument(
        "--vertical-speed", type=float, default=0.0, help="竖直地速，向上为正 (m/s)"
    )
    arguments = parser.parse_args()

    model = LeadModel.from_fit_summary(arguments.fit_summary)
    print("=== 标定输入域 ===")
    print(
        f"高度 {model.envelope.min_height_m:.1f}–{model.envelope.max_height_m:.1f} m，"
        f"地速 {model.envelope.min_horizontal_speed_mps:.1f}–"
        f"{model.envelope.max_horizontal_speed_mps:.1f} m/s，"
        f"水平风 ≤ {model.envelope.max_horizontal_wind_mps:.1f} m/s"
    )
    print()
    print(
        f"=== 提前量随航向变化（高度 {arguments.height:.1f} m，"
        f"地速 {arguments.speed:.1f} m/s，"
        f"风去向 ({arguments.wind[0]:.1f}, {arguments.wind[1]:.1f}) m/s）==="
    )
    for heading_deg in range(0, 360, 30):
        heading = math.radians(heading_deg)
        print(
            format_lead(
                model,
                ReleaseCondition(
                    height_m=arguments.height,
                    ground_speed_mps=arguments.speed,
                    direction_xy=(math.cos(heading), math.sin(heading)),
                    wind_xy_mps=tuple(arguments.wind),
                    vertical_speed_mps=arguments.vertical_speed,
                ),
            )
        )


if __name__ == "__main__":
    main()
