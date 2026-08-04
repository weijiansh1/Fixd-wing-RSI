"""闭环检查：进场 → PN → 冻结 → 投放全链路。

本文件**只使用本包内置的提前量提供方**。这是刻意的：轨迹规划包必须能在没有
安装任何弹道模型的情况下完整通过测试。真值与制导共用同一个提供方，因此这里
报告的脱靶量完全归属于本包的职责——释放点几何与投放时机；弹道精度属于投弹包
的职责，在那边验证。
"""

from dataclasses import replace
import math
import unittest

from trajectory_planning import (
    ConstantLeadProvider,
    MissionEventType,
    MissionState,
    ReleaseGateConfig,
    VacuumLeadProvider,
)
from trajectory_planning.simulation import (
    ScenarioConfig,
    default_lead_provider,
    format_report,
    run_mission,
)


class MissionIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = VacuumLeadProvider()

    def test_nominal_engagement_releases_close_to_the_target(self) -> None:
        result = run_mission(ScenarioConfig(), self.provider, use_vision=False)
        self.assertIs(result.final_state, MissionState.RELEASED)
        self.assertTrue(result.released)
        self.assertLess(result.impact_miss_distance_m, 3.0)
        self.assertAlmostEqual(result.target_estimate_error_m, 0.0, places=9)

    def test_event_sequence_follows_the_documented_lifecycle(self) -> None:
        result = run_mission(ScenarioConfig(), self.provider, use_vision=False)
        self.assertEqual(
            [event.event_type for event in result.events],
            [
                MissionEventType.STARTED,
                MissionEventType.PN_STARTED,
                MissionEventType.RELEASE_SOLUTION_FROZEN,
                MissionEventType.RELEASE_COMMAND_ISSUED,
                MissionEventType.RELEASE_CONFIRMED,
            ],
        )
        timestamps = [event.timestamp_s for event in result.events]
        self.assertEqual(timestamps, sorted(timestamps))

    def test_prediction_at_release_matches_the_simulated_impact(self) -> None:
        """真值与制导共用提供方时，预测落点应与实际落点几乎重合。

        预测用的是冻结解的位移，实际用的是投放瞬间状态重算的位移；两者的差异
        只反映冻结方向与实际投放方向之间的残差。
        """
        result = run_mission(ScenarioConfig(), self.provider, use_vision=False)
        gap_m = math.dist(result.predicted_landing_xy_m, result.impact_xy_m)
        # 二者只可能相差“冻结航向与实际投放航向之差”所旋转出的弧长，因此上界是
        # 提前量 × tan(投放航向容差)，而不是一个随意的小量。
        bound_m = abs(result.frozen_lead_longitudinal_m) * math.tan(
            ReleaseGateConfig().release_heading_tolerance_rad
        )
        self.assertLessEqual(gap_m, bound_m + 0.1)

    def test_vision_bias_carries_into_the_miss_distance(self) -> None:
        result = run_mission(ScenarioConfig(), self.provider, use_vision=True)
        self.assertIs(result.final_state, MissionState.RELEASED)
        self.assertGreater(result.target_estimate_error_m, 0.5)
        # 制导瞄准的是估计目标，脱靶量不可能显著优于估计偏差本身。
        self.assertLess(
            abs(result.impact_miss_distance_m - result.target_estimate_error_m), 2.0
        )

    def test_engagement_is_deterministic_for_a_fixed_seed(self) -> None:
        first = run_mission(ScenarioConfig(), self.provider, use_vision=True)
        second = run_mission(ScenarioConfig(), self.provider, use_vision=True)
        self.assertEqual(first.release_time_s, second.release_time_s)
        self.assertEqual(first.impact_xy_m, second.impact_xy_m)

    def test_an_invalid_lead_prevents_release_for_the_whole_run(self) -> None:
        """提供方判定越界时，全程不得投放。"""
        provider = ConstantLeadProvider(
            longitudinal_m=34.0,
            flight_time_s=2.5,
            valid=False,
            reasons=("WIND_OUTSIDE_MODEL_ENVELOPE",),
        )
        result = run_mission(ScenarioConfig(), provider, use_vision=False)
        self.assertFalse(result.released)
        self.assertIn("WIND_OUTSIDE_MODEL_ENVELOPE", result.blockers_seen)

    def test_release_is_blocked_without_authorization(self) -> None:
        scenario = replace(ScenarioConfig(), duration_s=60.0)
        result = run_mission(
            scenario, self.provider, use_vision=False, release_authorized=False
        )
        self.assertFalse(result.released)
        self.assertIn("RELEASE_NOT_AUTHORIZED", result.blockers_seen)

    def test_release_is_blocked_without_arming(self) -> None:
        scenario = replace(ScenarioConfig(), duration_s=60.0)
        result = run_mission(
            scenario, self.provider, use_vision=False, payload_armed=False
        )
        self.assertFalse(result.released)
        self.assertIn("PAYLOAD_NOT_ARMED", result.blockers_seen)

    def test_report_renders_for_a_completed_run(self) -> None:
        report = format_report(
            run_mission(ScenarioConfig(), self.provider, use_vision=False)
        )
        self.assertIn("RELEASED", report)
        self.assertIn("脱靶量", report)


class LeadProviderSelectionTest(unittest.TestCase):
    def test_default_provider_is_usable_without_any_bomb_package(self) -> None:
        """默认提供方必须始终可用，无论是否安装了弹道模型包。"""
        self.assertTrue(hasattr(default_lead_provider(), "lead"))

    def test_a_foreign_duck_typed_provider_is_accepted(self) -> None:
        """接缝按字段名定义，任何具备同名属性的实现都能接入。"""

        class ForeignLead:
            longitudinal_m = 34.0
            lateral_m = 0.0
            flight_time_s = 2.5
            valid = True
            reasons = ()

        class ForeignProvider:
            def lead(self, condition):
                return ForeignLead()

        result = run_mission(ScenarioConfig(), ForeignProvider(), use_vision=False)
        self.assertIs(result.final_state, MissionState.RELEASED)


if __name__ == "__main__":
    unittest.main()
