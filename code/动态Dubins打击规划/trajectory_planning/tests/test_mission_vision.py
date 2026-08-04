import unittest

from trajectory_planning import TargetSource, VisionTargetSelector, VisionTrackConfig

try:  # ``discover -s tests`` imports these as top-level modules.
    from .mission_support import TARGET_XY_M, observation_at, request_at
except ImportError:  # pragma: no cover - depends on the discovery root
    from mission_support import TARGET_XY_M, observation_at, request_at


class VisionTargetSelectorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.selector = VisionTargetSelector(
            VisionTrackConfig(
                max_age_s=0.5,
                future_tolerance_s=0.05,
                min_confidence=0.5,
                max_nominal_correction_m=25.0,
            )
        )

    def test_missing_observation_falls_back_to_nominal(self) -> None:
        resolved = self.selector.resolve(request_at(1.0), None)
        self.assertIs(resolved.source, TargetSource.NOMINAL)
        self.assertEqual(resolved.position.horizontal_m, TARGET_XY_M)
        self.assertEqual(resolved.vision_rejection_reasons, ("VISION_UNAVAILABLE",))
        self.assertIsNone(resolved.observation_age_s)

    def test_fresh_track_is_accepted(self) -> None:
        resolved = self.selector.resolve(
            request_at(1.0), observation_at(0.9, x_m=52.0, y_m=48.0)
        )
        self.assertIs(resolved.source, TargetSource.VISION)
        self.assertEqual(resolved.vision_rejection_reasons, ())
        self.assertAlmostEqual(resolved.position.x_m, 52.0)
        self.assertAlmostEqual(resolved.position.y_m, 48.0)
        self.assertAlmostEqual(resolved.observation_age_s, 0.1)

    def test_stale_track_is_rejected(self) -> None:
        resolved = self.selector.resolve(request_at(2.0), observation_at(1.0))
        self.assertIs(resolved.source, TargetSource.NOMINAL)
        self.assertIn("VISION_STALE", resolved.vision_rejection_reasons)

    def test_low_confidence_track_is_rejected(self) -> None:
        resolved = self.selector.resolve(
            request_at(1.0), observation_at(1.0, confidence=0.2)
        )
        self.assertIs(resolved.source, TargetSource.NOMINAL)
        self.assertIn("VISION_LOW_CONFIDENCE", resolved.vision_rejection_reasons)

    def test_large_correction_is_rejected(self) -> None:
        resolved = self.selector.resolve(
            request_at(1.0), observation_at(1.0, x_m=100.0, y_m=100.0)
        )
        self.assertIs(resolved.source, TargetSource.NOMINAL)
        self.assertIn(
            "VISION_CORRECTION_TOO_LARGE", resolved.vision_rejection_reasons
        )

    def test_timestamp_from_the_future_is_rejected(self) -> None:
        resolved = self.selector.resolve(request_at(1.0), observation_at(1.5))
        self.assertIs(resolved.source, TargetSource.NOMINAL)
        self.assertIn("VISION_FROM_FUTURE", resolved.vision_rejection_reasons)

    def test_moving_track_is_propagated_to_the_request_time(self) -> None:
        resolved = self.selector.resolve(
            request_at(1.0),
            observation_at(0.8, velocity_enu_mps=(5.0, -2.0, 0.0)),
        )
        self.assertIs(resolved.source, TargetSource.VISION)
        self.assertAlmostEqual(resolved.position.x_m, TARGET_XY_M[0] + 1.0)
        self.assertAlmostEqual(resolved.position.y_m, TARGET_XY_M[1] - 0.4)

    def test_rejects_a_foreign_request_type(self) -> None:
        with self.assertRaises(TypeError):
            self.selector.resolve(object(), None)


if __name__ == "__main__":
    unittest.main()
