import math
import unittest

import numpy as np

from trajectory_planning import (
    Pose2D,
    enumerate_dubins_paths,
    shortest_dubins_path,
)


class DubinsGeometryTests(unittest.TestCase):
    def setUp(self):
        self.start = Pose2D(0.0, 0.0, math.pi / 2.0)
        self.goal = Pose2D(15.0, 110.0, -math.pi / 3.0)
        self.radius_m = 40.0

    def test_all_feasible_families_reach_boundary_pose(self):
        paths = enumerate_dubins_paths(self.start, self.goal, self.radius_m)
        self.assertEqual(
            {path.family for path in paths}, {"LSL", "RSR", "LSR", "RSL", "RLR", "LRL"}
        )
        for path in paths:
            sampled = path.sample(step_m=0.7)
            np.testing.assert_allclose(
                sampled.positions_m[-1],
                [self.goal.x_m, self.goal.y_m],
                atol=1e-10,
            )
            self.assertAlmostEqual(sampled.headings_rad[-1], self.goal.heading_rad)
            self.assertAlmostEqual(sampled.length_m, path.length_m)
            self.assertLessEqual(path.max_curvature_1pm, 1.0 / self.radius_m)

    def test_shortest_path_matches_minimum_candidate(self):
        candidates = enumerate_dubins_paths(self.start, self.goal, self.radius_m)
        shortest = shortest_dubins_path(self.start, self.goal, self.radius_m)
        self.assertIsNotNone(shortest)
        self.assertEqual(shortest.family, "LSR")
        self.assertAlmostEqual(
            shortest.length_m, min(path.length_m for path in candidates)
        )
        self.assertAlmostEqual(shortest.length_m, 216.83529822549764, places=10)

    def test_invalid_radius_and_family_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "min_turn_radius"):
            enumerate_dubins_paths(self.start, self.goal, 0.0)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            enumerate_dubins_paths(self.start, self.goal, self.radius_m, family="XXX")


if __name__ == "__main__":
    unittest.main()
