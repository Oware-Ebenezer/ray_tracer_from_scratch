import unittest
import numpy as np

from ray_tracer.acceleration.bvh import BVHNode
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.triangle import Triangle
from ray_tracer.ray import Ray


class TestBVHCorrectness(unittest.TestCase):

    def setUp(self):
        self.objects = [
            Sphere((0, 0, -3), 1),
            Sphere((3, 0, -5), 1),
            Sphere((-3, 0, -6), 1),
            Triangle(
                (-2, -1, -4),
                (-1, 1, -4),
                (0, -1, -4)
            )
        ]

        self.bvh = BVHNode(self.objects)

    def brute_force_hit(self, ray):
        nearest = None
        t_max = np.inf

        for obj in self.objects:
            hit = obj.hit(ray, t_max=t_max)

            if hit is not None:
                nearest = hit
                t_max = hit.t

        return nearest

    def test_bvh_matches_brute_force(self):
        rng = np.random.default_rng(42)

        for _ in range(500):
            direction = rng.uniform(-1, 1, 3)
            direction /= np.linalg.norm(direction)

            ray = Ray(
                np.array([0.0, 0.0, 0.0]),
                direction
            )

            expected = self.brute_force_hit(ray)
            actual = self.bvh.hit(ray)

            self.assertEqual(
                expected is None,
                actual is None
            )

            if expected is not None:
                self.assertAlmostEqual(
                    expected.t,
                    actual.t,
                    places=6
                )


if __name__ == "__main__":
    unittest.main()