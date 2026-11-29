import unittest
import numpy as np

from ray_tracer.ray import Ray
from ray_tracer.triangle import Triangle


class TriangleTests(unittest.TestCase):

    def setUp(self):
        self.triangle = Triangle(
            v0=np.array([-1.0, -1.0, -5.0]),
            v1=np.array([1.0, -1.0, -5.0]),
            v2=np.array([0.0, 1.0, -5.0])
        )

    def test_ray_hits_triangle(self):
        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.intersect(ray)

        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["t"], 5.0)

    def test_ray_misses_triangle(self):
        ray = Ray(
            origin=np.array([5.0, 5.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.intersect(ray)

        self.assertIsNone(result)

    def test_intersection_point(self):
        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.intersect(ray)

        np.testing.assert_allclose(
            result["point"],
            np.array([0.0, 0.0, -5.0])
        )

    def test_barycentric_coordinates(self):
        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.intersect(ray)

        self.assertAlmostEqual(sum(result["barycentric"]), 1.0)

    def test_surface_normal_is_unit_length(self):
        normal = self.triangle.normal()

        self.assertAlmostEqual(np.linalg.norm(normal), 1.0)


if __name__ == "__main__":
    unittest.main()