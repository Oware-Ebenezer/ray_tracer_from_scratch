import unittest
import numpy as np

from ray_tracer.ray import Ray
from ray_tracer.triangle import Triangle
from ray_tracer.geometry.sphere import HitRecord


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

        result = self.triangle.hit(ray)

        self.assertIsInstance(result, HitRecord)
        self.assertAlmostEqual(result.t, 5.0)

    def test_ray_misses_triangle(self):
        ray = Ray(
            origin=np.array([5.0, 5.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.hit(ray)

        self.assertIsNone(result)

    def test_intersection_point(self):
        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.hit(ray)

        np.testing.assert_allclose(
            result.point,
            np.array([0.0, 0.0, -5.0])
        )

    def test_barycentric_coordinates(self):
        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.hit(ray)

        self.assertIsNotNone(result.barycentric)
        self.assertAlmostEqual(sum(result.barycentric), 1.0)

    def test_surface_normal_is_unit_length(self):
        normal = self.triangle.normal()

        self.assertAlmostEqual(np.linalg.norm(normal), 1.0)

    def test_t_min_is_respected(self):
        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.hit(ray, t_min=6.0)

        self.assertIsNone(result)

    def test_t_max_is_respected(self):
        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.hit(ray, t_max=4.0)

        self.assertIsNone(result)

    def test_front_face_is_detected(self):
        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = self.triangle.hit(ray)

        self.assertTrue(result.front_face)

    def test_material_is_passed_through(self):
        material = object()

        triangle = Triangle(
            v0=[-1.0, -1.0, -5.0],
            v1=[1.0, -1.0, -5.0],
            v2=[0.0, 1.0, -5.0],
            material=material
        )

        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        result = triangle.hit(ray)

        self.assertIs(result.material, material)


if __name__ == "__main__":
    unittest.main()