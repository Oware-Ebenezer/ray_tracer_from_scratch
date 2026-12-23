import unittest
import numpy as np

from ray_tracer.acceleration.bvh import BVHNode
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.triangle import Triangle
from ray_tracer.ray import Ray


class TestBVH(unittest.TestCase):

    def setUp(self):
        self.objects = [
            Sphere(center=(0, 0, -3), radius=1),
            Sphere(center=(3, 0, -5), radius=1),
            Triangle(
                (-2, -1, -4),
                (-1, 1, -4),
                (0, -1, -4)
            )
        ]

        self.bvh = BVHNode(self.objects)

    def test_bvh_is_created(self):
        self.assertIsNotNone(self.bvh.box)

    def test_bvh_hits_sphere(self):
        ray = Ray(
            np.array([0, 0, 0]),
            np.array([0, 0, -1])
        )

        hit = self.bvh.hit(ray)

        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 2.0)

    def test_bvh_misses_all_objects(self):
        ray = Ray(
            np.array([10, 10, 0]),
            np.array([0, 0, -1])
        )

        self.assertIsNone(self.bvh.hit(ray))

    def test_bvh_returns_nearest_hit(self):
        ray = Ray(
            np.array([0, 0, 0]),
            np.array([0, 0, -1])
        )

        hit = self.bvh.hit(ray)

        self.assertAlmostEqual(hit.t, 2.0)

    def test_empty_bvh_is_rejected(self):
        with self.assertRaises(ValueError):
            BVHNode([])

    def test_invalid_leaf_size_is_rejected(self):
        with self.assertRaises(ValueError):
            BVHNode(self.objects, max_leaf_size=0)

    def test_single_object_bvh(self):
        bvh = BVHNode([self.objects[0]])

        ray = Ray(
            np.array([0, 0, 0]),
            np.array([0, 0, -1])
        )

        hit = bvh.hit(ray)

        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 2.0)


if __name__ == "__main__":
    unittest.main()