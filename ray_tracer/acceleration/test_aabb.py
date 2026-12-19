import unittest
import numpy as np

from ray_tracer.acceleration.aabb import AABB
from ray_tracer.ray import Ray


class TestAABB(unittest.TestCase):

    def setUp(self):
        self.box = AABB(
            minimum=(-1, -1, -1),
            maximum=(1, 1, 1)
        )

    def test_ray_hits_box(self):
        ray = Ray(
            origin=np.array([0, 0, 3]),
            direction=np.array([0, 0, -1])
        )

        self.assertTrue(self.box.hit(ray))

    def test_ray_misses_box(self):
        ray = Ray(
            origin=np.array([3, 3, 3]),
            direction=np.array([0, 0, -1])
        )

        self.assertFalse(self.box.hit(ray))

    def test_ray_parallel_outside_box(self):
        ray = Ray(
            origin=np.array([2, 0, 3]),
            direction=np.array([0, 0, -1])
        )

        self.assertFalse(self.box.hit(ray))

    def test_ray_parallel_inside_box(self):
        ray = Ray(
            origin=np.array([0, 0, 3]),
            direction=np.array([0, 0, -1])
        )

        self.assertTrue(self.box.hit(ray))

    def test_surrounding_box(self):
        box1 = AABB([-2, -1, -1], [0, 1, 1])
        box2 = AABB([0, -2, -2], [2, 2, 2])

        combined = AABB.surrounding_box(box1, box2)

        np.testing.assert_array_equal(
            combined.minimum, [-2, -2, -2]
        )
        np.testing.assert_array_equal(
            combined.maximum, [2, 2, 2]
        )

    def test_centroid(self):
        np.testing.assert_array_equal(
            self.box.centroid, [0, 0, 0]
        )

    def test_extent(self):
        np.testing.assert_array_equal(
            self.box.extent, [2, 2, 2]
        )

    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):
            AABB([2, 0, 0], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()