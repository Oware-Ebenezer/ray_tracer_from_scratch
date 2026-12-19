import unittest
import numpy as np

from ray_tracer.acceleration.scene_accelerator import SceneAccelerator
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.geometry.plane import Plane
from ray_tracer.ray import Ray
from ray_tracer.materials import Material


class TestSceneAccelerator(unittest.TestCase):

    def setUp(self):
        self.material = Material(base_color=(1, 0, 0))

        self.sphere = Sphere(
            center=(0, 0, -5),
            radius=1,
            material=self.material
        )

        self.plane = Plane(
            point=(0, -2, 0),
            normal=(0, 1, 0),
            material=self.material
        )

    def test_accelerator_with_sphere_and_plane(self):
        scene = SceneAccelerator([self.sphere, self.plane])

        self.assertEqual(len(scene.bounded_objects), 1)
        self.assertEqual(len(scene.unbounded_objects), 1)

    def test_accelerator_finds_sphere_hit(self):
        scene = SceneAccelerator([self.sphere, self.plane])

        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        hit = scene.hit(ray)

        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 4.0)

    def test_accelerator_finds_plane_hit(self):
        scene = SceneAccelerator([self.plane])

        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, -1.0, 0.0])
        )

        hit = scene.hit(ray)

        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 2.0)

    def test_accelerator_returns_nearest_hit(self):
        near_sphere = Sphere(
            center=(0, 0, -3),
            radius=1,
            material=self.material
        )

        far_sphere = Sphere(
            center=(0, 0, -7),
            radius=1,
            material=self.material
        )

        scene = SceneAccelerator([far_sphere, near_sphere])

        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        hit = scene.hit(ray)

        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 2.0)

    def test_any_hit_detects_intersection(self):
        scene = SceneAccelerator([self.sphere, self.plane])

        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        self.assertTrue(scene.any_hit(ray))

    def test_any_hit_returns_false_when_no_intersection(self):
        scene = SceneAccelerator([self.sphere, self.plane])

        ray = Ray(
            origin=np.array([0.0, 5.0, 0.0]),
            direction=np.array([0.0, 1.0, 0.0])
        )

        self.assertFalse(scene.any_hit(ray))

    def test_empty_scene(self):
        scene = SceneAccelerator([])

        ray = Ray(
            origin=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 0.0, -1.0])
        )

        self.assertIsNone(scene.hit(ray))
        self.assertFalse(scene.any_hit(ray))


if __name__ == "__main__":
    unittest.main()