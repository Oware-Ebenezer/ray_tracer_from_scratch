import unittest

import numpy as np

from ray_tracer.acceleration.scene_accelerator import SceneAccelerator
from ray_tracer.camera import Camera
from ray_tracer.geometry.plane import Plane
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.materials import Material, PointLight
from ray_tracer.recursive import trace_ray
from ray_tracer.renderer import render, render_rows


def small_scene():
    objects = [
        Sphere((0.0, 0.0, -3.0), 0.8, Material(base_color=(0.9, 0.2, 0.2))),
        Sphere((0.9, 0.2, -2.5), 0.3, Material(reflectivity=0.8)),
        Plane((0.0, -0.8, 0.0), (0.0, 1.0, 0.0), Material(base_color=(0.7, 0.7, 0.7))),
    ]
    lights = [PointLight((-2.0, 3.0, 0.0)), PointLight((2.0, 2.0, 0.0), intensity=0.4)]
    camera = Camera(24, 16, 60, position=(0.0, 0.0, 0.0), target=(0.0, 0.0, -1.0))
    return camera, objects, lights


class RenderTests(unittest.TestCase):
    def test_image_shape_and_range(self):
        camera, objects, lights = small_scene()
        image = render(camera, objects, lights, sampling="none")
        self.assertEqual(image.shape, (16, 24, 3))
        self.assertGreaterEqual(image.min(), 0.0)
        self.assertLessEqual(image.max(), 1.0)

    def test_one_sample_per_pixel_matches_trace_ray(self):
        camera, objects, lights = small_scene()
        image = render(camera, objects, lights, sampling="none")
        for x, y in [(0, 0), (12, 8), (23, 15)]:
            expected = trace_ray(camera.generate_pixel_ray(x, y), objects, lights)
            np.testing.assert_allclose(image[y, x], expected)

    def test_bvh_gives_same_image_as_object_list(self):
        camera, objects, lights = small_scene()
        plain = render(camera, objects, lights, sampling="regular", samples=4)
        accelerated = render(camera, SceneAccelerator(objects), lights, sampling="regular", samples=4)
        np.testing.assert_allclose(plain, accelerated)

    def test_parallel_matches_single_process(self):
        camera, objects, lights = small_scene()
        for sampling in ("regular", "jittered"):
            with self.subTest(sampling=sampling):
                single = render(camera, objects, lights, sampling=sampling, samples=4, seed=3, workers=1)
                parallel = render(camera, objects, lights, sampling=sampling, samples=4, seed=3, workers=2)
                np.testing.assert_array_equal(single, parallel)

    def test_jittered_is_reproducible_and_seed_dependent(self):
        camera, objects, lights = small_scene()
        a = render(camera, objects, lights, sampling="jittered", samples=4, seed=1)
        b = render(camera, objects, lights, sampling="jittered", samples=4, seed=1)
        c = render(camera, objects, lights, sampling="jittered", samples=4, seed=2)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_render_rows_returns_requested_rows(self):
        camera, objects, lights = small_scene()
        full = render(camera, objects, lights, sampling="none")
        block = render_rows(camera, objects, lights, 5, 9, sampling="none")
        np.testing.assert_array_equal(block, full[5:9])

    def test_unknown_sampling_rejected(self):
        camera, objects, lights = small_scene()
        with self.assertRaises(ValueError):
            render(camera, objects, lights, sampling="random")


if __name__ == "__main__":
    unittest.main()
