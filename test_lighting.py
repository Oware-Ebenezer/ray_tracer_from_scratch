import unittest
import numpy as np

from ray_tracer.materials import Material, PointLight
from ray_tracer.lighting import compute_phong_lighting, is_in_shadow
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.geometry.plane import Plane
from ray_tracer.triangle import Triangle


class PhongLightingTests(unittest.TestCase):
    def setUp(self):
        self.mat = Material(base_color=(1.0, 0.0, 0.0), ambient=0.2, diffuse=0.6, specular=0.5, shininess=32)
        self.hit_point = np.array([0.0, 0.0, 0.0])
        self.normal = np.array([0.0, 1.0, 0.0])
        self.view_dir = np.array([0.0, 1.0, 0.0])
        self.light = PointLight(position=[0.0, 5.0, 0.0], color=(1.0, 1.0, 1.0), intensity=1.0)

    def shade(self, **flags):
        return compute_phong_lighting(
            self.hit_point, self.normal, self.view_dir, self.mat, [self.light], [], **flags
        )

    def test_ambient_only(self):
        # 0.2 * (1, 0, 0)
        c = self.shade(enable_ambient=True, enable_diffuse=False, enable_specular=False)
        np.testing.assert_allclose(c, [0.2, 0.0, 0.0])

    def test_diffuse_only(self):
        # Light straight overhead -> N.L = 1, so 0.6 * (1, 0, 0)
        c = self.shade(enable_ambient=False, enable_diffuse=True, enable_specular=False)
        np.testing.assert_allclose(c, [0.6, 0.0, 0.0])

    def test_specular_only(self):
        # R = V = (0, 1, 0) -> R.V = 1, so 0.5 * white
        c = self.shade(enable_ambient=False, enable_diffuse=False, enable_specular=True)
        np.testing.assert_allclose(c, [0.5, 0.5, 0.5])

    def test_light_below_surface_gives_ambient_only(self):
        self.light = PointLight(position=[0.0, -5.0, 0.0])
        np.testing.assert_allclose(self.shade(), [0.2, 0.0, 0.0])

    def test_output_is_clamped(self):
        self.light = PointLight(position=[0.0, 5.0, 0.0], intensity=10.0)
        c = self.shade()
        self.assertTrue(np.all(c <= 1.0) and np.all(c >= 0.0))


class ShadowTests(unittest.TestCase):
    """Shadow rays run against the project's real geometry classes."""

    def setUp(self):
        self.hit_point = np.array([0.0, 0.0, 0.0])
        self.normal = np.array([0.0, 1.0, 0.0])
        self.light_pos = np.array([0.0, 5.0, 0.0])

    def test_sphere_between_point_and_light_blocks(self):
        blocker = Sphere(center=[0.0, 2.5, 0.0], radius=0.5)
        self.assertTrue(is_in_shadow(self.hit_point, self.normal, self.light_pos, [blocker]))

    def test_sphere_behind_light_does_not_block(self):
        far_sphere = Sphere(center=[0.0, 8.0, 0.0], radius=0.5)
        self.assertFalse(is_in_shadow(self.hit_point, self.normal, self.light_pos, [far_sphere]))

    def test_surface_does_not_shadow_itself(self):
        ground = Plane(point=[0.0, 0.0, 0.0], normal=[0.0, 1.0, 0.0])
        self.assertFalse(is_in_shadow(self.hit_point, self.normal, self.light_pos, [ground]))

    def test_triangle_blocks(self):
        tri = Triangle([-1.0, 2.0, -1.0], [1.0, 2.0, -1.0], [0.0, 2.0, 1.0])
        self.assertTrue(is_in_shadow(self.hit_point, self.normal, self.light_pos, [tri]))

    def test_shadowed_point_gets_ambient_only(self):
        mat = Material(base_color=(1.0, 0.0, 0.0), ambient=0.2, diffuse=0.6, specular=0.5)
        blocker = Sphere(center=[0.0, 2.5, 0.0], radius=0.5)
        c = compute_phong_lighting(
            self.hit_point, self.normal, self.normal, mat,
            [PointLight(self.light_pos)], [blocker],
        )
        np.testing.assert_allclose(c, [0.2, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
