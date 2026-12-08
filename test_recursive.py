"""Tests for task 4: recursive reflection and refraction with a maximum depth."""
import unittest
from unittest import mock

import numpy as np

from ray_tracer import recursive
from ray_tracer.recursive import reflect, refract, schlick, trace_ray
from ray_tracer.ray import Ray
from ray_tracer.geometry.plane import Plane
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.materials import Material, PointLight

BLACK = (0.0, 0.0, 0.0)


def unit(v):
    v = np.array(v, dtype=float)
    return v / np.linalg.norm(v)


def emissive(colour):
    """A material that shows exactly `colour` under white ambient light: no diffuse or specular."""
    return Material(base_color=colour, ambient=1.0, diffuse=0.0, specular=0.0)


class VectorMathTests(unittest.TestCase):
    def test_reflect_45_degrees(self):
        r = reflect(unit((1, -1, 0)), np.array([0.0, 1.0, 0.0]))
        np.testing.assert_allclose(r, unit((1, 1, 0)))

    def test_reflect_keeps_length(self):
        d = unit((0.3, -0.8, 0.5))
        self.assertAlmostEqual(np.linalg.norm(reflect(d, np.array([0.0, 1.0, 0.0]))), 1.0)

    def test_refract_head_on_goes_straight(self):
        t = refract(np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]), 1.0 / 1.5)
        np.testing.assert_allclose(t, (0, -1, 0), atol=1e-12)

    def test_refract_obeys_snells_law(self):
        n = np.array([0.0, 1.0, 0.0])
        d = unit((np.sin(np.radians(30)), -np.cos(np.radians(30)), 0))
        t = refract(d, n, 1.0 / 1.5)
        self.assertAlmostEqual(np.linalg.norm(t), 1.0)
        sin_t = np.linalg.norm(np.cross(t, -n))
        self.assertAlmostEqual(1.0 * np.sin(np.radians(30)), 1.5 * sin_t)  # n1 sin i = n2 sin t

    def test_total_internal_reflection_returns_none(self):
        # Leaving glass (1.5 -> 1.0) at 60 degrees exceeds the ~41.8 degree critical angle.
        d = unit((np.sin(np.radians(60)), -np.cos(np.radians(60)), 0))
        self.assertIsNone(refract(d, np.array([0.0, 1.0, 0.0]), 1.5 / 1.0))

    def test_schlick_values(self):
        self.assertAlmostEqual(schlick(1.0, 1.0, 1.5), 0.04)  # head-on glass reflects 4%
        self.assertAlmostEqual(schlick(0.0, 1.0, 1.5), 1.0)   # grazing angle reflects everything
        self.assertEqual(schlick(0.5, 1.5, 1.5), 0.0)          # same medium: nothing to reflect
        self.assertEqual(schlick(0.5, 1.5, 1.0), 1.0)          # past the critical angle: all reflected


class RecursiveTraceTests(unittest.TestCase):
    def setUp(self):
        self.ambient_only = dict(enable_diffuse=False, enable_specular=False, enable_shadows=False)
        self.ray = Ray(np.zeros(3), np.array([0.0, 0.0, -1.0]))
        self.red_wall_behind = Plane((0, 0, 5), (0, 0, -1), emissive((1.0, 0.0, 0.0)))

    def trace(self, objects, **kwargs):
        return trace_ray(self.ray, objects, [], background=BLACK, **self.ambient_only, **kwargs)

    def test_miss_returns_background(self):
        np.testing.assert_allclose(self.trace([]), BLACK)

    def test_perfect_mirror_shows_what_is_behind_the_camera(self):
        mirror = Plane((0, 0, -5), (0, 0, 1), Material(reflectivity=1.0))
        np.testing.assert_allclose(self.trace([mirror, self.red_wall_behind]), (1, 0, 0))

    def test_half_mirror_blends_local_and_reflected(self):
        mirror = Plane((0, 0, -5), (0, 0, 1),
                       Material(base_color=(0, 0, 1), ambient=1.0, diffuse=0, specular=0, reflectivity=0.5))
        np.testing.assert_allclose(self.trace([mirror, self.red_wall_behind]), (0.5, 0, 0.5))

    def test_max_depth_zero_gives_plain_phong(self):
        # At the depth limit no secondary ray is cast: the hit shows its own Phong colour.
        mirror = Plane((0, 0, -5), (0, 0, 1),
                       Material(base_color=(0, 0, 1), ambient=1.0, diffuse=0, specular=0, reflectivity=0.5))
        np.testing.assert_allclose(self.trace([mirror, self.red_wall_behind], max_depth=0), (0, 0, 1))

    def test_glass_sphere_transmits_what_is_behind_it(self):
        glass = Sphere((0, 0, -5), 1.0, Material(base_color=BLACK, transparency=1.0, refractive_index=1.5))
        green_wall = Plane((0, 0, -20), (0, 0, 1), emissive((0.0, 1.0, 0.0)))
        colour = self.trace([glass, green_wall])
        # Head-on, Fresnel reflects ~4% at each of the two surfaces, the rest goes through.
        self.assertGreater(colour[1], 0.9)
        self.assertAlmostEqual(colour[0], 0.0)

    def test_index_one_glass_is_invisible(self):
        glass = Sphere((0, 0, -5), 1.0, Material(base_color=BLACK, transparency=1.0, refractive_index=1.0))
        green_wall = Plane((0, 0, -20), (0, 0, 1), emissive((0.0, 1.0, 0.0)))
        ray = Ray(np.zeros(3), unit((0.1, 0.05, -1)))
        colour = trace_ray(ray, [glass, green_wall], [], background=BLACK, **self.ambient_only)
        np.testing.assert_allclose(colour, (0, 1, 0), atol=1e-9)

    def test_recursion_stops_at_max_depth_between_two_mirrors(self):
        mirror = Material(base_color=(1, 1, 1), reflectivity=0.9)
        objects = [Plane((0, 0, -1), (0, 0, 1), mirror), Plane((0, 0, 1), (0, 0, -1), mirror)]
        for max_depth in (0, 1, 3, 7):
            with mock.patch.object(recursive, "closest_hit", wraps=recursive.closest_hit) as spy:
                trace_ray(self.ray, objects, [PointLight((0, 0, 0))], max_depth=max_depth)
            self.assertEqual(spy.call_count, max_depth + 1)

    def test_opaque_material_casts_no_secondary_rays(self):
        wall = Plane((0, 0, -5), (0, 0, 1), emissive((0.2, 0.3, 0.4)))
        with mock.patch.object(recursive, "closest_hit", wraps=recursive.closest_hit) as spy:
            colour = self.trace([wall])
        self.assertEqual(spy.call_count, 1)
        np.testing.assert_allclose(colour, (0.2, 0.3, 0.4))


if __name__ == "__main__":
    unittest.main()
