import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from animate import orbit_angle
from ray_tracer.acceleration.scene_accelerator import SceneAccelerator
from ray_tracer.geometry.plane import Plane
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.obj_loader import load_obj
from ray_tracer.triangle import Triangle
from render_final import overrides_from, parse_material_override
from scenes.final_scene import (
    DJEMBE_OBJ, LOOK_AT, MATERIALS, build_final_scene, camera_position, make_camera, make_materials,
)

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from make_djembe import DJEMBE_PROFILE, lathe, write_obj  # noqa: E402


class DjembeMeshTests(unittest.TestCase):
    def test_committed_obj_loads(self):
        triangles = load_obj(DJEMBE_OBJ)
        self.assertEqual(len(triangles), 192)

    def test_normals_point_outwards(self):
        for t in load_obj(DJEMBE_OBJ):
            centre = (t.v0 + t.v1 + t.v2) / 3.0
            normal = t.normal()
            if abs(normal[1]) > 0.99:  # flat base or drumhead
                self.assertEqual(normal[1] > 0, centre[1] > 0.5)
            else:
                radial = np.array([centre[0], 0.0, centre[2]])
                self.assertGreater(np.dot(normal, radial), 0.0)

    def test_generator_matches_committed_asset(self):
        vertices, faces = lathe(DJEMBE_PROFILE, 16)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "djembe.obj"
            write_obj(path, vertices, faces, "test")
            regenerated = load_obj(path)
        committed = load_obj(DJEMBE_OBJ)
        self.assertEqual(len(regenerated), len(committed))
        for a, b in zip(regenerated, committed):
            np.testing.assert_allclose([a.v0, a.v1, a.v2], [b.v0, b.v1, b.v2], atol=1e-6)


class FinalSceneTests(unittest.TestCase):
    def setUp(self):
        self.objects, self.lights = build_final_scene()

    def test_scene_demonstrates_required_features(self):
        materials = [o.material for o in self.objects]
        self.assertEqual(sum(isinstance(o, Plane) for o in self.objects), 2)
        self.assertGreaterEqual(sum(isinstance(o, Sphere) for o in self.objects), 5)
        self.assertEqual(sum(isinstance(o, Triangle) for o in self.objects), 192)
        self.assertGreaterEqual(len(self.lights), 2)
        self.assertTrue(any(m.reflectivity >= 0.5 for m in materials), "needs a mirror")
        self.assertTrue(any(m.transparency > 0 and m.refractive_index > 1 for m in materials),
                        "needs glass")

    def test_every_object_has_a_material(self):
        self.assertTrue(all(o.material is not None for o in self.objects))

    def test_objects_rest_on_or_above_table(self):
        for o in self.objects:
            if isinstance(o, Sphere):
                self.assertGreaterEqual(o.center[1] - o.radius, -1e-9)
            elif isinstance(o, Triangle):
                self.assertGreaterEqual(min(o.v0[1], o.v1[1], o.v2[1]), -1e-9)

    def test_centre_ray_hits_scene(self):
        camera = make_camera(64, 36)
        hit = SceneAccelerator(self.objects).hit(camera.generate_pixel_ray(32, 18))
        self.assertIsNotNone(hit)

    def test_material_overrides(self):
        materials = make_materials({"orange": {"base_color": (0.2, 0.7, 0.2)}})
        np.testing.assert_allclose(materials["orange"].base_color, (0.2, 0.7, 0.2))
        np.testing.assert_allclose(materials["kola"].base_color, MATERIALS["kola"]["base_color"])
        with self.assertRaises(KeyError):
            make_materials({"banana": {}})


class CameraOrbitTests(unittest.TestCase):
    def test_orbit_keeps_distance_and_height(self):
        rest = camera_position(0.0)
        for angle in (-20.0, 13.0, 90.0):
            moved = camera_position(angle)
            self.assertAlmostEqual(np.linalg.norm(moved - LOOK_AT), np.linalg.norm(rest - LOOK_AT))
            self.assertAlmostEqual(moved[1], rest[1])

    def test_positive_orbit_moves_camera_right(self):
        self.assertGreater(camera_position(20.0)[0], camera_position(0.0)[0])

    def test_animation_sweep_ends_and_middle(self):
        self.assertAlmostEqual(orbit_angle(0, 48, 40.0), -20.0)
        self.assertAlmostEqual(orbit_angle(47, 48, 40.0), 20.0)
        angles = [orbit_angle(f, 48, 40.0) for f in range(48)]
        self.assertEqual(angles, sorted(angles))
        self.assertEqual(orbit_angle(0, 1, 40.0), 0.0)


class MaterialOverrideParsingTests(unittest.TestCase):
    def test_colour_and_number(self):
        self.assertEqual(parse_material_override("orange.base_color=0.2,0.7,0.2"),
                         ("orange", "base_color", (0.2, 0.7, 0.2)))
        self.assertEqual(parse_material_override("brass.reflectivity=0.5"),
                         ("brass", "reflectivity", 0.5))
        self.assertEqual(
            overrides_from([("orange", "shininess", 9.0), ("orange", "specular", 0.1)]),
            {"orange": {"shininess": 9.0, "specular": 0.1}},
        )

    def test_bad_values_rejected(self):
        for text in ("orange", "banana.base_color=1,1,1", "orange.colour=1,1,1",
                     "orange.base_color=1,1", "orange.base_color=2,0,0", "glass.shininess=a",
                     "glass.shininess=1,2"):
            with self.subTest(text=text), self.assertRaises(argparse.ArgumentTypeError):
                parse_material_override(text)


if __name__ == "__main__":
    unittest.main()
