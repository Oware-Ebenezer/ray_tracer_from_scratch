"""Tests for image textures, the picture panel and the photo in the final scene."""

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ray_tracer.acceleration.scene_accelerator import SceneAccelerator
from ray_tracer.geometry.picture import ImageTexture, PicturePanel, fit_size
from ray_tracer.materials import Material
from ray_tracer.ray import Ray
from scenes.final_scene import (PHOTO_CENTER, PHOTO_FRAME_WIDTH, PHOTO_MAX_SIZE,
                                build_final_scene, make_camera)

RED, GREEN, BLUE, WHITE = (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)


def quadrant_texture():
    """2x2 texture: top row red, green; bottom row blue, white."""
    return ImageTexture(np.array([[RED, GREEN], [BLUE, WHITE]], dtype=float))


def make_panel(frame_width=0.0):
    frame = Material(base_color=(0.2, 0.1, 0.0)) if frame_width else None
    return PicturePanel((0, 0, -1), right=(1, 0, 0), up=(0, 1, 0), width=2.0, height=2.0,
                        texture=quadrant_texture(), material=Material(specular=0.5),
                        frame_width=frame_width, frame_material=frame)


def ray_to(x, y):
    return Ray(np.array([x, y, 0.0]), np.array([0.0, 0.0, -1.0]))


class TestImageTexture(unittest.TestCase):
    def test_corners_return_corner_pixels(self):
        tex = quadrant_texture()
        np.testing.assert_allclose(tex.sample(0, 1), RED)     # top left
        np.testing.assert_allclose(tex.sample(1, 1), GREEN)   # top right
        np.testing.assert_allclose(tex.sample(0, 0), BLUE)    # bottom left
        np.testing.assert_allclose(tex.sample(1, 0), WHITE)   # bottom right

    def test_centre_is_bilinear_average(self):
        np.testing.assert_allclose(quadrant_texture().sample(0.5, 0.5), (0.5, 0.5, 0.5))

    def test_clamps_outside_coordinates(self):
        tex = quadrant_texture()
        np.testing.assert_allclose(tex.sample(-3, 7), RED)
        np.testing.assert_allclose(tex.sample(2, -1), WHITE)

    def test_rejects_bad_arrays(self):
        with self.assertRaises(ValueError):
            ImageTexture(np.zeros((4, 4)))           # no colour channel
        with self.assertRaises(ValueError):
            ImageTexture(np.full((2, 2, 3), 2.0))    # values above 1

    def test_from_file_shrinks_and_keeps_aspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wide.png"
            Image.new("RGB", (1200, 600), (255, 128, 0)).save(path)
            tex = ImageTexture.from_file(path, max_size=100)
        self.assertEqual((tex.width, tex.height), (100, 50))
        self.assertAlmostEqual(tex.aspect, 2.0)
        np.testing.assert_allclose(tex.sample(0.5, 0.5), (1.0, 128 / 255, 0.0))

    def test_fit_size_respects_both_limits(self):
        np.testing.assert_allclose(fit_size(2.0, 1.5, 0.9), (1.5, 0.75))   # wide: width-limited
        np.testing.assert_allclose(fit_size(0.5, 1.5, 0.9), (0.45, 0.9))   # tall: height-limited
        with self.assertRaises(ValueError):
            fit_size(0, 1, 1)


class TestPicturePanel(unittest.TestCase):
    def test_hit_inside_returns_texture_colour_and_keeps_finish(self):
        hit = make_panel().hit(ray_to(-0.9, 0.9))
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.t, 1.0)
        np.testing.assert_allclose(hit.material.base_color, RED, atol=1e-9)
        self.assertEqual(hit.material.specular, 0.5)
        np.testing.assert_allclose(hit.normal, (0, 0, 1))

    def test_hit_does_not_change_the_template_material(self):
        panel = make_panel()
        before = panel.material.base_color.copy()
        panel.hit(ray_to(0.9, -0.9))
        np.testing.assert_allclose(panel.material.base_color, before)

    def test_miss_outside_rectangle_and_parallel_ray(self):
        panel = make_panel()
        self.assertIsNone(panel.hit(ray_to(1.01, 0.0)))
        self.assertIsNone(panel.hit(ray_to(0.0, -1.01)))
        self.assertIsNone(panel.hit(Ray(np.zeros(3), np.array([1.0, 0.0, 0.0]))))

    def test_hit_respects_t_range(self):
        panel = make_panel()
        self.assertIsNone(panel.hit(ray_to(0, 0), t_max=0.5))
        self.assertIsNone(panel.hit(ray_to(0, 0), t_min=1.5))

    def test_frame_border_uses_frame_material(self):
        panel = make_panel(frame_width=0.2)
        self.assertIs(panel.hit(ray_to(0.95, 0.0)).material, panel.frame_material)
        self.assertIsNot(panel.hit(ray_to(0.5, 0.0)).material, panel.frame_material)

    def test_back_side_hit_flips_normal(self):
        hit = make_panel().hit(Ray(np.array([0.0, 0.0, -2.0]), np.array([0.0, 0.0, 1.0])))
        self.assertFalse(hit.front_face)
        np.testing.assert_allclose(hit.normal, (0, 0, -1))

    def test_invalid_panels_are_rejected(self):
        args = dict(right=(1, 0, 0), up=(0, 1, 0), texture=quadrant_texture(), material=Material())
        with self.assertRaises(ValueError):
            PicturePanel((0, 0, 0), width=0, height=1, **args)
        with self.assertRaises(ValueError):
            PicturePanel((0, 0, 0), width=1, height=1, frame_width=0.6,
                         frame_material=Material(), **args)
        with self.assertRaises(ValueError):
            PicturePanel((0, 0, 0), width=1, height=1, frame_width=0.1, **args)  # no frame material

    def test_bounding_box_contains_panel_and_works_in_bvh(self):
        panel = make_panel()
        box = panel.bounding_box()
        self.assertTrue(np.all(box.minimum <= (-1, -1, -1)))
        self.assertTrue(np.all(box.maximum >= (1, 1, -1)))
        scene = SceneAccelerator([panel])
        np.testing.assert_allclose(scene.hit(ray_to(0.9, 0.9)).material.base_color, GREEN, atol=1e-9)
        self.assertTrue(scene.any_hit(ray_to(0.0, 0.0)))

    def test_panel_can_be_sent_to_worker_processes(self):
        clone = pickle.loads(pickle.dumps(make_panel(frame_width=0.2)))
        np.testing.assert_allclose(clone.hit(ray_to(-0.5, 0.5)).material.base_color,
                                   make_panel().hit(ray_to(-0.5, 0.5)).material.base_color)


class TestFinalScenePhoto(unittest.TestCase):
    def test_without_photo_scene_is_unchanged(self):
        objects, _ = build_final_scene()
        self.assertFalse(any(isinstance(o, PicturePanel) for o in objects))

    def test_photo_is_framed_on_the_wall_and_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tall.png"
            Image.new("RGB", (300, 600), (0, 200, 0)).save(path)
            objects, _ = build_final_scene(photo=path)
        panels = [o for o in objects if isinstance(o, PicturePanel)]
        self.assertEqual(len(panels), 1)
        panel = panels[0]
        self.assertLessEqual(panel.width, PHOTO_MAX_SIZE[0] + 1e-9)
        self.assertLessEqual(panel.height, PHOTO_MAX_SIZE[1] + 1e-9)
        inner_w = panel.width - 2 * PHOTO_FRAME_WIDTH
        inner_h = panel.height - 2 * PHOTO_FRAME_WIDTH
        self.assertAlmostEqual(inner_w / inner_h, 0.5)       # keeps the photo's shape
        self.assertTrue(-3.0 < panel.center[2] < -2.99)      # just in front of the wall

        # The camera ray through the photo's centre hits the photo, not something in front of it.
        camera = make_camera(320, 180)
        direction = PHOTO_CENTER - camera.position
        ray = Ray(camera.position, direction / np.linalg.norm(direction))
        hit = SceneAccelerator(objects).hit(ray)
        np.testing.assert_allclose(hit.material.base_color, (0, 200 / 255, 0), atol=1e-9)

    def test_accepts_a_texture_object(self):
        objects, _ = build_final_scene(photo=quadrant_texture())
        self.assertEqual(sum(isinstance(o, PicturePanel) for o in objects), 1)


if __name__ == "__main__":
    unittest.main()
