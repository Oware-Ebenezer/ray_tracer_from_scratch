import unittest

import numpy as np

from ray_tracer.camera import Camera
from ray_tracer.sampling import generate_sample_offsets, sample_pixel


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(8, 6, 60, (0, 0, 0), (0, 0, -1))

    def test_one_sample_is_at_pixel_centre(self):
        self.assertEqual(generate_sample_offsets(1, "none"), ((0.5, 0.5),))

    def test_regular_four_samples_are_evenly_distributed(self):
        offsets = generate_sample_offsets(4, "regular")
        self.assertEqual(
            offsets,
            ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)),
        )

    def test_regular_samples_are_inside_pixel(self):
        for count in (1, 4, 9, 16, 25):
            offsets = generate_sample_offsets(count, "regular")
            self.assertEqual(len(offsets), count)
            for offset_x, offset_y in offsets:
                self.assertGreaterEqual(offset_x, 0.0)
                self.assertLess(offset_x, 1.0)
                self.assertGreaterEqual(offset_y, 0.0)
                self.assertLess(offset_y, 1.0)

    def test_jittered_samples_stay_inside_their_strata(self):
        rng = np.random.default_rng(1234)
        offsets = generate_sample_offsets(4, "jittered", rng)
        self.assertEqual(len(offsets), 4)
        for index, (offset_x, offset_y) in enumerate(offsets):
            row, column = divmod(index, 2)
            self.assertGreaterEqual(offset_x, column / 2)
            self.assertLess(offset_x, (column + 1) / 2)
            self.assertGreaterEqual(offset_y, row / 2)
            self.assertLess(offset_y, (row + 1) / 2)

    def test_jittered_sampling_is_reproducible_with_same_seed(self):
        first = generate_sample_offsets(9, "jittered", np.random.default_rng(42))
        second = generate_sample_offsets(9, "jittered", np.random.default_rng(42))
        self.assertEqual(first, second)

    def test_jittered_positions_change_with_different_seeds(self):
        first = generate_sample_offsets(4, "jittered", np.random.default_rng(1))
        second = generate_sample_offsets(4, "jittered", np.random.default_rng(2))
        self.assertNotEqual(first, second)

    def test_sample_count_must_be_a_square_for_supersampling(self):
        with self.assertRaises(ValueError):
            generate_sample_offsets(3, "regular")
        with self.assertRaises(ValueError):
            generate_sample_offsets(5, "jittered")

    def test_invalid_sample_count_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_sample_offsets(0, "regular")
        with self.assertRaises(TypeError):
            generate_sample_offsets(4.0, "regular")

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_sample_offsets(4, "random")

    def test_none_method_requires_one_sample(self):
        with self.assertRaises(ValueError):
            generate_sample_offsets(4, "none")

    def test_sample_pixel_traces_requested_number_of_rays(self):
        traced_rays = []

        def fake_trace(ray):
            traced_rays.append(ray)
            return np.array([0.2, 0.4, 0.6])

        colour = sample_pixel(
            self.camera, 2, 3, fake_trace,
            sample_count=4, method="regular",
        )
        self.assertEqual(len(traced_rays), 4)
        np.testing.assert_allclose(colour, [0.2, 0.4, 0.6])

    def test_sample_pixel_averages_sample_colours(self):
        colours = iter((
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 1.0, 1.0]),
        ))
        result = sample_pixel(
            self.camera, 1, 1, lambda ray: next(colours),
            sample_count=4, method="regular",
        )
        np.testing.assert_allclose(result, [0.5, 0.5, 0.5])

    def test_sample_pixel_rejects_invalid_rgb_result(self):
        with self.assertRaises(ValueError):
            sample_pixel(self.camera, 1, 1, lambda ray: [1.0, 0.0],
                         sample_count=1, method="none")

    def test_sample_pixel_rejects_pixel_outside_camera(self):
        with self.assertRaises(IndexError):
            sample_pixel(self.camera, 8, 0, lambda ray: [0, 0, 0],
                         sample_count=1, method="none")

    def test_sample_pixel_rejects_non_integer_pixel_coordinate(self):
        with self.assertRaises(TypeError):
            sample_pixel(self.camera, 1.5, 1, lambda ray: [0, 0, 0],
                         sample_count=1, method="none")


if __name__ == "__main__":
    unittest.main()
