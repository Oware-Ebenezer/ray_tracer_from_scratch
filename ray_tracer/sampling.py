"""Pixel sampling methods for anti-aliasing."""

import math
import numpy as np


DEFAULT_SAMPLE_COUNT = 4


def generate_sample_offsets(sample_count, method="regular", rng=None):
    """Generate sample positions within a pixel."""

    if not isinstance(sample_count, (int, np.integer)):
        raise TypeError("sample_count must be an integer.")

    if sample_count <= 0:
        raise ValueError("sample_count must be greater than zero.")

    if method not in ("none", "regular", "jittered"):
        raise ValueError("Unknown sampling method.")

    if method == "none":
        if sample_count != 1:
            raise ValueError("'none' sampling requires exactly one sample.")

        return ((0.5, 0.5),)

    grid_size = math.isqrt(sample_count)

    if grid_size * grid_size != sample_count:
        raise ValueError("Supersampling requires a square sample count.")

    if method == "jittered" and rng is None:
        rng = np.random.default_rng()

    offsets = []

    for row in range(grid_size):
        for column in range(grid_size):

            if method == "regular":
                offset_x = (column + 0.5) / grid_size
                offset_y = (row + 0.5) / grid_size

            else:
                offset_x = (column + rng.random()) / grid_size
                offset_y = (row + rng.random()) / grid_size

            offsets.append((float(offset_x), float(offset_y)))

    return tuple(offsets)


def sample_pixel(
    camera,
    x,
    y,
    trace_function,
    sample_count=DEFAULT_SAMPLE_COUNT,
    method="regular",
    sample_offsets=None,
):
    """Trace multiple rays through a pixel and average their RGB colours."""

    if not isinstance(x, (int, np.integer)) or not isinstance(
        y, (int, np.integer)
    ):
        raise TypeError("Pixel coordinates must be integers.")

    if x < 0 or x >= camera.width or y < 0 or y >= camera.height:
        raise IndexError("Pixel coordinates are outside the camera.")

    if sample_offsets is None:
        sample_offsets = generate_sample_offsets(sample_count, method)

    if len(sample_offsets) != sample_count:
        raise ValueError("Sample offsets must match sample_count.")

    total_colour = np.zeros(3, dtype=np.float64)

    for offset_x, offset_y in sample_offsets:
        ray = camera.generate_ray(
            x + offset_x,
            y + offset_y
        )

        colour = np.asarray(trace_function(ray), dtype=np.float64)

        if colour.shape != (3,):
            raise ValueError(
                "The trace function must return an RGB colour "
                "with exactly three channels."
            )

        total_colour += colour

    return total_colour / sample_count