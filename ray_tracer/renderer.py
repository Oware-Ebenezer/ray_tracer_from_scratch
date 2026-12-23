"""The single render entry point shared by main.py, the final scene and the animation.

It joins the members' modules: Camera (1) -> sample_pixel (6) -> trace_ray (5),
which uses Phong + shadows (4) against a SceneAccelerator/BVH (7) of spheres,
planes (2) and triangles (3).

Rendering is split into rows. With workers > 1, rows are traced in parallel
processes. Each row's jitter uses its own random generator seeded from
(seed, row), so an image is identical for any number of workers.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from .recursive import DEFAULT_MAX_DEPTH, DEFAULT_BACKGROUND, trace_ray
from .sampling import DEFAULT_SAMPLE_COUNT, generate_sample_offsets, sample_pixel

SAMPLING_METHODS = ("none", "regular", "jittered")


def render_rows(
    camera,
    objects,
    lights,
    row_start,
    row_end,
    max_depth=DEFAULT_MAX_DEPTH,
    sampling="regular",
    samples=DEFAULT_SAMPLE_COUNT,
    seed=0,
    background=DEFAULT_BACKGROUND,
    **lighting_flags,
):
    """Render image rows [row_start, row_end) and return them as a (rows, W, 3) array."""

    if sampling not in SAMPLING_METHODS:
        raise ValueError("sampling must be 'none', 'regular', or 'jittered'")

    sample_count = 1 if sampling == "none" else samples
    shared_offsets = (
        None if sampling == "jittered"
        else generate_sample_offsets(sample_count, sampling)
    )

    def trace_sample(ray):
        return trace_ray(
            ray,
            objects,
            lights,
            max_depth=max_depth,
            background=background,
            **lighting_flags,
        )

    block = np.zeros((row_end - row_start, camera.width, 3), dtype=np.float64)

    for y in range(row_start, row_end):
        rng = np.random.default_rng([seed, y])

        for x in range(camera.width):
            offsets = shared_offsets
            if sampling == "jittered":
                offsets = generate_sample_offsets(sample_count, "jittered", rng)

            block[y - row_start, x] = sample_pixel(
                camera,
                x,
                y,
                trace_sample,
                sample_count=sample_count,
                method=sampling,
                sample_offsets=offsets,
            )

    return block


# Worker processes receive the scene once (in _init_worker), not once per row.
_WORKER_JOB = None


def _init_worker(job):
    global _WORKER_JOB
    _WORKER_JOB = job


def _render_chunk(rows):
    camera, objects, lights, kwargs = _WORKER_JOB
    return rows[0], render_rows(camera, objects, lights, rows[0], rows[1], **kwargs)


def default_workers():
    """Number of CPU cores available to this process."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # Windows / macOS
        return os.cpu_count() or 1


def render(
    camera,
    objects,
    lights,
    max_depth=DEFAULT_MAX_DEPTH,
    sampling="regular",
    samples=DEFAULT_SAMPLE_COUNT,
    seed=0,
    background=DEFAULT_BACKGROUND,
    workers=1,
    progress=False,
    **lighting_flags,
):
    """Render a full (height, width, 3) image with RGB values in 0.0-1.0.

    sampling: "none" (one ray per pixel), "regular" or "jittered" supersampling.
    workers:  number of processes; 1 renders in this process.
    progress: print a progress line to stderr.
    """

    if sampling not in SAMPLING_METHODS:
        raise ValueError("sampling must be 'none', 'regular', or 'jittered'")

    kwargs = dict(
        max_depth=max_depth,
        sampling=sampling,
        samples=samples,
        seed=seed,
        background=background,
        **lighting_flags,
    )
    height = camera.height
    image = np.zeros((height, camera.width, 3), dtype=np.float64)
    start = time.perf_counter()

    def report(done):
        if progress:
            elapsed = time.perf_counter() - start
            eta = elapsed / done * (height - done) if done else 0.0
            print(
                f"\r  {done}/{height} rows  {elapsed:6.0f}s elapsed  ~{eta:5.0f}s left",
                end="" if done < height else "\n",
                file=sys.stderr,
                flush=True,
            )

    if workers <= 1:
        for y in range(height):
            image[y:y + 1] = render_rows(camera, objects, lights, y, y + 1, **kwargs)
            report(y + 1)
        return image

    # Small chunks keep every core busy even when some rows (glass, mirrors) are slower.
    chunk = max(1, height // (workers * 8))
    chunks = [(y, min(y + chunk, height)) for y in range(0, height, chunk)]
    done = 0

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=((camera, objects, lights, kwargs),),
    ) as pool:
        for row_start, block in pool.map(_render_chunk, chunks):
            image[row_start:row_start + len(block)] = block
            done += len(block)
            report(done)

    return image


def save_png(image, path):
    """Save a 0.0-1.0 float RGB image as an 8-bit PNG."""
    Image.fromarray(
        (np.clip(image, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    ).save(path)
