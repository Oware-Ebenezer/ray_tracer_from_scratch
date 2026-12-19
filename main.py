"""Render a demo scene: camera -> geometry -> Phong + reflection/refraction -> PNG.

Usage:
    python main.py                                      # regular 2x2 sampling (4 samples/pixel)
    python main.py --sampling none                      # original one-ray-per-pixel baseline
    python main.py --sampling jittered --samples 4      # jittered supersampling
    python main.py --samples 9 --output high_quality.png
    python main.py --width 1280 --height 720 --output final.png
    python main.py --obj model.obj                      # add an OBJ mesh to the scene
    python main.py --compare                            # lighting breakdown renders
    python main.py --max-depth 0                        # turn off reflection/refraction bounces
"""

import argparse
import time

import numpy as np
from PIL import Image

from ray_tracer.acceleration.scene_accelerator import SceneAccelerator
from ray_tracer.camera import Camera
from ray_tracer.geometry.plane import Plane
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.materials import Material, PointLight
from ray_tracer.obj_loader import load_obj
from ray_tracer.recursive import DEFAULT_MAX_DEPTH, trace_ray
from ray_tracer.sampling import (
    DEFAULT_SAMPLE_COUNT,
    generate_sample_offsets,
    sample_pixel,
)

BACKGROUND = np.array([0.08, 0.09, 0.12])

LIGHTING_MODES = {
    "render_1_ambient.png": dict(
        enable_ambient=True,
        enable_diffuse=False,
        enable_specular=False,
        enable_shadows=False,
    ),
    "render_2_diffuse.png": dict(
        enable_ambient=False,
        enable_diffuse=True,
        enable_specular=False,
        enable_shadows=False,
    ),
    "render_3_specular.png": dict(
        enable_ambient=False,
        enable_diffuse=False,
        enable_specular=True,
        enable_shadows=False,
    ),
    "render_4_phong_no_shadows.png": dict(enable_shadows=False),
    "render_5_phong_with_shadows.png": dict(enable_shadows=True),
}


def build_scene(obj_path=None):
    red_glossy = Material(
        base_color=(0.85, 0.15, 0.15),
        ambient=0.15,
        diffuse=0.7,
        specular=0.6,
        shininess=40,
    )

    blue_matte = Material(
        base_color=(0.15, 0.45, 0.85),
        ambient=0.15,
        diffuse=0.8,
        specular=0.1,
        shininess=10,
    )

    floor_mat = Material(
        base_color=(0.75, 0.75, 0.75),
        ambient=0.15,
        diffuse=0.75,
        specular=0.1,
        shininess=16,
    )

    objects = [
        Sphere(center=(-0.7, 0.0, -3.5), radius=0.7, material=red_glossy),
        Sphere(center=(0.8, -0.2, -3.0), radius=0.5, material=blue_matte),
        Plane(
            point=(0.0, -0.7, 0.0),
            normal=(0.0, 1.0, 0.0),
            material=floor_mat,
        ),
    ]

    if obj_path:
        mesh_mat = Material(
            base_color=(0.3, 0.8, 0.4),
            ambient=0.15,
            diffuse=0.7,
            specular=0.3,
            shininess=24,
        )

        for tri in load_obj(obj_path):
            tri.material = mesh_mat
            objects.append(tri)

    # Key light + softer cool fill light.
    lights = [
        PointLight(
            position=(-2.5, 3.5, -1.5),
            color=(1.0, 0.98, 0.95),
            intensity=0.9,
        ),
        PointLight(
            position=(2.5, 2.0, -1.5),
            color=(0.7, 0.8, 1.0),
            intensity=0.45,
        ),
    ]

    return objects, lights


def render(
    camera,
    objects,
    lights,
    max_depth=DEFAULT_MAX_DEPTH,
    sampling="regular",
    samples=DEFAULT_SAMPLE_COUNT,
    seed=0,
    **lighting_flags,
):
    """Render the scene using one of the three supported pixel-sampling modes.

    "none" preserves the original one-ray-per-pixel renderer. "regular" and
    "jittered" trace multiple rays inside every pixel and average their RGB
    values. The default seed makes jittered renders reproducible.
    """

    if sampling not in ("none", "regular", "jittered"):
        raise ValueError("sampling must be 'none', 'regular', or 'jittered'")

    image = np.zeros((camera.height, camera.width, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)

    if sampling == "none":
        shared_offsets = generate_sample_offsets(1, "none")

    elif sampling == "regular":
        shared_offsets = generate_sample_offsets(samples, "regular")

    else:
        shared_offsets = None

    def trace_sample(ray):
        return trace_ray(
            ray,
            objects,
            lights,
            max_depth=max_depth,
            background=BACKGROUND,
            **lighting_flags,
        )

    for y in range(camera.height):
        for x in range(camera.width):
            offsets = shared_offsets

            if sampling == "jittered":
                offsets = generate_sample_offsets(samples, "jittered", rng)

            image[y, x] = sample_pixel(
                camera,
                x,
                y,
                trace_sample,
                sample_count=(1 if sampling == "none" else samples),
                method=sampling,
                sample_offsets=offsets,
            )

    return image


def save_png(image, path):
    Image.fromarray(
        (np.clip(image, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    ).save(path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument(
        "--fov",
        type=float,
        default=67.4,
        help="vertical field of view in degrees",
    )
    parser.add_argument("--obj", help="optional OBJ mesh to add to the scene")
    parser.add_argument("--output", default="render.png")

    parser.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MAX_DEPTH,
        help="maximum reflection/refraction bounces (0 = Phong only)",
    )

    parser.add_argument(
        "--sampling",
        choices=("none", "regular", "jittered"),
        default="regular",
        help="pixel sampling method (default: regular supersampling)",
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLE_COUNT,
        help="samples per pixel for regular/jittered methods",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for reproducible jittered sampling",
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="also render the five lighting breakdown images",
    )

    args = parser.parse_args()

    camera = Camera(
        width=args.width,
        height=args.height,
        vertical_fov_degrees=args.fov,
        position=(0.0, 0.3, 0.5),
        target=(0.0, 0.3, -1.0),
    )

    # Build the original scene.
    objects, lights = build_scene(args.obj)

    # Build the BVH once. Reuse it for all primary and secondary rays.
    scene = SceneAccelerator(objects)

    jobs = dict(LIGHTING_MODES) if args.compare else {}
    jobs[args.output] = dict(enable_shadows=True)

    for filename, flags in jobs.items():
        start = time.perf_counter()

        image = render(
            camera,
            scene,
            lights,
            max_depth=args.max_depth,
            sampling=args.sampling,
            samples=args.samples,
            seed=args.seed,
            **flags,
        )

        save_png(image, filename)

        print(
            f"Saved {filename} ({args.width}x{args.height}, "
            f"{args.sampling}, "
            f"{1 if args.sampling == 'none' else args.samples} "
            f"sample(s)/pixel, "
            f"{time.perf_counter() - start:.1f}s)"
        )


if __name__ == "__main__":
    main()