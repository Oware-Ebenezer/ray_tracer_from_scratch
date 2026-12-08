"""Render a demo scene: camera -> geometry -> Phong + reflection/refraction -> PNG.

Usage:
    python main.py                       # 320x240 -> render.png
    python main.py --width 1280 --height 720 --output final.png
    python main.py --obj model.obj       # add an OBJ mesh to the scene
    python main.py --compare             # also write render_1..5 lighting breakdowns
    python main.py --max-depth 0         # turn off reflection/refraction bounces
"""
import argparse
import time

import numpy as np
from PIL import Image

from ray_tracer.camera import Camera
from ray_tracer.geometry.plane import Plane
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.materials import Material, PointLight
from ray_tracer.obj_loader import load_obj
from ray_tracer.recursive import DEFAULT_MAX_DEPTH, trace_ray

BACKGROUND = np.array([0.08, 0.09, 0.12])

LIGHTING_MODES = {
    "render_1_ambient.png": dict(enable_ambient=True, enable_diffuse=False, enable_specular=False, enable_shadows=False),
    "render_2_diffuse.png": dict(enable_ambient=False, enable_diffuse=True, enable_specular=False, enable_shadows=False),
    "render_3_specular.png": dict(enable_ambient=False, enable_diffuse=False, enable_specular=True, enable_shadows=False),
    "render_4_phong_no_shadows.png": dict(enable_shadows=False),
    "render_5_phong_with_shadows.png": dict(enable_shadows=True),
}


def build_scene(obj_path=None):
    red_glossy = Material(base_color=(0.85, 0.15, 0.15), ambient=0.15, diffuse=0.7, specular=0.6, shininess=40)
    blue_matte = Material(base_color=(0.15, 0.45, 0.85), ambient=0.15, diffuse=0.8, specular=0.1, shininess=10)
    floor_mat = Material(base_color=(0.75, 0.75, 0.75), ambient=0.15, diffuse=0.75, specular=0.1, shininess=16)

    objects = [
        Sphere(center=(-0.7, 0.0, -3.5), radius=0.7, material=red_glossy),
        Sphere(center=(0.8, -0.2, -3.0), radius=0.5, material=blue_matte),
        Plane(point=(0.0, -0.7, 0.0), normal=(0.0, 1.0, 0.0), material=floor_mat),
    ]

    if obj_path:
        mesh_mat = Material(base_color=(0.3, 0.8, 0.4), ambient=0.15, diffuse=0.7, specular=0.3, shininess=24)
        for tri in load_obj(obj_path):
            tri.material = mesh_mat
            objects.append(tri)

    # Key light + softer cool fill light
    lights = [
        PointLight(position=(-2.5, 3.5, -1.5), color=(1.0, 0.98, 0.95), intensity=0.9),
        PointLight(position=(2.5, 2.0, -1.5), color=(0.7, 0.8, 1.0), intensity=0.45),
    ]
    return objects, lights


def render(camera, objects, lights, max_depth=DEFAULT_MAX_DEPTH, **lighting_flags):
    image = np.zeros((camera.height, camera.width, 3), dtype=np.float64)
    for y in range(camera.height):
        for x in range(camera.width):
            image[y, x] = trace_ray(camera.generate_pixel_ray(x, y), objects, lights,
                                    max_depth=max_depth, background=BACKGROUND, **lighting_flags)
    return image


def save_png(image, path):
    Image.fromarray((np.clip(image, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--fov", type=float, default=67.4, help="vertical field of view in degrees")
    parser.add_argument("--obj", help="optional OBJ mesh to add to the scene")
    parser.add_argument("--output", default="render.png")
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH,
                        help="maximum reflection/refraction bounces (0 = Phong only)")
    parser.add_argument("--compare", action="store_true", help="also render the five lighting breakdown images")
    args = parser.parse_args()

    camera = Camera(
        width=args.width,
        height=args.height,
        vertical_fov_degrees=args.fov,
        position=(0.0, 0.3, 0.5),
        target=(0.0, 0.3, -1.0),
    )
    objects, lights = build_scene(args.obj)

    jobs = dict(LIGHTING_MODES) if args.compare else {}
    jobs[args.output] = dict(enable_shadows=True)

    for filename, flags in jobs.items():
        start = time.perf_counter()
        save_png(render(camera, objects, lights, max_depth=args.max_depth, **flags), filename)
        print(f"Saved {filename} ({args.width}x{args.height}, {time.perf_counter() - start:.1f}s)")


if __name__ == "__main__":
    main()
