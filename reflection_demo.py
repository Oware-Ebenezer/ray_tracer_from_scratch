"""Task 4 demo: a mirror sphere and a glass sphere rendered at several maximum depths.

Writes one image per depth plus a side-by-side strip for the presentation:
    reflection_depth_0.png   (Phong only: mirror and glass look like plain spheres)
    reflection_depth_1.png   (one bounce: reflections appear, glass is still dark inside)
    reflection_depth_5.png   (light gets into and back out of the glass)
    reflection_comparison.png

Usage:
    python reflection_demo.py
    python reflection_demo.py --width 640 --height 360 --depths 0 1 2 5 10
"""
import argparse
import time

import numpy as np
from PIL import Image, ImageDraw

from ray_tracer.camera import Camera
from ray_tracer.geometry.plane import Plane
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.materials import Material, PointLight
from ray_tracer.recursive import trace_ray

BACKGROUND = np.array([0.55, 0.7, 0.9])  # light sky so reflections and refraction are easy to see


def build_scene():
    mirror = Material(base_color=(0.9, 0.9, 0.9), ambient=0.0, diffuse=0.05, specular=0.5,
                      shininess=200, reflectivity=0.9)
    glass = Material(base_color=(1.0, 1.0, 1.0), ambient=0.0, diffuse=0.0, specular=0.6,
                     shininess=300, transparency=0.95, refractive_index=1.5)
    red = Material(base_color=(0.85, 0.15, 0.15), ambient=0.15, diffuse=0.75, specular=0.3, shininess=30)
    yellow = Material(base_color=(0.95, 0.8, 0.15), ambient=0.15, diffuse=0.75, specular=0.3, shininess=30)
    green = Material(base_color=(0.2, 0.7, 0.3), ambient=0.15, diffuse=0.75, specular=0.3, shininess=30)
    floor = Material(base_color=(0.7, 0.7, 0.72), ambient=0.15, diffuse=0.75, specular=0.05,
                     shininess=8, reflectivity=0.15)

    objects = [
        Sphere((-1.3, 0.0, -4.2), 0.8, mirror),
        Sphere((0.55, -0.15, -3.0), 0.65, glass),
        Sphere((0.9, -0.35, -5.2), 0.45, red),     # seen through the glass
        Sphere((2.0, -0.4, -4.4), 0.4, yellow),
        Sphere((-0.3, -0.5, -2.6), 0.3, green),    # reflected in the mirror
        Plane((0.0, -0.8, 0.0), (0.0, 1.0, 0.0), floor),
    ]
    lights = [
        PointLight((-3.0, 4.0, -1.0), intensity=0.9),
        PointLight((3.0, 3.0, 0.0), color=(0.8, 0.85, 1.0), intensity=0.4),
    ]
    return objects, lights


def render(camera, objects, lights, max_depth):
    image = np.zeros((camera.height, camera.width, 3))
    for y in range(camera.height):
        for x in range(camera.width):
            ray = camera.generate_pixel_ray(x, y)
            image[y, x] = trace_ray(ray, objects, lights, max_depth=max_depth, background=BACKGROUND)
    return Image.fromarray((np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--depths", type=int, nargs="+", default=[0, 1, 5])
    args = parser.parse_args()

    camera = Camera(args.width, args.height, 55, position=(0.0, 0.4, 1.0), target=(0.0, -0.2, -4.0))
    objects, lights = build_scene()

    frames = []
    for depth in args.depths:
        start = time.perf_counter()
        img = render(camera, objects, lights, depth)
        elapsed = time.perf_counter() - start
        img.save(f"reflection_depth_{depth}.png")
        print(f"Saved reflection_depth_{depth}.png  (max depth {depth}, {elapsed:.1f}s)")
        frames.append((depth, img))

    strip = Image.new("RGB", (args.width * len(frames), args.height + 22), "white")
    draw = ImageDraw.Draw(strip)
    for i, (depth, img) in enumerate(frames):
        strip.paste(img, (i * args.width, 22))
        draw.text((i * args.width + 6, 5), f"max depth = {depth}", fill="black")
    strip.save("reflection_comparison.png")
    print("Saved reflection_comparison.png")


if __name__ == "__main__":
    main()
