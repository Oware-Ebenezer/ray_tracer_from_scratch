"""Render and benchmark the three Member 6 pixel-sampling methods.

From the project root:
    python sampling_comparison.py
    python sampling_comparison.py --width 160 --height 120 --max-depth 1
    python sampling_comparison.py --samples 9 --output-dir results_9_samples

The three methods use the same scene, camera, resolution, lighting settings,
rendering depth, and machine. PNG writing is excluded from render timings.
"""
import argparse
import csv
import platform
import time
from pathlib import Path

from PIL import Image, ImageDraw

from main import build_scene, render, save_png
from ray_tracer.camera import Camera
from ray_tracer.recursive import DEFAULT_MAX_DEPTH
from ray_tracer.sampling import DEFAULT_SAMPLE_COUNT


METHODS = (
    ("none", "1 sample per pixel", 1),
    ("regular", "Regular supersampling", None),
    ("jittered", "Jittered supersampling", None),
)


def build_comparison_panel(images, labels, output_path):
    """Save all render results in one horizontally arranged comparison PNG."""
    width, height = images[0].size
    label_height = 28
    panel = Image.new("RGB", (width * len(images), height + label_height), "white")
    draw = ImageDraw.Draw(panel)

    for index, (image, label) in enumerate(zip(images, labels)):
        x_position = index * width
        draw.text((x_position + 7, 8), label, fill="black")
        panel.paste(image, (x_position, label_height))

    panel.save(output_path)


def run_benchmark(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    camera = Camera(
        width=args.width,
        height=args.height,
        vertical_fov_degrees=args.fov,
        position=(0.0, 0.3, 0.5),
        target=(0.0, 0.3, -1.0),
    )
    objects, lights = build_scene(args.obj)

    images = []
    labels = []
    timing_rows = []

    for method, label, fixed_sample_count in METHODS:
        sample_count = fixed_sample_count or args.samples
        start = time.perf_counter()
        image_array = render(
            camera,
            objects,
            lights,
            max_depth=args.max_depth,
            sampling=method,
            samples=sample_count,
            seed=args.seed,
            enable_shadows=True,
        )
        elapsed = time.perf_counter() - start

        image_path = output_dir / f"sampling_{method}.png"
        save_png(image_array, image_path)
        images.append(Image.open(image_path).convert("RGB"))
        labels.append(label)

        timing_rows.append({
            "method": method,
            "samples_per_pixel": sample_count,
            "width": args.width,
            "height": args.height,
            "max_depth": args.max_depth,
            "seed": args.seed,
            "render_seconds": f"{elapsed:.6f}",
            "python_version": platform.python_version(),
            "machine": platform.platform(),
            "processor": platform.processor() or "not reported",
        })
        print(f"{label}: {elapsed:.3f} seconds ({sample_count} sample(s)/pixel)")

    comparison_path = output_dir / "sampling_comparison.png"
    build_comparison_panel(images, labels, comparison_path)

    csv_path = output_dir / "sampling_timings.csv"
    fieldnames = list(timing_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(timing_rows)

    print(f"\nSaved individual images and side-by-side comparison in: {output_dir}")
    print(f"Saved timing table: {csv_path}")
    print("Timing covers rendering only; PNG saving is excluded.")
    print(f"Test conditions: {args.width}x{args.height}, max depth {args.max_depth}, "
          f"same scene/camera, shadows enabled, seed {args.seed}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--fov", type=float, default=67.4)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLE_COUNT,
                        help="supersampling count; must be a square number such as 4, 9, or 16")
    parser.add_argument("--seed", type=int, default=2026,
                        help="seed used for reproducible jittered sampling")
    parser.add_argument("--obj", help="optional OBJ mesh to include in the scene")
    parser.add_argument("--output-dir", default="sampling_results")
    args = parser.parse_args()

    # Validate the supersampling count before starting any expensive renders.
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if int(args.samples ** 0.5) ** 2 != args.samples:
        parser.error("--samples must be a square number such as 4, 9, or 16")
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if args.max_depth < 0:
        parser.error("--max-depth cannot be negative")

    run_benchmark(args)


if __name__ == "__main__":
    main()
