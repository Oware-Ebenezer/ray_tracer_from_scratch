"""Render the final scene ("Afternoon on the Kitchen Table") as a PNG.

From the project root:
    python render_final.py                    # 1280x720, regular 2x2 supersampling, all CPU cores
    python render_final.py --preview          # quick 320x180, 1 sample/pixel
    python render_final.py --orbit 15         # view from 15 degrees to the right
    python render_final.py --workers 1        # single process (slower; for timing comparisons)

Class activity: classmates pick colours and materials with --set (repeatable):
    python render_final.py --preview --set orange.base_color=0.2,0.7,0.2
    python render_final.py --preview --set calabash.reflectivity=0.6 --set wall.base_color=0.3,0.5,0.8
Material names and fields are listed in scenes/final_scene.py (MATERIALS).

Hang a photo in a frame on the back wall (it also shows in the brass and glass balls):
    python render_final.py --preview --photo my_photo.jpg
To upload the photo from a phone instead, run:  python phone_upload.py
"""

import argparse
import time
from pathlib import Path

from ray_tracer.acceleration.scene_accelerator import SceneAccelerator
from ray_tracer.recursive import DEFAULT_MAX_DEPTH
from ray_tracer.renderer import default_workers, render, save_png
from scenes.final_scene import BACKGROUND, MATERIALS, build_final_scene, make_camera


def parse_material_override(text):
    """'orange.base_color=0.2,0.7,0.2' -> ('orange', 'base_color', (0.2, 0.7, 0.2))."""
    try:
        target, value = text.split("=", 1)
        name, field = target.split(".", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected material.field=value, got {text!r}"
        ) from None

    if name not in MATERIALS:
        raise argparse.ArgumentTypeError(
            f"unknown material {name!r}; choose from {', '.join(MATERIALS)}"
        )
    if field not in MATERIALS[name]:
        raise argparse.ArgumentTypeError(
            f"unknown field {field!r}; choose from {', '.join(MATERIALS[name])}"
        )

    try:
        numbers = tuple(float(v) for v in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number or list of numbers") from None

    if field == "base_color":
        if len(numbers) != 3 or not all(0.0 <= v <= 1.0 for v in numbers):
            raise argparse.ArgumentTypeError("base_color needs three values between 0 and 1, e.g. 0.2,0.7,0.2")
        return name, field, numbers
    if len(numbers) != 1:
        raise argparse.ArgumentTypeError(f"{field} takes one number")
    return name, field, numbers[0]


def overrides_from(settings):
    overrides = {}
    for name, field, value in settings:
        overrides.setdefault(name, {})[field] = value
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--sampling", choices=("none", "regular", "jittered"), default="regular")
    parser.add_argument("--samples", type=int, default=4, help="samples per pixel (square number)")
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--orbit", type=float, default=0.0, help="camera orbit angle in degrees")
    parser.add_argument("--workers", type=int, default=default_workers(),
                        help="parallel processes (default: all CPU cores)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", dest="settings", action="append", default=[],
                        type=parse_material_override, metavar="MATERIAL.FIELD=VALUE",
                        help="change a material, e.g. orange.base_color=0.2,0.7,0.2")
    parser.add_argument("--preview", action="store_true",
                        help="quick 320x180 render, 1 sample/pixel")
    parser.add_argument("--output", help="PNG path (default: renders/final_<W>x<H>.png)")
    parser.add_argument("--photo", type=Path, help="image file to hang in a frame on the back wall")
    args = parser.parse_args()
    if args.photo is not None and not args.photo.is_file():
        parser.error(f"photo not found: {args.photo}")

    if args.preview:
        args.width, args.height, args.sampling = 320, 180, "none"
    output = Path(args.output or (
        "renders/preview.png" if args.preview else f"renders/final_{args.width}x{args.height}.png"
    ))
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        objects, lights = build_final_scene(overrides_from(args.settings), photo=args.photo)
    except (OSError, ValueError) as error:   # Pillow raises OSError for files it cannot read
        parser.error(f"cannot use photo {args.photo}: {error}")
    scene = SceneAccelerator(objects)
    camera = make_camera(args.width, args.height, args.orbit)
    samples = 1 if args.sampling == "none" else args.samples

    print(f"Rendering {output}: {args.width}x{args.height}, {args.sampling} sampling, "
          f"{samples} sample(s)/pixel, max depth {args.max_depth}, "
          f"{len(objects)} objects, {args.workers} worker(s)")

    start = time.perf_counter()
    image = render(
        camera,
        scene,
        lights,
        max_depth=args.max_depth,
        sampling=args.sampling,
        samples=samples,
        seed=args.seed,
        background=BACKGROUND,
        workers=args.workers,
        progress=True,
    )
    save_png(image, output)
    print(f"Saved {output} in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
