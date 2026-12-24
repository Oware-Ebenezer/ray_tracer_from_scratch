"""Render the 48-frame animation of the final scene and join it into a video.

The camera orbits around the table (default: from -20 to +20 degrees), easing
in and out, so the reflections in the brass ball and the image inside the
glass ball change from frame to frame.

From the project root:
    python animate.py                         # 48 frames, 640x360, 1 sample/pixel, all CPU cores
    python animate.py --width 1280 --height 720 --sampling regular --samples 4   # full quality (slow)
    python animate.py --frames 8 --width 160 --height 90                         # quick test

Frames go to renders/animation/frame_000.png ... and frames that already exist
are skipped, so an interrupted run can be restarted (or split across machines,
e.g. Google Colab, with --start/--end). Use --overwrite to render them again.
When every frame exists, FFmpeg (if installed) writes renders/animation.mp4.
"""

import argparse
import math
import shutil
import subprocess
import time
from pathlib import Path

from ray_tracer.acceleration.scene_accelerator import SceneAccelerator
from ray_tracer.recursive import DEFAULT_MAX_DEPTH
from ray_tracer.renderer import default_workers, render, save_png
from scenes.final_scene import BACKGROUND, build_final_scene, make_camera


def orbit_angle(frame, frames, sweep):
    """Camera angle for `frame`: eases from -sweep/2 to +sweep/2 (cosine ease-in-out)."""
    if frames == 1:
        return 0.0
    progress = frame / (frames - 1)
    return -sweep / 2.0 * math.cos(math.pi * progress)


def encode_video(frame_dir, output, fps):
    if shutil.which("ffmpeg") is None:
        print("FFmpeg not found: frames are saved, but no video was made. "
              "Install FFmpeg or join the frames with a video editor.")
        return False
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
         "-i", str(frame_dir / "frame_%03d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(output)],
        check=True,
    )
    print(f"Saved {output}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--sampling", choices=("none", "regular", "jittered"), default="none")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--sweep", type=float, default=40.0, help="total orbit in degrees")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--start", type=int, default=0, help="first frame to render")
    parser.add_argument("--end", type=int, help="stop before this frame (default: all)")
    parser.add_argument("--overwrite", action="store_true", help="re-render existing frames")
    parser.add_argument("--frame-dir", default="renders/animation")
    parser.add_argument("--output", default="renders/animation.mp4")
    args = parser.parse_args()

    frame_dir = Path(args.frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    end = args.frames if args.end is None else min(args.end, args.frames)
    samples = 1 if args.sampling == "none" else args.samples

    objects, lights = build_final_scene()
    scene = SceneAccelerator(objects)  # built once, reused for every frame

    print(f"Animation: frames {args.start}-{end - 1} of {args.frames}, {args.width}x{args.height}, "
          f"{args.sampling} sampling ({samples}/pixel), {args.workers} worker(s)")

    total_start = time.perf_counter()
    rendered = 0
    for frame in range(args.start, end):
        path = frame_dir / f"frame_{frame:03d}.png"
        if path.exists() and not args.overwrite:
            print(f"Frame {frame:3d}: exists, skipped")
            continue

        angle = orbit_angle(frame, args.frames, args.sweep)
        print(f"Frame {frame:3d}: orbit {angle:+6.2f} degrees")
        start = time.perf_counter()
        image = render(
            make_camera(args.width, args.height, angle),
            scene,
            lights,
            max_depth=args.max_depth,
            sampling=args.sampling,
            samples=samples,
            seed=frame,
            background=BACKGROUND,
            workers=args.workers,
            progress=True,
        )
        save_png(image, path)
        rendered += 1
        print(f"Frame {frame:3d}: saved in {time.perf_counter() - start:.1f}s")

    print(f"Rendered {rendered} frame(s) in {time.perf_counter() - total_start:.1f}s")

    missing = [f for f in range(args.frames) if not (frame_dir / f"frame_{f:03d}.png").exists()]
    if missing:
        print(f"{len(missing)} frame(s) still missing (first: {missing[0]}); video not made yet.")
    else:
        encode_video(frame_dir, Path(args.output), args.fps)


if __name__ == "__main__":
    main()
