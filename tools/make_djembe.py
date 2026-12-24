"""Generate assets/djembe.obj: a low-poly djembe drum made by the group.

The drum is a "lathe" (surface of revolution): a 2D side outline (radius, height)
is spun around the vertical Y axis in `segments` steps. Each pair of neighbouring
outline points and angles makes one quad, which is written as one OBJ face; the
group's OBJ loader triangulates it.

The model is about 0.95 units tall, standing on y = 0 and centred on the Y axis.
It is placed in the scene by translation when loaded (see scenes/final_scene.py).

Run from the project root:
    python tools/make_djembe.py
    python tools/make_djembe.py --segments 24 --output assets/djembe.obj
"""

import argparse
import math
from pathlib import Path

# (radius, height) from the base to the top, outside of the drum.
# Narrow foot -> waist -> flared bowl -> rim. Ends on the axis to close the drumhead.
DJEMBE_PROFILE = [
    (0.00, 0.00),   # centre of the base
    (0.16, 0.00),   # foot edge
    (0.12, 0.25),   # foot narrows
    (0.08, 0.45),   # waist
    (0.15, 0.62),   # bowl opens out
    (0.26, 0.85),   # widest part of the bowl
    (0.27, 0.95),   # rim
    (0.00, 0.95),   # centre of the drumhead
]


def lathe(profile, segments):
    """Return (vertices, faces) for a surface of revolution around the Y axis.

    Faces are 1-based OBJ index lists, wound counter-clockwise seen from
    outside so normals point outwards. Points with radius 0 are shared by all
    segments, so faces touching the axis become triangles instead of quads.
    """

    vertices = []
    rings = []  # rings[i][j] = OBJ index of profile point i at angle step j

    for radius, height in profile:
        if radius == 0.0:
            vertices.append((0.0, height, 0.0))
            rings.append([len(vertices)] * segments)
            continue

        ring = []
        for j in range(segments):
            angle = 2.0 * math.pi * j / segments
            vertices.append((radius * math.cos(angle), height, radius * math.sin(angle)))
            ring.append(len(vertices))
        rings.append(ring)

    faces = []
    for i in range(len(profile) - 1):
        for j in range(segments):
            k = (j + 1) % segments
            quad = [rings[i][j], rings[i + 1][j], rings[i + 1][k], rings[i][k]]
            # Drop repeated corners where the face touches the axis.
            face = [v for n, v in enumerate(quad) if v not in quad[:n]]
            if len(face) >= 3:
                faces.append(face)

    return vertices, faces


def write_obj(path, vertices, faces, comment):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as obj:
        for line in comment.splitlines():
            obj.write(f"# {line}\n")
        for x, y, z in vertices:
            obj.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for face in faces:
            obj.write("f " + " ".join(str(v) for v in face) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segments", type=int, default=16,
                        help="steps around the drum (more = smoother, slower)")
    parser.add_argument("--output", default="assets/djembe.obj")
    args = parser.parse_args()

    vertices, faces = lathe(DJEMBE_PROFILE, args.segments)
    write_obj(
        args.output,
        vertices,
        faces,
        "Low-poly djembe drum for the CSSD 315 ray tracer final scene.\n"
        "Created by the group with tools/make_djembe.py (no third-party asset).\n"
        f"{len(vertices)} vertices, {len(faces)} faces, {args.segments} segments.",
    )
    print(f"Wrote {args.output}: {len(vertices)} vertices, {len(faces)} faces")


if __name__ == "__main__":
    main()
