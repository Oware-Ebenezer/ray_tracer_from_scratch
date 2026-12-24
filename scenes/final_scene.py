"""Final scene: "Afternoon on the Kitchen Table", a Ghanaian still life.

Every required feature is visible in one image:

    wooden table, mud-plaster wall   planes, hard shadows from several lights
    calabash, oranges, kola nuts     spheres, Phong diffuse + specular
    polished brass ball              recursive mirror reflection (like Akan brass goldweights)
    glass ball                       refraction, Fresnel, total internal reflection
    djembe drum                      OBJ triangle mesh (assets/djembe.obj) inside the BVH
    3 lights                         warm sun from a window, cool fill, dim back light

Coordinates follow the README: +Y up, the table top is the plane y = 0, the
camera looks towards -Z.

Class activity: change a colour or material in MATERIALS (or pass overrides to
build_final_scene) and render a quick preview:
    python render_final.py --preview
"""

from pathlib import Path

import numpy as np

from ray_tracer.camera import Camera
from ray_tracer.geometry.picture import ImageTexture, PicturePanel, fit_size
from ray_tracer.geometry.plane import Plane
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.materials import Material, PointLight
from ray_tracer.obj_loader import load_obj
from ray_tracer.triangle import Triangle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DJEMBE_OBJ = PROJECT_ROOT / "assets" / "djembe.obj"

# Dark warm brown, seen only in mirror/glass reflections of the empty room.
BACKGROUND = np.array([0.08, 0.06, 0.05])

# One place for every material, so the scene can be restyled without touching geometry.
MATERIALS = {
    "table": dict(base_color=(0.45, 0.26, 0.13), ambient=0.12, diffuse=0.8,
                  specular=0.15, shininess=20, reflectivity=0.08),
    "wall": dict(base_color=(0.82, 0.70, 0.52), ambient=0.18, diffuse=0.8,
                 specular=0.0, shininess=1),
    "calabash": dict(base_color=(0.80, 0.55, 0.22), ambient=0.12, diffuse=0.8,
                     specular=0.35, shininess=30),
    "orange": dict(base_color=(0.95, 0.45, 0.05), ambient=0.12, diffuse=0.8,
                   specular=0.4, shininess=50),
    "kola": dict(base_color=(0.55, 0.12, 0.10), ambient=0.12, diffuse=0.8,
                 specular=0.5, shininess=60),
    "brass": dict(base_color=(0.95, 0.75, 0.30), ambient=0.05, diffuse=0.3,
                  specular=0.9, shininess=200, reflectivity=0.75),
    "glass": dict(base_color=(1.0, 1.0, 1.0), ambient=0.0, diffuse=0.05,
                  specular=0.9, shininess=300, transparency=0.92,
                  refractive_index=1.5),
    "djembe": dict(base_color=(0.35, 0.18, 0.08), ambient=0.12, diffuse=0.8,
                   specular=0.25, shininess=25),
    # Used only when a photo is hung on the wall (--photo). The photo's own colours
    # replace base_color, so "photo" has no base_color field.
    "photo": dict(ambient=0.30, diffuse=0.75, specular=0.10, shininess=40),
    "frame": dict(base_color=(0.22, 0.12, 0.06), ambient=0.12, diffuse=0.7,
                  specular=0.3, shininess=40),
}

# The photo hangs on the wall above the brass ball, inside this box (world units).
PHOTO_CENTER = np.array([1.0, 1.15, -2.995])   # 5 mm in front of the wall (z = -3)
PHOTO_MAX_SIZE = (1.5, 0.9)                     # (width, height), frame included
PHOTO_FRAME_WIDTH = 0.05

# Where the camera looks, and its resting position (orbit angle 0).
LOOK_AT = np.array([0.0, 0.40, -0.9])
CAMERA_OFFSET = np.array([0.0, 0.75, 3.1])  # camera position = LOOK_AT + offset
VERTICAL_FOV = 40.0


def make_materials(overrides=None):
    """Build Material objects from MATERIALS, with optional per-material overrides.

    Example: make_materials({"orange": {"base_color": (0.2, 0.7, 0.2)}})
    """
    overrides = overrides or {}
    unknown = set(overrides) - set(MATERIALS)
    if unknown:
        raise KeyError(f"Unknown material(s): {sorted(unknown)}; choose from {sorted(MATERIALS)}")
    return {
        name: Material(**{**fields, **overrides.get(name, {})})
        for name, fields in MATERIALS.items()
    }


def place_mesh(triangles, offset, material):
    """Return copies of OBJ triangles moved by `offset` and given `material`."""
    offset = np.asarray(offset, dtype=float)
    return [
        Triangle(t.v0 + offset, t.v1 + offset, t.v2 + offset, material=material)
        for t in triangles
    ]


def make_photo_panel(photo, materials):
    """A framed PicturePanel for `photo` (a file path or an ImageTexture), fitted to its shape."""
    texture = photo if isinstance(photo, ImageTexture) else ImageTexture.from_file(photo)
    inner_w, inner_h = fit_size(texture.aspect,
                                PHOTO_MAX_SIZE[0] - 2 * PHOTO_FRAME_WIDTH,
                                PHOTO_MAX_SIZE[1] - 2 * PHOTO_FRAME_WIDTH)
    return PicturePanel(
        PHOTO_CENTER, right=(1.0, 0.0, 0.0), up=(0.0, 1.0, 0.0),
        width=inner_w + 2 * PHOTO_FRAME_WIDTH, height=inner_h + 2 * PHOTO_FRAME_WIDTH,
        texture=texture, material=materials["photo"],
        frame_width=PHOTO_FRAME_WIDTH, frame_material=materials["frame"],
    )


def build_final_scene(material_overrides=None, obj_path=DJEMBE_OBJ, photo=None):
    """Return (objects, lights) for the final scene.

    photo -- optional image path or ImageTexture, hung in a frame on the back wall.
    """
    m = make_materials(material_overrides)

    objects = [
        Plane((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), m["table"]),
        Plane((0.0, 0.0, -3.0), (0.0, 0.0, 1.0), m["wall"]),

        Sphere((-0.15, 0.42, -1.05), 0.42, m["calabash"]),
        Sphere((-0.30, 0.95, -1.10), 0.16, m["orange"]),   # oranges resting on the calabash
        Sphere((0.02, 0.93, -1.00), 0.15, m["orange"]),

        Sphere((0.80, 0.09, -0.10), 0.09, m["kola"]),      # kola nuts in front, right
        Sphere((0.97, 0.08, -0.22), 0.08, m["kola"]),

        Sphere((0.65, 0.35, -1.15), 0.35, m["brass"]),     # mirror
        Sphere((0.15, 0.28, -0.25), 0.28, m["glass"]),     # refraction
    ]

    objects += place_mesh(load_obj(obj_path), (-0.95, 0.0, -1.55), m["djembe"])

    if photo is not None:
        objects.append(make_photo_panel(photo, m))

    lights = [
        PointLight((-3.0, 3.5, 1.5), color=(1.0, 0.85, 0.65), intensity=0.85),  # warm window sun
        PointLight((2.5, 2.0, 1.5), color=(0.65, 0.75, 1.0), intensity=0.35),   # cool fill
        PointLight((0.5, 3.0, -2.0), color=(1.0, 0.95, 0.9), intensity=0.25),   # back light
    ]

    return objects, lights


def camera_position(orbit_degrees=0.0):
    """Camera position after orbiting `orbit_degrees` around the vertical axis through LOOK_AT.

    Positive angles move the camera to the right (counter-clockwise seen from above).
    """
    a = np.radians(orbit_degrees)
    x, y, z = CAMERA_OFFSET
    rotated = np.array([x * np.cos(a) + z * np.sin(a), y, -x * np.sin(a) + z * np.cos(a)])
    return LOOK_AT + rotated


def make_camera(width, height, orbit_degrees=0.0):
    """Camera for the final scene, optionally orbited around the table."""
    return Camera(
        width=width,
        height=height,
        vertical_fov_degrees=VERTICAL_FOV,
        position=camera_position(orbit_degrees),
        target=LOOK_AT,
    )
