"""Image textures and a framed picture panel (photo-texture feature).

A PicturePanel is a flat rectangle that shows an image. Each hit returns a
copy of the panel's material whose base_color is the image colour at that
point, so Phong lighting, shadows, reflections, refraction and the BVH work
on it without any change to those modules.

Texture coordinates: u runs 0 -> 1 from the left edge to the right edge of the
picture, v runs 0 -> 1 from the bottom edge to the top edge.
"""

import copy

import numpy as np

from ray_tracer.acceleration.aabb import AABB
from ray_tracer.vectors import normalize
from .sphere import DEFAULT_T_MIN, HitRecord

PARALLEL_EPSILON = 1e-8
DEFAULT_MAX_TEXTURE_SIZE = 512   # longest side in pixels; keeps memory and worker start-up small


class ImageTexture:
    """An RGB image sampled with bilinear filtering."""

    def __init__(self, pixels):
        pixels = np.asarray(pixels, dtype=np.float64)
        if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.shape[0] < 1 or pixels.shape[1] < 1:
            raise ValueError("texture pixels must be an array of shape (height, width, 3)")
        if pixels.min() < 0.0 or pixels.max() > 1.0:
            raise ValueError("texture values must be between 0 and 1")
        self.pixels = pixels
        self.height, self.width = pixels.shape[:2]

    @classmethod
    def from_file(cls, path, max_size=DEFAULT_MAX_TEXTURE_SIZE):
        """Load a photo, apply its EXIF rotation and shrink it so the longest side is <= max_size."""
        from PIL import Image, ImageOps

        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((max_size, max_size), Image.LANCZOS)
            return cls(np.asarray(image, dtype=np.float64) / 255.0)

    @property
    def aspect(self):
        """Width divided by height."""
        return self.width / self.height

    def sample(self, u, v):
        """Bilinearly interpolated colour at (u, v); values outside [0, 1] are clamped to the edge."""
        u = min(max(float(u), 0.0), 1.0)
        v = min(max(float(v), 0.0), 1.0)
        # Pixel centres sit at (i + 0.5); row 0 is the top of the image, so flip v.
        x = u * self.width - 0.5
        y = (1.0 - v) * self.height - 0.5
        x0 = int(np.floor(x))
        y0 = int(np.floor(y))
        fx = x - x0
        fy = y - y0
        x0c, x1c = np.clip([x0, x0 + 1], 0, self.width - 1)
        y0c, y1c = np.clip([y0, y0 + 1], 0, self.height - 1)
        p = self.pixels
        top = (1.0 - fx) * p[y0c, x0c] + fx * p[y0c, x1c]
        bottom = (1.0 - fx) * p[y1c, x0c] + fx * p[y1c, x1c]
        return (1.0 - fy) * top + fy * bottom


def fit_size(aspect, max_width, max_height):
    """Largest (width, height) with the given aspect ratio that fits inside max_width x max_height."""
    if aspect <= 0:
        raise ValueError("aspect must be positive")
    width = min(max_width, max_height * aspect)
    return width, width / aspect


class PicturePanel:
    """A rectangle showing `texture`, with an optional solid frame around it.

    center       -- centre of the panel (frame included)
    right, up    -- directions of the panel's width and height; made perpendicular unit vectors
    width/height -- outer size, frame included
    material     -- template whose ambient/diffuse/specular/... are used for the picture;
                    its base_color is replaced per hit by the texture colour
    frame_width  -- thickness of the border, in world units (0 = no frame)
    """

    def __init__(self, center, right, up, width, height, texture, material,
                 frame_width=0.0, frame_material=None):
        self.center = np.asarray(center, dtype=float)
        if self.center.shape != (3,):
            raise ValueError("center must contain exactly three coordinates")
        self.right = normalize(right)
        # Remove any part of `up` along `right` so the axes are perpendicular.
        up = np.asarray(up, dtype=float)
        self.up = normalize(up - np.dot(up, self.right) * self.right)
        self.normal = normalize(np.cross(self.right, self.up))
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if frame_width < 0 or 2 * frame_width >= min(width, height):
            raise ValueError("frame_width must be >= 0 and leave room for the picture")
        if frame_width > 0 and frame_material is None:
            raise ValueError("a frame needs a frame_material")
        self.width = float(width)
        self.height = float(height)
        self.texture = texture
        self.material = material
        self.frame_width = float(frame_width)
        self.frame_material = frame_material

    def uv(self, point):
        """Texture (u, v) of a point on the panel, or None if it lies on the frame or outside."""
        d = np.asarray(point, dtype=float) - self.center
        x = np.dot(d, self.right)
        y = np.dot(d, self.up)
        inner_w = self.width - 2 * self.frame_width
        inner_h = self.height - 2 * self.frame_width
        u = x / inner_w + 0.5
        v = y / inner_h + 0.5
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            return u, v
        return None

    def hit(self, ray, t_min: float = DEFAULT_T_MIN, t_max: float = np.inf):
        """Return a HitRecord for a hit with t_min < t < t_max, or None."""
        denominator = np.dot(ray.direction, self.normal)
        if abs(denominator) < PARALLEL_EPSILON:
            return None
        t = np.dot(self.center - ray.origin, self.normal) / denominator
        if not (t_min < t < t_max):
            return None

        point = ray.at(t)
        d = point - self.center
        if abs(np.dot(d, self.right)) > self.width / 2 or abs(np.dot(d, self.up)) > self.height / 2:
            return None

        coords = self.uv(point)
        if coords is None:
            material = self.frame_material
        else:
            material = copy.copy(self.material)
            material.base_color = self.texture.sample(*coords)
        return HitRecord.from_ray(ray, t, self.normal, material)

    def bounding_box(self):
        """Axis-aligned box around the four corners, padded so it is never flat."""
        half_r = self.right * self.width / 2
        half_u = self.up * self.height / 2
        corners = np.array([self.center + sr * half_r + su * half_u
                            for sr in (-1, 1) for su in (-1, 1)])
        pad = 1e-6
        return AABB(corners.min(axis=0) - pad, corners.max(axis=0) + pad)
