"""Ray-sphere intersection (Member 2).

Also defines HitRecord, the result object returned by every hit() method.
plane.py imports HitRecord from this file.
"""

from dataclasses import dataclass
import numpy as np

from ray_tracer.acceleration.aabb import AABB


@dataclass
class HitRecord:
    """Everything the renderer needs to know about one ray-surface hit.

    t           -- distance along the ray (hit point = origin + t * direction)
    point       -- exact 3D position of the hit
    normal      -- unit surface normal, always pointing AGAINST the incoming ray
    front_face  -- True if the ray hit the outside of the surface,
                   False if it hit from the inside
    material    -- material of the object that was hit
    barycentric -- optional barycentric coordinates for triangle intersections
    """

    t: float
    point: np.ndarray
    normal: np.ndarray
    front_face: bool
    material: object = None
    barycentric: tuple = None

    @classmethod
    def from_ray(
        cls,
        ray,
        t,
        outward_normal,
        material=None,
        barycentric=None
    ):
        """Build a HitRecord and determine front/back face from the ray."""

        point = ray.at(t)

        front_face = bool(
            np.dot(ray.direction, outward_normal) <= 0.0
        )

        normal = outward_normal if front_face else -outward_normal

        return cls(
            t=float(t),
            point=point,
            normal=normal,
            front_face=front_face,
            material=material,
            barycentric=barycentric
        )


# Smallest distance we accept as a hit.
DEFAULT_T_MIN = 1e-4


class Sphere:
    """A sphere defined by its centre and radius."""

    def __init__(self, center, radius: float, material=None):

        center = np.asarray(center, dtype=float)

        if center.shape != (3,):
            raise ValueError(
                "Sphere center must contain exactly three coordinates (x, y, z)."
            )

        if radius <= 0:
            raise ValueError("Sphere radius must be positive.")

        self.center = center
        self.radius = float(radius)
        self.material = material

    def bounding_box(self):
        """Return the axis-aligned bounding box surrounding the sphere."""

        radius_vector = np.array([self.radius] * 3)

        return AABB(
            self.center - radius_vector,
            self.center + radius_vector
        )

    def hit(self, ray, t_min: float = DEFAULT_T_MIN, t_max: float = np.inf):
        """Return a HitRecord for the nearest valid hit, or None."""

        oc = ray.origin - self.center

        a = np.dot(ray.direction, ray.direction)
        half_b = np.dot(oc, ray.direction)
        c = np.dot(oc, oc) - self.radius ** 2

        discriminant = half_b ** 2 - a * c

        if discriminant < 0:
            return None

        sqrt_disc = np.sqrt(discriminant)

        t = (-half_b - sqrt_disc) / a

        if not (t_min < t < t_max):
            t = (-half_b + sqrt_disc) / a

            if not (t_min < t < t_max):
                return None

        hit_point = ray.at(t)

        outward_normal = (hit_point - self.center) / self.radius

        return HitRecord.from_ray(
            ray,
            t,
            outward_normal,
            self.material
        )