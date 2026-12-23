import numpy as np
from dataclasses import dataclass

from .ray import Ray
from .geometry.sphere import HitRecord, DEFAULT_T_MIN
from .acceleration.aabb import AABB


@dataclass
class Triangle:
    v0: np.ndarray
    v1: np.ndarray
    v2: np.ndarray
    material: object = None

    def __post_init__(self):
        self.v0 = np.asarray(self.v0, dtype=float)
        self.v1 = np.asarray(self.v1, dtype=float)
        self.v2 = np.asarray(self.v2, dtype=float)

        if any(v.shape != (3,) for v in (self.v0, self.v1, self.v2)):
            raise ValueError("Triangle vertices must be 3D vectors.")

    def normal(self):
        edge1 = self.v1 - self.v0
        edge2 = self.v2 - self.v0

        normal = np.cross(edge1, edge2)
        length = np.linalg.norm(normal)

        if length == 0:
            raise ValueError("Triangle vertices must not be collinear.")

        return normal / length

    def bounding_box(self):
        """Return the axis-aligned bounding box surrounding the triangle."""

        minimum = np.minimum(
            np.minimum(self.v0, self.v1),
            self.v2
        )

        maximum = np.maximum(
            np.maximum(self.v0, self.v1),
            self.v2
        )

        # Add a small padding to prevent zero-width dimensions.
        padding = np.full(3, 1e-6)

        return AABB(
            minimum - padding,
            maximum + padding
        )

    def hit(
        self,
        ray: Ray,
        t_min: float = DEFAULT_T_MIN,
        t_max: float = np.inf,
        epsilon: float = 1e-8
    ):
        """
        Return a HitRecord for the nearest valid intersection, or None.

        Uses the Moller-Trumbore ray-triangle intersection algorithm.
        """

        edge1 = self.v1 - self.v0
        edge2 = self.v2 - self.v0

        h = np.cross(ray.direction, edge2)
        a = np.dot(edge1, h)

        if -epsilon < a < epsilon:
            return None

        f = 1.0 / a
        s = ray.origin - self.v0

        u = f * np.dot(s, h)

        if u < 0.0 or u > 1.0:
            return None

        q = np.cross(s, edge1)
        v = f * np.dot(ray.direction, q)

        if v < 0.0 or u + v > 1.0:
            return None

        t = f * np.dot(edge2, q)

        if not (t_min < t < t_max):
            return None

        outward_normal = self.normal()

        barycentric = (1.0 - u - v, u, v)

        return HitRecord.from_ray(
            ray,
            t,
            outward_normal,
            material=self.material,
            barycentric=barycentric
        )