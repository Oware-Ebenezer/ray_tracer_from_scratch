import numpy as np
from dataclasses import dataclass
from .ray import Ray


@dataclass
class Triangle:
    v0: np.ndarray
    v1: np.ndarray
    v2: np.ndarray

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

    def intersect(self, ray: Ray, epsilon=1e-8):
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

        if t <= epsilon:
            return None

        point = ray.at(t)

        return {
            "t": t,
            "point": point,
            "normal": self.normal(),
            "barycentric": (1.0 - u - v, u, v)
        }