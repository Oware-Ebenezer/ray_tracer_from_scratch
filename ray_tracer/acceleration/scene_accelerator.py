import numpy as np

from .bvh import BVHNode


class SceneAccelerator:
    """
    Accelerates scene intersection tests using a BVH.

    Objects with bounding_box() are placed inside the BVH.
    Objects without bounding_box() are tested separately.
    This allows infinite planes to remain supported.
    """

    def __init__(self, objects, max_leaf_size=2):
        self.objects = list(objects)

        self.bounded_objects = [
            obj for obj in self.objects
            if callable(getattr(obj, "bounding_box", None))
        ]

        self.unbounded_objects = [
            obj for obj in self.objects
            if not callable(getattr(obj, "bounding_box", None))
        ]

        self.bvh = (
            BVHNode(self.bounded_objects, max_leaf_size)
            if self.bounded_objects
            else None
        )

    def hit(self, ray, t_min=1e-4, t_max=np.inf, stats=None):
        """Return the nearest intersection in the entire scene."""

        nearest = None

        if self.bvh is not None:
            nearest = self.bvh.hit(ray, t_min, t_max, stats)

            if nearest is not None:
                t_max = nearest.t

        for obj in self.unbounded_objects:
            if stats is not None:
                stats["primitive_tests"] += 1

            result = obj.hit(ray, t_min=t_min, t_max=t_max)

            if result is not None:
                nearest = result
                t_max = result.t

        return nearest

    def any_hit(self, ray, t_min=1e-4, t_max=np.inf, stats=None):
        """Return True if any object intersects the ray within the interval."""

        if self.bvh is not None:
            if self.bvh.hit(ray, t_min, t_max, stats) is not None:
                return True

        for obj in self.unbounded_objects:
            if stats is not None:
                stats["primitive_tests"] += 1

            if obj.hit(ray, t_min=t_min, t_max=t_max) is not None:
                return True

        return False