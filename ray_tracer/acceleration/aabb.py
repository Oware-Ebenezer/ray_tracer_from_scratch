import numpy as np


class AABB:
    """Axis-Aligned Bounding Box in 3D space."""

    def __init__(self, minimum, maximum):
        self.minimum = np.asarray(minimum, dtype=float)
        self.maximum = np.asarray(maximum, dtype=float)

        if self.minimum.shape != (3,) or self.maximum.shape != (3,):
            raise ValueError("AABB bounds must be 3D vectors.")

        if np.any(self.minimum > self.maximum):
            raise ValueError("AABB minimum cannot exceed maximum.")

    def hit(self, ray, t_min=1e-4, t_max=np.inf):
        """Check whether a ray intersects this bounding box."""

        for axis in range(3):
            direction = ray.direction[axis]
            origin = ray.origin[axis]

            # Handle rays parallel to the current pair of box faces.
            if abs(direction) < 1e-12:
                if origin < self.minimum[axis] or origin > self.maximum[axis]:
                    return False
                continue

            inv_direction = 1.0 / direction

            t0 = (self.minimum[axis] - origin) * inv_direction
            t1 = (self.maximum[axis] - origin) * inv_direction

            if inv_direction < 0:
                t0, t1 = t1, t0

            t_min = max(t_min, t0)
            t_max = min(t_max, t1)

            if t_max < t_min:
                return False

        return True

    @staticmethod
    def surrounding_box(box1, box2):
        """Create a box that completely encloses two bounding boxes."""

        minimum = np.minimum(box1.minimum, box2.minimum)
        maximum = np.maximum(box1.maximum, box2.maximum)

        return AABB(minimum, maximum)

    @property
    def centroid(self):
        """Return the centre of the bounding box."""

        return (self.minimum + self.maximum) / 2.0

    @property
    def extent(self):
        """Return the width, height and depth of the box."""

        return self.maximum - self.minimum