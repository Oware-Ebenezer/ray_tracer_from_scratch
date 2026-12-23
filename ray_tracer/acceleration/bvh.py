import numpy as np

from .aabb import AABB


class BVHNode:
    """A node in a Bounding Volume Hierarchy."""

    def __init__(self, objects, max_leaf_size=2):
        if not objects:
            raise ValueError("BVH requires at least one object.")

        if max_leaf_size < 1:
            raise ValueError("max_leaf_size must be at least 1.")

        self.left = None
        self.right = None
        self.objects = None

        # Calculate the bounding box of all objects in this node.
        boxes = [obj.bounding_box() for obj in objects]

        self.box = boxes[0]

        for box in boxes[1:]:
            self.box = AABB.surrounding_box(self.box, box)

        # Stop splitting when the node contains few enough objects.
        if len(objects) <= max_leaf_size:
            self.objects = objects
            return

        # Find the axis with the greatest spatial extent.
        axis = int(np.argmax(self.box.extent))

        # Sort objects using their bounding-box centres.
        objects = sorted(
            objects,
            key=lambda obj: obj.bounding_box().centroid[axis]
        )

        # Divide the objects into two groups.
        middle = len(objects) // 2

        self.left = BVHNode(objects[:middle], max_leaf_size)
        self.right = BVHNode(objects[middle:], max_leaf_size)

    def hit(self, ray, t_min=1e-4, t_max=np.inf, stats=None):
        """Return the nearest intersection within this BVH."""

        if stats is not None:
            stats["box_tests"] += 1

        if not self.box.hit(ray, t_min, t_max):
            return None

        nearest = None

        if self.objects is not None:
            for obj in self.objects:

                if stats is not None:
                    stats["primitive_tests"] += 1

                result = obj.hit(ray, t_min, t_max)

                if result is not None:
                    nearest = result
                    t_max = result.t

            return nearest

        # Test the left child first.
        left_hit = self.left.hit(ray, t_min, t_max, stats)

        if left_hit is not None:
            nearest = left_hit
            t_max = left_hit.t

        # Test the right child using the closest distance found so far.
        right_hit = self.right.hit(ray, t_min, t_max, stats)

        if right_hit is not None:
            nearest = right_hit

        return nearest