import unittest
import os
import tempfile

from ray_tracer.obj_loader import load_obj


class OBJLoaderTests(unittest.TestCase):

    def create_obj_file(self, content):
        temp_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".obj",
            delete=False
        )
        temp_file.write(content)
        temp_file.close()
        self.addCleanup(os.unlink, temp_file.name)
        return temp_file.name

    def test_load_triangle(self):
        content = """
        v 0 0 0
        v 1 0 0
        v 0 1 0
        f 1 2 3
        """

        path = self.create_obj_file(content)
        triangles = load_obj(path)

        self.assertEqual(len(triangles), 1)

    def test_load_quad(self):
        content = """
        v 0 0 0
        v 1 0 0
        v 1 1 0
        v 0 1 0
        f 1 2 3 4
        """

        path = self.create_obj_file(content)
        triangles = load_obj(path)

        self.assertEqual(len(triangles), 2)

    def test_load_negative_indices(self):
        content = """
        v 0 0 0
        v 1 0 0
        v 0 1 0
        f -3 -2 -1
        """

        path = self.create_obj_file(content)
        triangles = load_obj(path)

        self.assertEqual(len(triangles), 1)

    def test_load_face_with_texture_and_normal_indices(self):
        content = """
        v 0 0 0
        v 1 0 0
        v 0 1 0
        f 1/1/1 2/2/1 3/3/1
        """

        path = self.create_obj_file(content)
        triangles = load_obj(path)

        self.assertEqual(len(triangles), 1)


if __name__ == "__main__":
    unittest.main()