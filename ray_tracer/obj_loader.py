from .triangle import Triangle


def load_obj(file_path):
    """
    Load vertices and faces from a Wavefront OBJ file.

    Supports:
    - Vertex positions (v)
    - Triangular faces (f)
    - Quadrilateral and polygon faces
    - Face formats: v, v/vt, v//vn, v/vt/vn
    - Positive and negative vertex indices

    Returns a list of Triangle objects.
    """

    vertices = []
    triangles = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()
            command = parts[0]

            if command == "v":
                if len(parts) < 4:
                    raise ValueError(
                        f"Invalid vertex at line {line_number}"
                    )

                vertex = [
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3])
                ]

                vertices.append(vertex)

            elif command == "f":
                if len(parts) < 4:
                    raise ValueError(
                        f"Invalid face at line {line_number}"
                    )

                face_indices = []

                for part in parts[1:]:
                    vertex_index = int(part.split("/")[0])

                    if vertex_index > 0:
                        index = vertex_index - 1

                    elif vertex_index < 0:
                        index = len(vertices) + vertex_index

                    else:
                        raise ValueError(
                            f"Invalid vertex index at line {line_number}"
                        )

                    if index < 0 or index >= len(vertices):
                        raise ValueError(
                            f"Vertex index out of range at line {line_number}"
                        )

                    face_indices.append(index)

                # Convert polygon faces into triangles.
                for i in range(1, len(face_indices) - 1):

                    triangle = Triangle(
                        vertices[face_indices[0]],
                        vertices[face_indices[i]],
                        vertices[face_indices[i + 1]]
                    )

                    triangles.append(triangle)

    return triangles