import numpy as np


class Material:
    """Stores surface appearance and optical properties for shading and secondary rays."""

    def __init__(
        self,
        base_color=(1.0, 1.0, 1.0),
        ambient=0.1,
        diffuse=0.7,
        specular=0.2,
        shininess=32.0,
        reflectivity=0.0,
        transparency=0.0,
        refractive_index=1.0,
    ):
        # Convert color to a float64 NumPy array in [0.0, 1.0]
        self.base_color = np.array(base_color, dtype=np.float64)

        # Phong shading strengths (Member 4)
        self.ambient = float(ambient)
        self.diffuse = float(diffuse)
        self.specular = float(specular)
        self.shininess = float(shininess)

        # Secondary ray fields coordinated with Member 5
        self.reflectivity = float(reflectivity)
        self.transparency = float(transparency)
        self.refractive_index = float(refractive_index)


class PointLight:
    """Represents a point light source in 3D world space."""

    def __init__(self, position, color=(1.0, 1.0, 1.0), intensity=1.0):
        self.position = np.array(position, dtype=np.float64)
        self.color = np.array(color, dtype=np.float64)
        self.intensity = float(intensity)