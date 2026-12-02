import numpy as np
import matplotlib.pyplot as plt

from ray_tracer.ray import Ray
from ray_tracer.materials import Material, PointLight
from ray_tracer.lighting import compute_phong_lighting, is_in_shadow


# Lightweight test shapes so lighting tests run reliably on their own
class TestSphere:
    def __init__(self, center, radius, material):
        self.center = np.array(center, dtype=np.float64)
        self.radius = float(radius)
        self.material = material

    def intersect(self, ray):
        oc = ray.origin - self.center
        b = np.dot(oc, ray.direction)
        c = np.dot(oc, oc) - self.radius ** 2
        disc = b * b - c
        if disc < 0:
            return None
        t = -b - np.sqrt(disc)
        if t <= 1e-6:
            t = -b + np.sqrt(disc)
        if t <= 1e-6:
            return None
        point = ray.origin + t * ray.direction
        normal = (point - self.center) / self.radius
        return type("Hit", (), {"t": t, "point": point, "normal": normal, "material": self.material})()


class TestPlane:
    def __init__(self, point, normal, material):
        self.point = np.array(point, dtype=np.float64)
        self.normal = np.array(normal, dtype=np.float64) / np.linalg.norm(normal)
        self.material = material

    def intersect(self, ray):
        denom = np.dot(self.normal, ray.direction)
        if abs(denom) < 1e-6:
            return None
        t = np.dot(self.point - ray.origin, self.normal) / denom
        if t <= 1e-6:
            return None
        point = ray.origin + t * ray.direction
        return type("Hit", (), {"t": t, "point": point, "normal": self.normal, "material": self.material})()


def run_unit_tests():
    mat = Material(base_color=(1.0, 0.0, 0.0), ambient=0.2, diffuse=0.6, specular=0.5, shininess=32)
    hit_point = np.array([0.0, 0.0, 0.0])
    normal = np.array([0.0, 1.0, 0.0])
    view_dir = np.array([0.0, 1.0, 0.0])
    light = PointLight(position=[0.0, 5.0, 0.0], color=(1.0, 1.0, 1.0), intensity=1.0)

    # 1. Ambient only: 0.2 * (1, 0, 0) = (0.2, 0, 0)
    c_amb = compute_phong_lighting(
        hit_point, normal, view_dir, mat, [light], [],
        enable_ambient=True, enable_diffuse=False, enable_specular=False
    )
    assert np.allclose(c_amb, [0.2, 0.0, 0.0]), f"Ambient failed: {c_amb}"

    # 2. Diffuse only (light straight overhead -> N.L = 1.0): 0.6 * (1, 0, 0)
    c_diff = compute_phong_lighting(
        hit_point, normal, view_dir, mat, [light], [],
        enable_ambient=False, enable_diffuse=True, enable_specular=False
    )
    assert np.allclose(c_diff, [0.6, 0.0, 0.0]), f"Diffuse failed: {c_diff}"

    # 3. Specular only (R = V = (0, 1, 0) -> R.V = 1.0): 0.5 * (1, 1, 1)
    c_spec = compute_phong_lighting(
        hit_point, normal, view_dir, mat, [light], [],
        enable_ambient=False, enable_diffuse=False, enable_specular=True
    )
    assert np.allclose(c_spec, [0.5, 0.5, 0.5]), f"Specular failed: {c_spec}"

    # 4. Shadow occlusion test: blocker between hit_point (y=0) and light (y=5)
    blocker = TestSphere(center=[0.0, 2.5, 0.0], radius=0.5, material=mat)
    assert is_in_shadow(hit_point, normal, light.position, [blocker]) is True

    # 5. Blocker behind the light (y=8 > y=5) must NOT cast a shadow
    far_sphere = TestSphere(center=[0.0, 8.0, 0.0], radius=0.5, material=mat)
    assert is_in_shadow(hit_point, normal, light.position, [far_sphere]) is False

    # 6. Ray-origin bias test: ground plane itself at y=0 must NOT self-shadow
    ground = TestPlane(point=[0.0, 0.0, 0.0], normal=[0.0, 1.0, 0.0], material=mat)
    assert is_in_shadow(hit_point, normal, light.position, [ground]) is False

    print("All Phong lighting and shadow unit tests passed!")


def render_comparison_images(width=320, height=240):
    red_glossy = Material(base_color=(0.85, 0.15, 0.15), ambient=0.15, diffuse=0.7, specular=0.6, shininess=40)
    blue_matte = Material(base_color=(0.15, 0.45, 0.85), ambient=0.15, diffuse=0.8, specular=0.1, shininess=10)
    floor_mat = Material(base_color=(0.75, 0.75, 0.75), ambient=0.15, diffuse=0.75, specular=0.1, shininess=16)

    scene = [
        TestSphere(center=[-0.7, 0.0, -3.5], radius=0.7, material=red_glossy),
        TestSphere(center=[0.8, -0.2, -3.0], radius=0.5, material=blue_matte),
        TestPlane(point=[0.0, -0.7, 0.0], normal=[0.0, 1.0, 0.0], material=floor_mat),
    ]

    # Multiple light sources (key light + softer fill light)
    lights = [
        PointLight(position=[-2.5, 3.5, -1.5], color=(1.0, 0.98, 0.95), intensity=0.9),
        PointLight(position=[2.5, 2.0, -1.5], color=(0.7, 0.8, 1.0), intensity=0.45),
    ]

    modes = {
        "render_1_ambient.png": dict(enable_ambient=True, enable_diffuse=False, enable_specular=False, enable_shadows=False),
        "render_2_diffuse.png": dict(enable_ambient=False, enable_diffuse=True, enable_specular=False, enable_shadows=False),
        "render_3_specular.png": dict(enable_ambient=False, enable_diffuse=False, enable_specular=True, enable_shadows=False),
        "render_4_phong_no_shadows.png": dict(enable_ambient=True, enable_diffuse=True, enable_specular=True, enable_shadows=False),
        "render_5_phong_with_shadows.png": dict(enable_ambient=True, enable_diffuse=True, enable_specular=True, enable_shadows=True),
    }

    cam_origin = np.array([0.0, 0.3, 0.5])
    aspect = width / height

    for filename, flags in modes.items():
        image = np.zeros((height, width, 3), dtype=np.float64)
        for y in range(height):
            for x in range(width):
                u = ((x + 0.5) / width * 2.0 - 1.0) * aspect
                v = 1.0 - (y + 0.5) / height * 2.0
                direction = np.array([u, v, -1.5])
                direction /= np.linalg.norm(direction)
                ray = Ray(cam_origin, direction)

                closest_hit = None
                for obj in scene:
                    hit = obj.intersect(ray)
                    if hit is not None and (closest_hit is None or hit.t < closest_hit.t):
                        closest_hit = hit

                if closest_hit is not None:
                    image[y, x] = compute_phong_lighting(
                        hit_point=closest_hit.point,
                        normal=closest_hit.normal,
                        view_dir=-ray.direction,
                        material=closest_hit.material,
                        lights=lights,
                        scene_objects=scene,
                        **flags,
                    )
                else:
                    image[y, x] = (0.08, 0.09, 0.12)  # Dark background

        plt.imsave(filename, image)
        print(f"Saved {filename}")


if __name__ == "__main__":
    run_unit_tests()
    render_comparison_images() 