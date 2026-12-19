import numpy as np
from ray_tracer.ray import Ray

# Small offset along the surface normal to prevent self-intersection (shadow acne)
SHADOW_BIAS = 1e-4


def _normalize(vec):
    """Return a unit-length copy of a 3D vector."""
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def is_in_shadow(hit_point, normal, light_position, scene_objects, bias=SHADOW_BIAS):
    """
    Cast a shadow ray from hit_point toward light_position.
    Returns True if any object blocks the light.
    """

    shadow_origin = hit_point + normal * bias

    to_light = light_position - shadow_origin
    light_distance = np.linalg.norm(to_light)

    if light_distance <= 0:
        return False

    shadow_dir = to_light / light_distance
    shadow_ray = Ray(shadow_origin, shadow_dir)

    # Use the BVH accelerator if available.
    if callable(getattr(scene_objects, "any_hit", None)):
        return scene_objects.any_hit(
            shadow_ray,
            t_max=light_distance
        )

    # Otherwise, use the original brute-force approach.
    for obj in scene_objects:
        if obj.hit(shadow_ray, t_max=light_distance) is not None:
            return True

    return False

def compute_phong_lighting(
    hit_point,
    normal,
    view_dir,
    material,
    lights,
    scene_objects,
    ambient_light=(1.0, 1.0, 1.0),
    enable_shadows=True,
    enable_ambient=True,
    enable_diffuse=True,
    enable_specular=True,
):
    """
    Compute the final RGB color [0.0, 1.0] at a surface hit point using
    the Phong reflection model across multiple light sources.
    """
    N = _normalize(np.array(normal, dtype=np.float64))
    V = _normalize(np.array(view_dir, dtype=np.float64))
    ambient_rgb = np.array(ambient_light, dtype=np.float64)

    total_color = np.zeros(3, dtype=np.float64)

    # 1. Ambient component (independent of individual light visibility)
    if enable_ambient:
        total_color += material.ambient * (material.base_color * ambient_rgb)

    # 2. Accumulate Diffuse + Specular contributions from every light source
    for light in lights:
        if enable_shadows and is_in_shadow(hit_point, N, light.position, scene_objects):
            continue

        L = _normalize(light.position - hit_point)
        light_radiance = light.color * light.intensity

        # Diffuse (Lambertian) term
        n_dot_l = max(0.0, float(np.dot(N, L)))
        if enable_diffuse and n_dot_l > 0.0:
            total_color += material.diffuse * n_dot_l * (material.base_color * light_radiance)

        # Specular (Phong) term — only when surface faces the light
        if enable_specular and n_dot_l > 0.0:
            R = 2.0 * n_dot_l * N - L
            r_dot_v = max(0.0, float(np.dot(R, V)))
            spec_factor = r_dot_v ** material.shininess
            total_color += material.specular * spec_factor * light_radiance

    # Clamp final RGB channels to valid [0.0, 1.0] display range
    return np.clip(total_color, 0.0, 1.0) 