"""Task 4: recursive reflection and refraction (mirrors and glass) with a maximum depth.

How a pixel's colour is built (Whitted-style ray tracing):

    colour = local * (1 - kr - kt)                       # Phong shading at the hit
           + kr * trace(reflected ray)                   # mirror part
           + kt * [ F * trace(reflected ray)             # glass: Fresnel-weighted
                  + (1 - F) * trace(refracted ray) ]     #        reflection + refraction

kr = material.reflectivity, kt = material.transparency, F = Schlick's Fresnel term.
Every secondary ray adds one to `depth`; once depth reaches `max_depth` only the
local Phong colour is returned, so the recursion always stops.
"""
import numpy as np

from .ray import Ray
from .lighting import compute_phong_lighting

DEFAULT_MAX_DEPTH = 5
# Secondary rays start this far off the surface so they do not re-hit it (surface acne).
SECONDARY_BIAS = 1e-4
DEFAULT_BACKGROUND = np.array([0.08, 0.09, 0.12])


def reflect(direction, normal):
    """Mirror `direction` about `normal`:  R = D - 2 (D . N) N."""
    return direction - 2.0 * np.dot(direction, normal) * normal


def refract(direction, normal, eta_ratio):
    """Bend a unit `direction` through a surface using Snell's law.

    `normal` must face against the incoming ray and `eta_ratio` = n1 / n2
    (index of the medium being left / index of the medium being entered).
    Returns the unit refracted direction, or None on total internal reflection.
    """
    cos_i = -np.dot(direction, normal)
    sin2_t = eta_ratio ** 2 * (1.0 - cos_i ** 2)
    if sin2_t > 1.0:
        return None  # total internal reflection: no transmitted ray
    cos_t = np.sqrt(1.0 - sin2_t)
    return eta_ratio * direction + (eta_ratio * cos_i - cos_t) * normal


def schlick(cos_i, n1, n2):
    """Schlick's approximation of the Fresnel reflectance (fraction of light reflected).

    `cos_i` is the cosine of the incoming angle. Going from a denser to a lighter
    medium (n1 > n2) the formula must use the transmitted angle instead.
    """
    if n1 == n2:
        return 0.0  # no change of medium, so no surface to reflect from
    cos = cos_i
    if n1 > n2:
        sin2_t = (n1 / n2) ** 2 * (1.0 - cos_i ** 2)
        if sin2_t > 1.0:
            return 1.0  # total internal reflection
        cos = np.sqrt(1.0 - sin2_t)
    r0 = ((n1 - n2) / (n1 + n2)) ** 2
    return r0 + (1.0 - r0) * (1.0 - cos) ** 5


def closest_hit(ray, objects):
    """Return the nearest HitRecord along the ray, or None."""

    # Use the BVH accelerator when one is provided.
    if callable(getattr(objects, "hit", None)):
        return objects.hit(ray)

    # Otherwise, use the original brute-force approach.
    nearest = None
    t_max = np.inf

    for obj in objects:
        hit = obj.hit(ray, t_max=t_max)

        if hit is not None:
            nearest = hit
            t_max = hit.t

    return nearest


def trace_ray(ray, objects, lights, depth=0, max_depth=DEFAULT_MAX_DEPTH,
              background=DEFAULT_BACKGROUND, **lighting_flags):
    """Return the RGB colour seen along `ray`, following mirror and glass bounces."""
    hit = closest_hit(ray, objects)
    if hit is None:
        return np.array(background, dtype=np.float64)

    material = hit.material
    local = compute_phong_lighting(
        hit_point=hit.point,
        normal=hit.normal,
        view_dir=-ray.direction,
        material=material,
        lights=lights,
        scene_objects=objects,
        **lighting_flags,
    )

    kr = getattr(material, "reflectivity", 0.0)
    kt = getattr(material, "transparency", 0.0)
    if depth >= max_depth or (kr <= 0.0 and kt <= 0.0):
        return local

    def follow(origin, direction):
        return trace_ray(Ray(origin, direction), objects, lights, depth + 1,
                         max_depth, background, **lighting_flags)

    d = ray.direction
    n = hit.normal  # always faces against the incoming ray
    reflected_colour = None

    def reflected():
        nonlocal reflected_colour
        if reflected_colour is None:  # trace the mirror ray at most once per hit
            r = reflect(d, n)
            reflected_colour = follow(hit.point + n * SECONDARY_BIAS, r / np.linalg.norm(r))
        return reflected_colour

    colour = max(0.0, 1.0 - kr - kt) * local

    if kr > 0.0:
        colour = colour + kr * reflected()

    if kt > 0.0:
        ior = material.refractive_index
        # Entering the object: air -> material. Leaving it: material -> air.
        n1, n2 = (1.0, ior) if hit.front_face else (ior, 1.0)
        t_dir = refract(d, n, n1 / n2)
        if t_dir is None:
            colour = colour + kt * reflected()  # total internal reflection
        else:
            fresnel = schlick(-np.dot(d, n), n1, n2)
            # The transmitted ray continues on the far side of the surface.
            transmitted = follow(hit.point - n * SECONDARY_BIAS, t_dir)
            colour = colour + kt * (fresnel * reflected() + (1.0 - fresnel) * transmitted)

    return np.clip(colour, 0.0, 1.0)
