import csv
import time
import statistics
import numpy as np

from ray_tracer.acceleration.scene_accelerator import SceneAccelerator
from ray_tracer.geometry.sphere import Sphere
from ray_tracer.ray import Ray
from ray_tracer.materials import Material


# Benchmark configuration
SPHERE_COUNT = 600
RAY_COUNT = 1000
REPETITIONS = 5
RANDOM_SEED = 42

CSV_FILE = "benchmark_results.csv"


def create_scene():
    """Create a scene containing 600 spheres."""

    material = Material(base_color=(0.8, 0.3, 0.2))
    objects = []

    for x in range(10):
        for y in range(10):
            for z in range(6):

                center = (
                    (x - 4.5) * 3.0,
                    (y - 4.5) * 3.0,
                    -5.0 - z * 4.0
                )

                objects.append(
                    Sphere(
                        center=center,
                        radius=0.9,
                        material=material
                    )
                )

    return objects


def create_rays(objects):
    """Generate deterministic rays."""

    rng = np.random.default_rng(RANDOM_SEED)

    rays = []
    origin = np.array([0.0, 0.0, 15.0])

    for _ in range(RAY_COUNT):

        target_object = objects[rng.integers(0, len(objects))]
        target = target_object.center.copy()

        target += rng.uniform(-1.5, 1.5, size=3)

        direction = target - origin
        direction /= np.linalg.norm(direction)

        rays.append(Ray(origin.copy(), direction))

    return rays


def brute_force_hit(ray, objects, stats):
    """Find the nearest intersection using brute force."""

    nearest = None
    t_max = np.inf

    for obj in objects:

        stats["primitive_tests"] += 1

        result = obj.hit(ray, t_max=t_max)

        if result is not None:
            nearest = result
            t_max = result.t

    return nearest


def benchmark_brute_force(objects, rays):
    """Measure brute-force intersection performance."""

    stats = {"primitive_tests": 0}
    results = []

    start = time.perf_counter()

    for ray in rays:
        results.append(brute_force_hit(ray, objects, stats))

    elapsed = time.perf_counter() - start

    return results, elapsed, stats


def benchmark_bvh(scene, rays):
    """Measure BVH intersection performance."""

    stats = {
        "box_tests": 0,
        "primitive_tests": 0
    }

    results = []

    start = time.perf_counter()

    for ray in rays:
        results.append(scene.hit(ray, stats=stats))

    elapsed = time.perf_counter() - start

    return results, elapsed, stats


def verify_results(brute_results, bvh_results):
    """Verify that both methods produce equivalent intersections."""

    for index, (brute, accelerated) in enumerate(
        zip(brute_results, bvh_results)
    ):

        if brute is None and accelerated is None:
            continue

        if brute is None or accelerated is None:
            raise AssertionError(
                f"Hit/miss mismatch at ray {index}."
            )

        if not np.isclose(
            brute.t,
            accelerated.t,
            rtol=1e-7,
            atol=1e-7
        ):
            raise AssertionError(
                f"Intersection mismatch at ray {index}."
            )


def save_results(rows):
    """Save individual benchmark runs and summary to CSV."""

    fieldnames = [
        "run",
        "brute_force_seconds",
        "bvh_seconds",
        "speedup",
        "brute_force_primitive_tests",
        "bvh_primitive_tests",
        "bvh_box_tests"
    ]

    with open(CSV_FILE, "w", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():

    print("Creating benchmark scene...")

    objects = create_scene()
    rays = create_rays(objects)

    print(f"Objects: {len(objects)}")
    print(f"Rays: {len(rays)}")

    print("\nBuilding BVH...")

    build_start = time.perf_counter()
    scene = SceneAccelerator(objects)
    build_time = time.perf_counter() - build_start

    print(f"BVH construction time: {build_time:.6f} seconds")

    # Warm-up runs: excluded from recorded measurements.
    print("\nPerforming warm-up...")

    brute_warmup, _, _ = benchmark_brute_force(objects, rays)
    bvh_warmup, _, _ = benchmark_bvh(scene, rays)

    verify_results(brute_warmup, bvh_warmup)

    rows = []

    brute_times = []
    bvh_times = []

    brute_tests = 0
    bvh_tests = 0
    box_tests = 0

    print("\nStarting benchmark repetitions...")

    for run in range(1, REPETITIONS + 1):

        print(f"\nRun {run}/{REPETITIONS}")

        # Alternate execution order to reduce ordering bias.
        if run % 2 == 1:

            brute_results, brute_time, brute_stats = (
                benchmark_brute_force(objects, rays)
            )

            bvh_results, bvh_time, bvh_stats = (
                benchmark_bvh(scene, rays)
            )

        else:

            bvh_results, bvh_time, bvh_stats = (
                benchmark_bvh(scene, rays)
            )

            brute_results, brute_time, brute_stats = (
                benchmark_brute_force(objects, rays)
            )

        verify_results(brute_results, bvh_results)

        speedup = brute_time / bvh_time

        brute_times.append(brute_time)
        bvh_times.append(bvh_time)

        brute_tests = brute_stats["primitive_tests"]
        bvh_tests = bvh_stats["primitive_tests"]
        box_tests = bvh_stats["box_tests"]

        rows.append({
            "run": run,
            "brute_force_seconds": brute_time,
            "bvh_seconds": bvh_time,
            "speedup": speedup,
            "brute_force_primitive_tests": brute_tests,
            "bvh_primitive_tests": bvh_tests,
            "bvh_box_tests": box_tests
        })

        print(f"Brute force: {brute_time:.6f} seconds")
        print(f"BVH:         {bvh_time:.6f} seconds")
        print(f"Speed-up:    {speedup:.2f}x")

    # Calculate summary statistics.
    average_brute = statistics.mean(brute_times)
    average_bvh = statistics.mean(bvh_times)

    median_brute = statistics.median(brute_times)
    median_bvh = statistics.median(bvh_times)

    average_speedup = statistics.mean(
        [a / b for a, b in zip(brute_times, bvh_times)]
    )

    reduction = (
        (brute_tests - bvh_tests) / brute_tests
    ) * 100

    # Add a summary row to the CSV.
    rows.append({
        "run": "AVERAGE",
        "brute_force_seconds": average_brute,
        "bvh_seconds": average_bvh,
        "speedup": average_speedup,
        "brute_force_primitive_tests": brute_tests,
        "bvh_primitive_tests": bvh_tests,
        "bvh_box_tests": box_tests
    })

    save_results(rows)

    print("\n" + "=" * 55)
    print("BVH PERFORMANCE EVALUATION SUMMARY")
    print("=" * 55)

    print(f"Objects: {len(objects)}")
    print(f"Rays: {len(rays)}")
    print(f"Repetitions: {REPETITIONS}")

    print("\nBVH Construction")
    print(f"Build time: {build_time:.6f} seconds")

    print("\nAverage Execution Time")
    print(f"Brute force: {average_brute:.6f} seconds")
    print(f"BVH:         {average_bvh:.6f} seconds")

    print("\nMedian Execution Time")
    print(f"Brute force: {median_brute:.6f} seconds")
    print(f"BVH:         {median_bvh:.6f} seconds")

    print(f"\nAverage speed-up: {average_speedup:.2f}x")

    print("\nPrimitive Intersection Tests (per run)")
    print(f"Brute force: {brute_tests:,}")
    print(f"BVH:         {bvh_tests:,}")
    print(f"Reduction:   {reduction:.2f}%")

    print(f"\nBVH bounding-box tests: {box_tests:,}")

    print("\nCorrectness verification: PASSED")
    print(f"Results saved to: {CSV_FILE}")

    print("=" * 55)


if __name__ == "__main__":
    main()