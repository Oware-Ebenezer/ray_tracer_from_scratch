import csv
import matplotlib.pyplot as plt


CSV_FILE = "benchmark_results.csv"


def load_results():
    """Load benchmark measurements from the CSV file."""

    with open(CSV_FILE, "r", newline="") as file:
        rows = list(csv.DictReader(file))

    runs = [
        row for row in rows
        if row["run"].isdigit()
    ]

    average = next(
        row for row in rows
        if row["run"] == "AVERAGE"
    )

    return runs, average


def plot_execution_time(average):
    """Compare average execution times."""

    methods = ["Brute Force", "BVH"]

    times = [
        float(average["brute_force_seconds"]),
        float(average["bvh_seconds"])
    ]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(methods, times)

    plt.title("Average Execution Time Comparison")
    plt.ylabel("Execution Time (seconds)")
    plt.xlabel("Intersection Method")

    for bar, value in zip(bars, times):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}s",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig("bvh_execution_time.png", dpi=300)
    plt.close()


def plot_primitive_tests(average):
    """Compare primitive intersection tests."""

    methods = ["Brute Force", "BVH"]

    tests = [
        int(average["brute_force_primitive_tests"]),
        int(average["bvh_primitive_tests"])
    ]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(methods, tests)

    plt.title("Primitive Intersection Tests Comparison")
    plt.ylabel("Number of Intersection Tests")
    plt.xlabel("Intersection Method")

    for bar, value in zip(bars, tests):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig("bvh_primitive_tests.png", dpi=300)
    plt.close()


def plot_speedup(runs):
    """Show speed-up across the five benchmark runs."""

    run_numbers = [
        int(row["run"]) for row in runs
    ]

    speedups = [
        float(row["speedup"]) for row in runs
    ]

    plt.figure(figsize=(8, 5))
    plt.plot(
        run_numbers,
        speedups,
        marker="o"
    )

    plt.title("BVH Speed-up Across Five Benchmark Runs")
    plt.xlabel("Benchmark Run")
    plt.ylabel("Speed-up (times)")
    plt.xticks(run_numbers)
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("bvh_speedup.png", dpi=300)
    plt.close()


def main():

    runs, average = load_results()

    plot_execution_time(average)
    plot_primitive_tests(average)
    plot_speedup(runs)

    print("Performance charts generated successfully:")
    print("1. bvh_execution_time.png")
    print("2. bvh_primitive_tests.png")
    print("3. bvh_speedup.png")


if __name__ == "__main__":
    main()