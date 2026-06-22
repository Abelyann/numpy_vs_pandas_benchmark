"""
Benchmark: Python vs NumPy vs Pandas on the NYC Yellow Taxi dataset.
This script compares the execution time required to sum the 'fare_amount' column.

The benchmark is repeated seven times and the average execution time is reported. 
A bar chart is also generated.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statistics
import time

DATA_PATH = "yellow_tripdata_2026-04.parquet"
REPEATS = 7

def benchmark(func, repeats=REPEATS):
    """
    Run a function multiple times and return the mean_time and standard_deviation
    """
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        end = time.perf_counter()
        times.append(end - start)
    return statistics.mean(times), statistics.stdev(times)

def load_data(path):
    """
    Load the taxi dataset.
    """
    df = pd.read_parquet(path)
    print(f"Rows loaded: {len(df):,}")
    return df

def prepare_data(df):
    """
    Prepare equivalent data structures for benchmarking.
    """
    fare_series = df["fare_amount"].dropna()
    fare_array = fare_series.to_numpy()
    fare_list = fare_array.tolist()
    return fare_series, fare_array, fare_list

def create_sum_functions(fare_series, fare_array, fare_list):
    """
    Create the benchmark functions.
    """
    def python_loop_sum():
        total = 0.0
        for x in fare_list:
            total += x
        return total

    def numpy_sum():
        return np.sum(fare_array)

    def pandas_sum():
        return fare_series.sum()
    return python_loop_sum, numpy_sum, pandas_sum

def run_numeric_benchmarks(python_loop_sum, numpy_sum, pandas_sum):
    """
    Benchmark of the three summation methods.
    """
    print("\nSumming fare_amount:")

    results = {}
    std_devs = {}

    methods = [
        ("Python loop", python_loop_sum),
        ("NumPy", numpy_sum),
        ("Pandas", pandas_sum)]

    for name, func in methods:
        mean_time, std = benchmark(func)
        results[name] = mean_time
        std_devs[name] = std

        print(
            f"{name:12s}: "
            f"{mean_time:.6f}s "
            f"(±{std:.6f}s)"
        )
    return results, std_devs

def benchmark_categorical_column(df):
    """
    Demonstrate a task that is suited to Pandas.
    """
    if "payment_type" not in df.columns:
        return
    pay_series = df["payment_type"].astype("string")

    def pandas_value_counts():
        return pay_series.value_counts()

    mean_time, std = benchmark(pandas_value_counts)

    print("\nCategorical operation (payment_type):")
    print(
        f"Pandas value_counts(): "
        f"{mean_time:.6f}s "
        f"(±{std:.6f}s)"
    )
    print("NumPy has no direct equivalent for this operation.")

def plot_results(results, value_count):
    """
    Create and save a benchmark plot.
    """
    methods = list(results.keys())
    mean_times = list(results.values())

    colors = ["#808080", "#1f77b4", "#ff7f0e"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(methods, mean_times, color=colors, width=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Average execution time (seconds, log scale)")
    ax.set_title(f"Time to sum fare_amount ({value_count:,} values)")
    for bar, value in zip(bars, mean_times):
        ax.text(bar.get_x() + bar.get_width() / 2, value * 1.15,
                f"{value:.4f} s", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.4)
    fig.tight_layout()

    output_file = "fig_speed.png"

    fig.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight")
    print(f"\nFigure saved as: {output_file}")
    plt.show()

def main():
    """
    Run the complete benchmark workflow.
    """
    df = load_data(DATA_PATH)

    fare_series, fare_array, fare_list = prepare_data(df)

    python_loop_sum, numpy_sum, pandas_sum = create_sum_functions(
        fare_series,
        fare_array,
        fare_list)

    results, std_devs = run_numeric_benchmarks(
        python_loop_sum,
        numpy_sum,
        pandas_sum)

    benchmark_categorical_column(df)

    plot_results(results, len(fare_array))

if __name__ == "__main__":
    main()