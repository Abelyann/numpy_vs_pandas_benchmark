"""
Memory comparison: NumPy vs Pandas and object vs category.

This script measures and compares memory usage of different data representations
of the NYC Yellow Taxi dataset.

A grouped bar chart visualises the results.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PATH = "yellow_tripdata_2026-04.parquet"

def to_mb(num_bytes):
    """
    Convert bytes to megabytes (MB), rounded to 2 decimal places.
    """
    return round(num_bytes / (1024 * 1024), 2)

def load_data(path):
    """
    Load the taxi dataset.
    """
    df = pd.read_parquet(path)
    print("Rows loaded:", len(df))
    return df

def prepare_numeric_column(df):
    """
    Prepare numeric column in different formats.
    """
    fare_series = df["fare_amount"].dropna()
    fare_array = fare_series.to_numpy()

    series_mb = to_mb(fare_series.memory_usage(deep=True))
    array_mb = to_mb(fare_array.nbytes)

    print("\nNumeric column (fare_amount):")
    print(f"NumPy array: {array_mb} MB")
    print(f"Pandas Series: {series_mb} MB")

    return array_mb, series_mb

def prepare_text_column(df):
    """
    Prepare text column in different formats.
    """
    payment_object = df["payment_type"].astype("object")
    payment_category = df["payment_type"].astype("category")

    object_mb = to_mb(payment_object.memory_usage(deep=True))
    category_mb = to_mb(payment_category.memory_usage(deep=True))

    print("\nText column (payment_type):")
    print(f"object dtype: {object_mb} MB")
    print(f"category dtype: {category_mb} MB")

    return object_mb, category_mb

def plot_memory_comparison(array_mb, series_mb, object_mb, category_mb, n_rows):
    """
    Plot memory usage comparison.
    """
    groups = ["fare_amount\n(numeric)", "payment_type\n(text)"]

    first_bars = [array_mb, object_mb]
    second_bars = [series_mb, category_mb]

    x = np.arange(len(groups))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.5, 3.8))

    b1 = ax.bar(x - width / 2, first_bars, width, label="NumPy array / object dtype", color="#1f77b4")

    b2 = ax.bar( x + width / 2, second_bars, width, label="Pandas Series / category dtype", color="#ff7f0e")

    ax.set_ylabel("Memory usage (MB)")
    ax.set_title("Memory footprint of different data representations")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.legend(fontsize=8)

    for bars in (b1, b2):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 1.5, f"{height:.2f}", ha="center", va="bottom", fontsize=8)

    ax.grid(axis="y", linestyle=":", alpha=0.4)
    output_file = "fig_memory.png"
    fig.savefig(output_file)
    print(f"\nFigure saved as: {output_file}")
    plt.show()

def main():
    """
    Full memory comparison workflow.
    """
    df = load_data(DATA_PATH)

    array_mb, series_mb = prepare_numeric_column(df)

    object_mb, category_mb = prepare_text_column(df)

    plot_memory_comparison(
        array_mb,
        series_mb,
        object_mb,
        category_mb,
        len(df),
    )

if __name__ == "__main__":
    main()