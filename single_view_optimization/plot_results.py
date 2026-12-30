"""Plot the measured end-to-end tradeoff for all completed views."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("field_results", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.field_results.read_text())
    implementations = ("original", "optimized", "optimized-sdpa")
    titles = ("Original FP32", "Optimized FP32", "Optimized + SDPA")
    colors = ("#62788c", "#147d74", "#d2693c")
    views = sorted({(row["scene"], row["view"]) for row in rows})
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), layout="constrained")
    settings = (
        ("frame_ms", "Median frame time (ms)", "log"),
        ("peak_mib", "Peak allocation (MiB)", "linear"),
    )
    for axis, (key, ylabel, scale) in zip(axes, settings):
        for i, (implementation, title, color) in enumerate(zip(implementations, titles, colors)):
            values = {(r["scene"], r["view"]): r[key] for r in rows if r["implementation"] == implementation}
            axis.bar(np.arange(len(views)) + (i - 1) * 0.24,
                     [values.get(view, np.nan) for view in views],
                     width=0.22, color=color, label=title)
        axis.set_ylabel(ylabel)
        axis.set_yscale(scale)
        axis.set_xticks(np.arange(len(views)), [f"{name} ({view})" for name, view in views])
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#d6dee7", alpha=0.7)
        axis.set_axisbelow(True)
    axes[0].legend(frameon=False, ncols=3)
    figure.suptitle("Single-view occupancy prediction")
    figure.savefig(args.figure, dpi=170)


if __name__ == "__main__":
    main()
