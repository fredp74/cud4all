"""Cud4All Performance Analytics - SVG report generator."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


RED = "#dc3636"
GREY = "#777777"
BG = "#191b1f"
PANEL = "#25282d"
TEXT = "#eeeeee"
MUTED = "#b0b3b8"
GRID = "#41444a"

ROOT = Path(__file__).resolve().parents[1]

OPERATIONS = {
    "add": "Addition",
    "multiply": "Multiplication",
    "chain": "Chained operations",
    "matmul": "Matrix multiplication",
}

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": GRID,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "legend.facecolor": PANEL,
    "legend.edgecolor": GRID,
    "svg.fonttype": "path",
})


def figure(title, subtitle):

    fig, ax = plt.subplots(figsize=(11, 6))

    fig.subplots_adjust(
        left=0.11, right=0.95,
        top=0.74, bottom=0.17,
    )

    fig.text(
        0.96, 0.94,
        "PERFORMANCE ANALYTICS",
        ha="right",
        color=MUTED,
        fontsize=10,
    )

    fig.text(
        0.06, 0.84,
        title,
        fontsize=19,
        fontweight="bold",
    )

    fig.text(
        0.06, 0.79,
        subtitle,
        color=MUTED,
        fontsize=10,
    )

    fig.text(
        0.5, 0.045,
        "Your GPU. Your Data. Your Freedom.",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    return fig, ax


def save(fig, path):

    fig.savefig(
        path,
        format="svg",
        facecolor=BG,
        metadata={"Date": None},
    )

    plt.close(fig)

    # Embed the original project logo.
    namespace = "http://www.w3.org/2000/svg"

    ET.register_namespace("", namespace)
    ET.register_namespace(
        "xlink",
        "http://www.w3.org/1999/xlink",
    )

    tree = ET.parse(path)
    root = tree.getroot()

    logo = ET.parse(
        ROOT / "assets" / "logo.svg"
    ).getroot()

    logo.set("x", "40")
    logo.set("y", "10")
    logo.set("width", "145")
    logo.set("height", "44")

    root.append(logo)

    tree.write(
        path,
        encoding="utf-8",
        xml_declaration=True,
    )

    # Remove trailing whitespace from generated SVG.
    clean = "\n".join(
        line.rstrip()
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
    )
    path.write_text(clean + "\n", encoding="utf-8")

    print(f"Generated: {path}")


def select(report, operation):

    return sorted(
        [
            row for row in report["results"]
            if row["operation"] == operation
        ],
        key=lambda row: row["size"],
    )


def speedup_chart(report, gpu, output):

    fig, ax = figure(
        "Vector operation speedup",
        gpu + " | End-to-end API performance",
    )

    styles = [
        ("add", "o", "--"),
        ("multiply", "s", ":"),
        ("chain", "D", "-"),
    ]

    for operation, marker, style in styles:

        rows = select(report, operation)

        ax.plot(
            [r["size"] for r in rows],
            [r["speedup"] for r in rows],
            color=RED,
            marker=marker,
            linestyle=style,
            linewidth=2,
            label=OPERATIONS[operation],
        )

    ax.axhline(
        1, color=MUTED,
        linestyle="--",
        label="CPU baseline",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Number of FP32 elements")
    ax.set_ylabel("Speedup (CPU / GPU)")
    ax.grid(alpha=0.4)
    ax.legend()

    save(fig, output)


def peak_chart(report, gpu, output):

    fig, ax = figure(
        "Peak API speedup",
        gpu + " | Higher is better",
    )

    values = [
        max(r["speedup"] for r in select(report, op))
        for op in OPERATIONS
    ]

    bars = ax.bar(
        list(OPERATIONS.values()),
        values,
        color=[
            RED if v > 1 else GREY
            for v in values
        ],
        width=0.58,
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.2f}x" for v in values],
        padding=6,
        color=TEXT,
        fontweight="bold",
    )

    ax.axhline(1, color=MUTED, linestyle="--")
    ax.set_ylabel("Peak speedup")
    ax.set_ylim(0, max(1.0, max(values)) * 1.25)
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)

    save(fig, output)


def heatmap_chart(report, gpu, output):

    fig, ax = figure(
        "Adaptive compute performance map",
        gpu + " | Measured backend winners",
    )

    operations = ["add", "multiply", "chain"]

    rows = [
        select(report, op)
        for op in operations
    ]

    sizes = [r["size"] for r in rows[0]]

    values = np.array([
        [r["speedup"] for r in group]
        for group in rows
    ]).T

    ax.imshow(
        (values > 1).astype(int),
        cmap=ListedColormap([GREY, RED]),
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(operations)),
        ["ADD", "MULTIPLY", "CHAIN"],
    )

    ax.set_yticks(
        range(len(sizes)),
        [f"{size:,}" for size in sizes],
    )

    for i in range(len(sizes)):
        for j in range(len(operations)):

            value = values[i, j]
            winner = "GPU" if value > 1 else "CPU"

            ax.text(
                j, i,
                f"{value:.2f}x | {winner}",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )

    ax.set_ylabel("Number of elements")

    save(fig, output)


def gemm_chart(report, gpu, output):

    fig, ax = figure(
        "Matrix multiplication",
        gpu + " | Lower execution time is better",
    )

    rows = select(report, "matmul")

    x = np.arange(len(rows))
    width = 0.36

    ax.bar(
        x - width / 2,
        [r["cpu"]["total_ms"] for r in rows],
        width,
        color=GREY,
        label="CPU / NumPy",
    )

    ax.bar(
        x + width / 2,
        [r["opencl"]["total_ms"] for r in rows],
        width,
        color=RED,
        label="GPU / OpenCL",
    )

    ax.set_xticks(
        x, [str(r["size"]) for r in rows]
    )

    ax.set_xlabel("Square matrix dimension")
    ax.set_ylabel("End-to-end time (ms)")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.4)
    ax.legend()

    save(fig, output)


def transfer_chart(report, gpu, output):

    fig, ax = figure(
        "GPU execution breakdown",
        gpu + " | Largest tested size per operation",
    )

    rows = [
        select(report, op)[-1]
        for op in OPERATIONS
    ]

    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))

    for key, label, color in [
        ("upload_ms", "Upload", GREY),
        ("compute_ms", "Compute", RED),
        ("download_ms", "Download", "#b0b3b8"),
    ]:

        values = np.array([
            r["opencl"][key] for r in rows
        ])

        ax.bar(
            x, values,
            bottom=bottom,
            color=color,
            label=label,
            width=0.58,
        )

        bottom += values

    ax.set_xticks(
        x, list(OPERATIONS.values())
    )

    ax.set_ylabel("Time (ms)")
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend()

    fig.text(
        0.5, 0.095,
        "Sum of phase medians; may differ from median total.",
        ha="center",
        fontsize=9,
        color=MUTED,
    )

    save(fig, output)


def markdown_report(report, gpu, slug, directory):

    results = report["results"]

    peak = max(
        results,
        key=lambda r: r["speedup"],
    )

    passed = sum(
        r["cpu"]["status"] == "PASS"
        and r["opencl"]["status"] == "PASS"
        for r in results
    )

    timed = len(results) * report["repeats"] * 2

    lines = [
        "# Cud4All Performance Analytics",
        "",
        f"## {gpu}",
        "",
        "**Your GPU. Your Data. Your Freedom.**",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Peak API speedup | {peak['speedup']:.2f}x |",
        f"| Validated configurations | {passed}/{len(results)} |",
        f"| Timed executions | {timed} |",
        f"| Precision | {report['dtype']} |",
        f"| Python | {report['python']} |",
        f"| NumPy | {report['numpy']} |",
        f"| Cud4All package | {report['cud4all']} |",
        f"| Repetitions | {report['repeats']} |",
        "",
    ]

    for name, title in [
        ("peak", "Peak API speedup"),
        ("speedup", "Vector operation speedup"),
        ("heatmap", "Adaptive compute performance map"),
        ("gemm", "Matrix multiplication"),
        ("transfers", "GPU execution breakdown"),
    ]:

        lines.extend([
            f"## {title}",
            "",
            f"![{title}](charts/{slug}-{name}.svg)",
            "",
        ])

    lines.extend([
        "## Detailed results",
        "",
        "| Operation | Size | CPU ms | GPU ms | Speedup | Winner |",
        "|---|---:|---:|---:|---:|---|",
    ])

    for row in results:

        lines.append(
            f"| {row['operation']} "
            f"| {row['size']:,} "
            f"| {row['cpu']['total_ms']:.3f} "
            f"| {row['opencl']['total_ms']:.3f} "
            f"| {row['speedup']:.2f}x "
            f"| {row['winner']} |"
        )

    lines.extend([
        "",
        "## Methodology and limitations",
        "",
        "- Median wall-clock measurements.",
        "- Backend initialization and compilation excluded.",
        "- API allocations and explicit transfers included.",
        "- Numerical validation performed after timing.",
        "- Backend winners are observations, not universal thresholds.",
        "- CPU baseline is the current Cud4All NumPy backend.",
        "- Transfer charts sum independent phase medians.",
        "- Results depend on hardware, drivers and system load.",
        "",
        "## Raw benchmark data",
        "",
        f"[JSON results](../../benchmarks/results/{slug}-api-compute.json)",
        "",
        "Generated by Cud4All Performance Analytics.",
        "",
    ])

    path = directory / f"{slug}-api-performance.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Generated: {path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("input", type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--slug", required=True)

    args = parser.parse_args()

    report = json.loads(
        args.input.read_text(encoding="utf-8")
    )

    directory = ROOT / "docs" / "performance"
    charts = directory / "charts"

    charts.mkdir(parents=True, exist_ok=True)

    for name, function in [
        ("peak", peak_chart),
        ("speedup", speedup_chart),
        ("heatmap", heatmap_chart),
        ("gemm", gemm_chart),
        ("transfers", transfer_chart),
    ]:

        function(
            report,
            args.gpu,
            charts / f"{args.slug}-{name}.svg",
        )

    markdown_report(
        report, args.gpu, args.slug, directory
    )

    print("\nCud4All Performance Analytics: SUCCESS")


if __name__ == "__main__":
    main()