"""Cud4All Comparative Analytics."""

import json
from pathlib import Path

import numpy as np

from generate_report import (
    ROOT, RED, GREY, TEXT, MUTED,
    OPERATIONS, figure, save, select,
)

from matplotlib.colors import ListedColormap


RESULTS = ROOT / "benchmarks" / "results"
OUTPUT = ROOT / "docs" / "performance"
CHARTS = OUTPUT / "charts"

DEVICES = [
    ("Radeon 680M", "680m", GREY),
    ("Radeon RX 7600", "rx7600", RED),
]


def load_reports():

    reports = {}

    for name, slug, color in DEVICES:

        path = RESULTS / f"{slug}-api-compute.json"

        reports[slug] = json.loads(
            path.read_text(encoding="utf-8")
        )

    reference = reports["680m"]

    for slug, report in reports.items():

        for key in ("repeats", "seed", "dtype", "cud4all"):
            if report[key] != reference[key]:
                raise ValueError(f"Incompatible {key}: {slug}")

        for operation in OPERATIONS:

            rows = select(report, operation)
            expected = select(reference, operation)

            if not rows:
                raise ValueError(f"Missing operation: {operation}")

            if [r["size"] for r in rows] != [
                r["size"] for r in expected
            ]:
                raise ValueError(f"Incompatible sizes: {operation}")

            for row in rows:
                for backend in ("cpu", "opencl"):
                    if row[backend]["status"] != "PASS":
                        raise ValueError("Numerical validation failed")

    return reports


def peak_chart(reports):

    fig, ax = figure(
        "Cross-architecture peak speedup",
        "RDNA 2 vs RDNA 3 | Relative to each system's CPU",
    )

    x = np.arange(len(OPERATIONS))
    width = 0.35

    for i, (name, slug, color) in enumerate(DEVICES):

        values = [
            max(r["speedup"] for r in select(reports[slug], op))
            for op in OPERATIONS
        ]

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            color=color,
            label=name,
        )

        ax.bar_label(
            bars,
            labels=[f"{v:.2f}x" for v in values],
            padding=4,
            color=TEXT,
        )

    ax.axhline(1, color=MUTED, linestyle="--")
    ax.set_xticks(x, list(OPERATIONS.values()))
    ax.set_ylabel("End-to-end speedup")
    ax.set_ylim(bottom=0)
    ax.margins(y=0.20)
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend()

    save(fig, CHARTS / "rdna-peak-comparison.svg")


def vector_chart(reports):

    fig, ax = figure(
        "Vector operation scaling",
        "RDNA 2 vs RDNA 3 | End-to-end speedup",
    )

    for name, slug, color in DEVICES:

        for operation, marker, style in [
            ("add", "o", "--"),
            ("multiply", "s", ":"),
        ]:

            rows = select(reports[slug], operation)

            ax.plot(
                [r["size"] for r in rows],
                [r["speedup"] for r in rows],
                color=color,
                marker=marker,
                linestyle=style,
                linewidth=2,
                label=f"{name} / {operation}",
            )

    ax.axhline(1, color=MUTED, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Number of FP32 elements")
    ax.set_ylabel("End-to-end speedup")
    ax.grid(alpha=0.4)
    ax.legend(fontsize=9)

    save(fig, CHARTS / "rdna-vector-comparison.svg")


def chain_chart(reports):

    fig, ax = figure(
        "Chained operation scaling",
        "RDNA 2 vs RDNA 3 | 20 operations per element",
    )

    for name, slug, color in DEVICES:

        rows = select(reports[slug], "chain")

        ax.plot(
            [r["size"] for r in rows],
            [r["speedup"] for r in rows],
            color=color,
            marker="o",
            linewidth=2.5,
            label=name,
        )

        for row in rows[-3:]:

            ax.annotate(
                f"{row['speedup']:.2f}x",
                (row["size"], row["speedup"]),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=TEXT,
            )

    ax.axhline(
        1,
        color=MUTED,
        linestyle="--",
        label="CPU baseline",
    )

    ax.set_xscale("log")
    ax.set_xlabel("Number of FP32 elements")
    ax.set_ylabel("End-to-end speedup")
    ax.margins(x=0.08, y=0.15)
    ax.grid(alpha=0.4)
    ax.legend()

    save(fig, CHARTS / "rdna-chain-comparison.svg")


def heatmap_chart(reports):

    fig, ax = figure(
        "Cross-architecture backend selection",
        "Measured winners | Not universal selection rules",
    )

    operations = ["add", "multiply", "chain"]

    sizes = [
        r["size"]
        for r in select(reports["680m"], "add")
    ]

    columns = []
    labels = []

    for name, slug, color in DEVICES:

        for operation in operations:

            columns.append([
                r["speedup"]
                for r in select(reports[slug], operation)
            ])

            labels.append(f"{slug.upper()}\n{operation.upper()}")

    values = np.array(columns).T

    ax.imshow(
        (values > 1).astype(int),
        cmap=ListedColormap([GREY, RED]),
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(
        range(len(sizes)),
        [f"{size:,}" for size in sizes],
    )

    for i in range(len(sizes)):
        for j in range(len(labels)):

            value = values[i, j]
            winner = "GPU" if value > 1 else "CPU"

            ax.text(
                j, i,
                f"{value:.2f}x\n{winner}",
                ha="center",
                va="center",
                color="white",
                fontsize=10,
                fontweight="bold",
            )

    ax.axvline(2.5, color="white", linewidth=2)
    ax.set_ylabel("Number of elements")

    save(fig, CHARTS / "rdna-backend-heatmap.svg")


def transfer_chart(reports):

    fig, ax = figure(
        "Cross-architecture execution breakdown",
        "Largest tested workload per operation",
    )

    rows = []
    labels = []

    for operation in OPERATIONS:

        for name, slug, color in DEVICES:

            rows.append(
                select(reports[slug], operation)[-1]
            )

            labels.append(
                f"{operation.upper()}\n{slug.upper()}"
            )

    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))

    for key, label, color in [
        ("upload_ms", "Upload", GREY),
        ("compute_ms", "Compute", RED),
        ("download_ms", "Download", "#b0b3b8"),
    ]:

        values = np.array([
            row["opencl"][key]
            for row in rows
        ])

        ax.bar(
            x, values,
            bottom=bottom,
            color=color,
            label=label,
            width=0.7,
        )

        bottom += values

    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Time (ms)")
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend()

    fig.text(
        0.5, 0.095,
        "Sum of independent phase medians; may differ from median total.",
        ha="center",
        fontsize=9,
        color=MUTED,
    )

    save(fig, CHARTS / "rdna-transfer-comparison.svg")


def gemm_chart(reports):

    fig, ax = figure(
        "Matrix multiplication comparison",
        "Absolute API execution time | Lower is better",
    )

    for name, slug, color in DEVICES:

        rows = select(reports[slug], "matmul")

        for backend, marker, style in [
            ("cpu", "s", "--"),
            ("opencl", "o", "-"),
        ]:

            ax.plot(
                [r["size"] for r in rows],
                [r[backend]["total_ms"] for r in rows],
                color=color,
                marker=marker,
                linestyle=style,
                linewidth=2,
                label=f"{name} / {backend}",
            )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Square matrix dimension")
    ax.set_ylabel("End-to-end time (ms)")
    ax.grid(alpha=0.4)
    ax.legend(fontsize=9)

    save(fig, CHARTS / "rdna-gemm-comparison.svg")


def markdown_report(reports):

    lines = [
        "# Cud4All - RDNA 2 vs RDNA 3",
        "",
        "**Your GPU. Your Data. Your Freedom.**",
        "",
        "## Cross-architecture API validation",
        "",
        "| Device | Configurations | GPU wins | Peak speedup |",
        "|---|---:|---:|---:|",
    ]

    for name, slug, color in DEVICES:

        rows = reports[slug]["results"]

        wins = sum(r["speedup"] > 1 for r in rows)
        peak = max(r["speedup"] for r in rows)

        lines.append(
            f"| {name} | {len(rows)}/{len(rows)} PASS "
            f"| {wins}/{len(rows)} | {peak:.2f}x |"
        )

    lines.extend([
        "",
        "## Peak speedup by operation",
        "",
        "| Operation | Radeon 680M | Radeon RX 7600 |",
        "|---|---:|---:|",
    ])

    for operation in OPERATIONS:

        values = [
            max(
                r["speedup"]
                for r in select(reports[slug], operation)
            )
            for name, slug, color in DEVICES
        ]

        lines.append(
            f"| {OPERATIONS[operation]} "
            f"| {values[0]:.2f}x | {values[1]:.2f}x |"
        )

    for filename, title in [
        ("rdna-peak-comparison", "Peak API speedup"),
        ("rdna-vector-comparison", "Vector operation scaling"),
        ("rdna-chain-comparison", "Chained operations"),
        ("rdna-backend-heatmap", "Backend selection"),
        ("rdna-transfer-comparison", "Execution breakdown"),
        ("rdna-gemm-comparison", "Matrix multiplication"),
    ]:

        lines.extend([
            "",
            f"## {title}",
            "",
            f"![{title}](charts/{filename}.svg)",
            "",
        ])

    lines.extend([
        "## Methodology and limitations",
        "",
        "- Identical benchmark protocol and numerical validation.",
        "- CPU and GPU API allocations and transfers included.",
        "- Speedups are relative to each system's own CPU.",
        "- Results compare complete systems, not isolated architectures.",
        "- Different CPUs, memory and drivers affect the results.",
        "- Transfer charts sum independent phase medians.",
        "- Measured winners are not universal selection thresholds.",
        "- No CUDA compatibility claims are made.",
        "",
        "## Individual reports",
        "",
        "- [Radeon 680M](680m-api-performance.md)",
        "- [Radeon RX 7600](rx7600-api-performance.md)",
        "",
        "## Raw data",
        "",
        "- [680M JSON](../../benchmarks/results/680m-api-compute.json)",
        "- [RX 7600 JSON](../../benchmarks/results/rx7600-api-compute.json)",
        "",
        "Generated by Cud4All Comparative Analytics.",
        "",
    ])

    path = OUTPUT / "rdna-api-comparison.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"Generated: {path}")


def main():

    reports = load_reports()

    CHARTS.mkdir(parents=True, exist_ok=True)

    for function in (
        peak_chart,
        vector_chart,
        chain_chart,
        heatmap_chart,
        transfer_chart,
        gemm_chart,
    ):
        function(reports)

    markdown_report(reports)

    print("\nCud4All Comparative Analytics: SUCCESS")


if __name__ == "__main__":
    main()