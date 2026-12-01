"""Cud4All Ignition - Multi-campaign performance reports."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from generate_report import (
    RED, GREY, BG, PANEL, TEXT, MUTED, GRID,
    OPERATIONS, ROOT, save,
)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from cud4all.campaigns import analyze_campaigns
from cud4all.stable_planner import (
    POLICIES,
    StabilityAwarePlanner,
)


MARGIN = 1.10

CHARTS = {
    "01_performance": "End-to-end performance",
    "02_speedup": "Median API speedup",
    "03_latency_p95": "Worst observed P95",
    "04_stability": "Cross-campaign stability",
    "05_campaign_dispersion": "Campaign dispersion",
    "06_policy_matrix": "Adaptive policy decisions",
}


def size_label(operation, size):
    if operation == "matmul":
        return f"{size}"
    if size >= 1000000:
        return f"{size / 1000000:g}M"
    if size >= 1000:
        return f"{size / 1000:g}K"
    return str(size)


def grouped(metrics):
    index = {
        (m.operation, m.size, m.backend): m
        for m in metrics
    }

    return {
        op: [
            (
                size,
                index[op, size, "cpu"],
                index[op, size, "opencl"],
            )
            for size in sorted({
                m.size for m in metrics
                if m.operation == op
            })
        ]
        for op in OPERATIONS
    }


def create_figure(title, subtitle, panels=True):
    if panels:
        fig, axes = plt.subplots(
            2, 2, figsize=(13, 9)
        )
        axes = axes.ravel()
    else:
        fig, axes = plt.subplots(figsize=(13, 10))

    fig.subplots_adjust(
        left=0.09, right=0.96,
        top=0.78, bottom=0.20,
        hspace=0.48, wspace=0.30,
    )

    fig.text(
        0.96, 0.95,
        "CUD4ALL | IGNITION",
        ha="right", color=RED,
        fontsize=13, fontweight="bold",
    )

    fig.text(
        0.06, 0.87, title,
        fontsize=23, fontweight="bold",
    )

    fig.text(
        0.06, 0.83, subtitle,
        fontsize=11, color=MUTED,
    )

    fig.text(
        0.5, 0.035,
        "Your GPU. Your Data. Your Freedom.",
        ha="center", color=MUTED,
    )

    return fig, axes


def finish(fig, directory, name):
    # Match the visible left edge of the original logo to the title.
    logo = plt.imread(ROOT / "assets" / "logo.png")
    height = 0.075
    width = height * fig.get_figheight() / fig.get_figwidth() * (280 / 85)
    left = 0.06 - width * (7.25 / 280)
    bottom = 0.905
    logo_ax = fig.add_axes([left, bottom, width, height])
    logo_ax.imshow(logo)
    logo_ax.set_axis_off()

    try:
        fig.savefig(directory / f"{name}.png", dpi=300, facecolor=BG)
    finally:
        logo_ax.remove()

    svg_path = directory / f"{name}.svg"
    save(fig, svg_path)

    # Reposition the vector logo embedded by the legacy exporter.
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    tree = ET.parse(svg_path)
    root = tree.getroot()
    x, y, w, h = map(float, root.attrib["viewBox"].split())
    logos = root.findall(f"{{{ns}}}svg")
    if len(logos) != 1:
        raise ValueError("Expected exactly one embedded SVG logo")
    vector = logos[0]
    vector.set("x", str(x + left * w))
    vector.set("y", str(y + (1 - bottom - height) * h))
    vector.set("width", str(width * w))
    vector.set("height", str(height * h))
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)


def configure_axis(ax, operation, rows, ylabel):
    ax.set_title(
        OPERATIONS[operation],
        fontweight="bold",
    )

    ax.set_xticks(
        range(len(rows)),
        [size_label(operation, r[0]) for r in rows],
    )

    ax.set_xlabel(
        "Matrix dimension"
        if operation == "matmul"
        else "FP32 elements"
    )

    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.45)
    ax.set_axisbelow(True)


def backend_legend(fig):
    fig.legend(
        handles=[
            Patch(color=GREY, label="CPU / NumPy"),
            Patch(color=RED, label="GPU / OpenCL"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=2,
    )


def comparison_chart(
    groups, gpu, directory, name,
    title, subtitle, metric, ylabel,
    logarithmic=False,
):
    fig, axes = create_figure(
        title, f"{gpu} | {subtitle}"
    )

    for ax, (operation, rows) in zip(
        axes, groups.items()
    ):
        x = np.arange(len(rows))

        ax.bar(
            x - 0.19,
            [metric(cpu) for _, cpu, _ in rows],
            width=0.36, color=GREY,
        )

        ax.bar(
            x + 0.19,
            [metric(gpu) for _, _, gpu in rows],
            width=0.36, color=RED,
        )

        configure_axis(
            ax, operation, rows, ylabel
        )

        if logarithmic:
            ax.set_yscale("log")

    backend_legend(fig)
    finish(fig, directory, name)


def speedup_chart(groups, gpu, directory):
    fig, axes = create_figure(
        CHARTS["02_speedup"],
        f"{gpu} | CPU median / GPU median",
    )

    for ax, (operation, rows) in zip(
        axes, groups.items()
    ):
        values = [
            cpu.dispersion.median
            / gpu.dispersion.median
            for _, cpu, gpu in rows
        ]

        ax.plot(
            range(len(rows)), values,
            color=RED, marker="o",
            linewidth=2.5,
        )

        ax.axhline(
            1.0, color=MUTED,
            linestyle="--",
        )

        ax.axhline(
            MARGIN, color=TEXT,
            linestyle=":", alpha=0.7,
        )

        configure_axis(
            ax, operation, rows, "Speedup (x)"
        )

        ax.set_ylim(
            0, max(1.1, max(values)) * 1.2
        )

        for index, value in enumerate(values):
            ax.annotate(
                f"{value:.2f}x",
                (index, value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center", fontsize=9,
                bbox=dict(facecolor=PANEL, edgecolor="none", pad=1.2),
            )

    fig.text(
        0.5, 0.095,
        "Dashed: parity (1.00x) | "
        "Dotted: decision margin (1.10x)",
        ha="center", color=MUTED,
    )

    finish(fig, directory, "02_speedup")


def stability_chart(groups, gpu, directory):
    fig, axes = create_figure(
        CHARTS["04_stability"],
        f"{gpu} | CV of campaign medians",
    )

    for ax, (operation, rows) in zip(
        axes, groups.items()
    ):
        x = np.arange(len(rows))

        ax.bar(
            x - 0.19,
            [c.dispersion.cv_percent
             for _, c, _ in rows],
            width=0.36, color=GREY,
        )

        ax.bar(
            x + 0.19,
            [g.dispersion.cv_percent
             for _, _, g in rows],
            width=0.36, color=RED,
        )

        ax.axhline(
            5, color=MUTED, linestyle="--"
        )

        ax.axhline(
            15, color=TEXT, linestyle=":"
        )

        configure_axis(
            ax, operation, rows, "CV (%)"
        )

    backend_legend(fig)

    fig.text(
        0.5, 0.135,
        "Stable <= 5% | 5% < Variable <= 15% | "
        "Unstable > 15%",
        ha="center", color=MUTED,
        fontsize=9,
    )

    finish(fig, directory, "04_stability")


def dispersion_chart(groups, gpu, directory):
    fig, axes = create_figure(
        CHARTS["05_campaign_dispersion"],
        f"{gpu} | Largest calibrated size per operation",
    )

    for ax, (operation, rows) in zip(
        axes, groups.items()
    ):
        size, cpu, gpu_metrics = rows[-1]

        for metric, color, label in [
            (cpu, GREY, "CPU"),
            (gpu_metrics, RED, "GPU"),
        ]:
            x = range(1, metric.campaign_count + 1)

            ax.plot(
                x, metric.campaign_medians,
                marker="o", linewidth=2.5,
                color=color, label=label,
            )

        ax.set_title(
            f"{OPERATIONS[operation]} | "
            f"{size_label(operation, size)}"
        )

        ax.set_xticks(
            range(1, cpu.campaign_count + 1)
        )

        ax.set_xlabel("Campaign (chronological)")
        ax.set_ylabel("Median total time (ms)")
        ax.grid(alpha=0.4)
        ax.legend()

    finish(fig, directory, "05_campaign_dispersion")


def policy_chart(groups, decisions, gpu, directory):
    fig, ax = create_figure(
        CHARTS["06_policy_matrix"],
        f"{gpu} | Backend and policy score | Margin: {MARGIN:.2f}x",
        panels=False,
    )

    workloads = [
        (op, size)
        for op, rows in groups.items()
        for size, _, _ in rows
    ]

    values = np.array([
        [
            int(decisions[policy, op, size].backend
                == "opencl")
            for policy in POLICIES
        ]
        for op, size in workloads
    ])

    ax.imshow(
        values,
        cmap=ListedColormap([GREY, RED]),
        vmin=0, vmax=1,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(POLICIES)),
        [p.upper() for p in POLICIES],
    )

    ax.set_yticks(
        range(len(workloads)),
        [
            f"{op.upper()} | {size_label(op, size)}"
            for op, size in workloads
        ],
        fontsize=9,
    )

    for i, (op, size) in enumerate(workloads):
        for j, policy in enumerate(POLICIES):
            decision = decisions[policy, op, size]

            label = (
                "GPU" if decision.backend == "opencl"
                else "CPU"
            )

            ax.text(
                j, i,
                f"{label} | {decision.speedup:.2f}x",
                ha="center", va="center",
                color="white", fontsize=9,
                fontweight="bold",
            )

    for index in range(1, len(workloads)):
        if workloads[index][0] != workloads[index - 1][0]:
            ax.axhline(
                index - 0.5,
                color=BG,
                linewidth=2.5,
            )

    fig.subplots_adjust(
        left=0.20, top=0.78, bottom=0.10
    )

    finish(fig, directory, "06_policy_matrix")


def markdown_report(
    reports, hashes, groups, decisions,
    gpu, directory,
):
    first = reports[0]
    workloads = sum(map(len, groups.values()))
    count = len(reports)
    repeats = first["repeats"]

    timed = count * workloads * repeats * 2

    lines = [
        "# Cud4All Ignition - Campaign Analytics",
        "",
        f"## {gpu}",
        "",
        "**Your GPU. Your Data. Your Freedom.**",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| OpenCL device | {first['selected_gpu']} |",
        f"| Protocol | {first['calibration_protocol']} |",
        f"| Precision | {first['dtype']} |",
        f"| Campaigns | {count} |",
        f"| Workloads | {workloads} |",
        f"| Repeats per backend | {repeats} |",
        f"| Timed repetitions | {timed:,} |",
        f"| Raw timing values | {timed * 4:,} |",
        f"| Python | {first['python']} |",
        f"| NumPy | {first['numpy']} |",
        f"| Decision margin | {MARGIN:.2f}x |",
        "",
        "## Policy decisions",
        "",
        "| Policy | CPU | OpenCL |",
        "|---|---:|---:|",
    ]

    for policy in POLICIES:
        counts = Counter(
            d.backend
            for (p, _, _), d in decisions.items()
            if p == policy
        )

        lines.append(
            f"| {policy} | {counts['cpu']} "
            f"| {counts['opencl']} |"
        )

    for name, title in CHARTS.items():
        lines.extend([
            "",
            f"## {title}",
            "",
            f"![{title}](charts/{name}.svg)",
            "",
            f"[PNG version](charts/{name}.png)",
        ])

    lines.extend([
        "",
        "## Detailed performance results",
        "",
        "| Operation | Size | CPU median ms | "
        "GPU median ms | Speedup | "
        "CPU worst P95 ms | GPU worst P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for op, rows in groups.items():
        for size, cpu, gpu_metrics in rows:
            c = cpu.dispersion.median
            g = gpu_metrics.dispersion.median

            lines.append(
                f"| {op} | {size:,} | {c:.3f} "
                f"| {g:.3f} | {c/g:.2f}x "
                f"| {cpu.worst_p95_ms:.3f} "
                f"| {gpu_metrics.worst_p95_ms:.3f} |"
            )

    lines.extend([
        "",
        "## Detailed stability results",
        "",
        "| Operation | Size | CPU campaign CV | "
        "GPU campaign CV | CPU max internal CV | "
        "GPU max internal CV |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for op, rows in groups.items():
        for size, cpu, gpu_metrics in rows:
            lines.append(
                f"| {op} | {size:,} "
                f"| {cpu.dispersion.cv_percent:.3f}% "
                f"| {gpu_metrics.dispersion.cv_percent:.3f}% "
                f"| {cpu.maximum_internal_cv_percent:.3f}% "
                f"| {gpu_metrics.maximum_internal_cv_percent:.3f}% |"
            )

    lines.extend([
        "",
        "## Methodology and limitations",
        "",
        "- FP32 end-to-end API wall-clock timings.",
        "- Initialization and compilation excluded.",
        "- API allocations and explicit transfers included.",
        "- Reported medians are medians of campaign medians.",
        "- Worst P95 is the maximum individual campaign P95.",
        "- Worst P95 is not a guaranteed latency bound.",
        "- Campaign CV uses sample standard deviation.",
        "- Internal CV measures within-campaign variation.",
        "- Performance compares CPU and GPU medians.",
        "- Balanced compares CPU median with GPU worst P95.",
        "- Latency compares CPU and GPU worst P95.",
        "- Balanced scores are ratios of different timing statistics, not measured speedups.",
        "- Decisions use exact calibrated workloads only.",
        "- Limited campaigns do not establish universal thresholds.",
        "- No new compute workloads are executed by this report.",
        "- Results depend on hardware, drivers and system load.",
        "",
        "## Source provenance",
        "",
        f"Hardware fingerprint: `{first['hardware_fingerprint']}`",
        "",
        "| Source file | SHA-256 |",
        "|---|---|",
    ])

    for name, digest in hashes:
        lines.append(f"| {name} | `{digest}` |")

    lines.extend([
        "",
        "Raw campaigns are retained separately.",
        "Hashes identify the input bytes used for this report.",
        "",
        "Generated by Cud4All Campaign Analytics.",
        "",
    ])

    (directory / "README.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--campaign-dir", required=True, type=Path
    )
    parser.add_argument("--gpu", required=True)
    parser.add_argument(
        "--output", required=True, type=Path
    )

    args = parser.parse_args()

    paths = sorted(
        p for p in args.campaign_dir.glob("campaign-*.json")
        if p.is_file()
    )

    if len(paths) < 2:
        parser.error("At least two campaign files required")

    if args.output.exists():
        parser.error("Output directory already exists")

    reports = []
    hashes = []

    for path in paths:
        raw = path.read_bytes()

        reports.append(
            json.loads(raw.decode("utf-8-sig"))
        )

        hashes.append((
            path.name,
            hashlib.sha256(raw).hexdigest(),
        ))

    metrics = analyze_campaigns(reports)
    groups = grouped(metrics)

    decisions = {}

    for policy in POLICIES:
        planner = StabilityAwarePlanner(
            metrics,
            policy=policy,
            minimum_speedup=MARGIN,
        )

        for operation, rows in groups.items():
            for size, _, _ in rows:
                decisions[policy, operation, size] = (
                    planner.plan(operation, size)
                )

    charts = args.output / "charts"
    charts.mkdir(parents=True, exist_ok=False)

    comparison_chart(
        groups, args.gpu, charts,
        "01_performance",
        CHARTS["01_performance"],
        "Median of campaign medians",
        lambda m: m.dispersion.median,
        "Total time (ms, log scale)",
        logarithmic=True,
    )

    speedup_chart(groups, args.gpu, charts)

    comparison_chart(
        groups, args.gpu, charts,
        "03_latency_p95",
        CHARTS["03_latency_p95"],
        "Maximum individual campaign P95",
        lambda m: m.worst_p95_ms,
        "Total time (ms, log scale)",
        logarithmic=True,
    )

    stability_chart(groups, args.gpu, charts)
    dispersion_chart(groups, args.gpu, charts)

    policy_chart(
        groups, decisions, args.gpu, charts
    )

    markdown_report(
        reports, hashes, groups, decisions,
        args.gpu, args.output,
    )

    print("=" * 76)
    print("Cud4All - Campaign Analytics")
    print("=" * 76)
    print("Campaigns:", len(reports))
    print("Campaign metrics:", len(metrics))
    print("Policy decisions:", len(decisions))
    print("SVG charts:", len(list(charts.glob("*.svg"))))
    print("PNG charts:", len(list(charts.glob("*.png"))))
    print("Report:", args.output / "README.md")
    print("Campaign report generation: SUCCESS")


if __name__ == "__main__":
    main()
