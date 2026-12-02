"""Cud4All Ignition - Cross-architecture performance reports."""

import argparse
from pathlib import Path

from generate_report import (
    RED, GREY, TEXT, MUTED, PANEL, OPERATIONS,
)

from generate_campaign_report import (
    create_figure,
    configure_axis,
    finish,
)

import numpy as np
from matplotlib.patches import Patch

from cud4all.architecture import compare_architectures


CHARTS = {
    "01_performance": "Cross-Architecture Performance",
    "02_speedup": "Cross-Architecture Speedup",
    "03_latency_p95": "Cross-Architecture Worst P95",
    "04_stability": "Cross-Architecture Stability",
}


def grouped(results):
    return {
        operation: [
            (row.size, row)
            for row in sorted(results, key=lambda r: r.size)
            if row.operation == operation
        ]
        for operation in OPERATIONS
    }


def architecture_legend(fig, reference, candidate):
    fig.legend(
        handles=[
            Patch(color=GREY, label=reference),
            Patch(color=RED, label=candidate),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=2,
    )


def comparison_chart(
    groups, reference, candidate, directory,
    name, subtitle, reference_field, candidate_field,
    ylabel, logarithmic=False, stability=False,
):
    fig, axes = create_figure(
        CHARTS[name],
        f"{reference} vs {candidate} | {subtitle}",
    )

    for ax, (operation, rows) in zip(
        axes, groups.items()
    ):
        x = np.arange(len(rows))

        ax.bar(
            x - 0.19,
            [getattr(row, reference_field) for _, row in rows],
            width=0.36,
            color=GREY,
        )

        ax.bar(
            x + 0.19,
            [getattr(row, candidate_field) for _, row in rows],
            width=0.36,
            color=RED,
        )

        configure_axis(
            ax, operation, rows, ylabel
        )

        if logarithmic:
            ax.set_yscale("log")

        if stability:
            ax.axhline(
                5, color=MUTED, linestyle="--"
            )
            ax.axhline(
                15, color=TEXT, linestyle=":"
            )

    architecture_legend(
        fig, reference, candidate
    )

    if stability:
        fig.text(
            0.5, 0.135,
            "Stable <= 5% | 5% < Variable <= 15% | "
            "Unstable > 15%",
            ha="center",
            color=MUTED,
            fontsize=9,
        )

    finish(fig, directory, name)


def speedup_chart(
    groups, reference, candidate, directory
):
    fig, axes = create_figure(
        CHARTS["02_speedup"],
        f"{reference} vs {candidate} | Reference / candidate",
    )

    for ax, (operation, rows) in zip(
        axes, groups.items()
    ):
        values = [
            row.median_ratio for _, row in rows
        ]

        ax.plot(
            range(len(rows)),
            values,
            color=RED,
            marker="o",
            linewidth=2.5,
        )

        ax.axhline(
            1.0,
            color=MUTED,
            linestyle="--",
        )

        configure_axis(
            ax, operation, rows, "Median ratio (x)"
        )

        ax.set_ylim(
            0, max(1.0, max(values)) * 1.25
        )

        for index, value in enumerate(values):
            ax.annotate(
                f"{value:.2f}x",
                (index, value),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                bbox=dict(
                    facecolor=PANEL,
                    edgecolor="none",
                    pad=1.2,
                ),
            )

    fig.text(
        0.5, 0.095,
        f"Above 1.00x: {candidate} advantage | "
        f"Below 1.00x: {reference} advantage",
        ha="center",
        color=MUTED,
        fontsize=10,
    )

    finish(fig, directory, "02_speedup")



def source_digest(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def markdown_report(
    results, reference, candidate,
    reference_path, candidate_path, directory, source_hashes,
):
    from collections import Counter

    median = Counter(r.median_winner for r in results)
    p95 = Counter(r.p95_winner for r in results)

    lines = [
        "# Cud4All Ignition - Cross-Architecture Analytics",
        "",
        f"## {reference} vs {candidate}",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Reference device | {results[0].reference_gpu} |",
        f"| Candidate device | {results[0].candidate_gpu} |",
        f"| Workloads | {len(results)} |",
        "| Precision | FP32 |",
        "| Protocol | api-fp32-v2 |",
        "| Backend | OpenCL |",
        "| Analysis | Offline |",
        "",
        "## Comparison summary",
        "",
        "| Metric | Reference | Candidate | Ties |",
        "|---|---:|---:|---:|",
        f"| Median wins | {median['reference']} | "
        f"{median['candidate']} | {median['tie']} |",
        f"| Worst P95 wins | {p95['reference']} | "
        f"{p95['candidate']} | {p95['tie']} |",
    ]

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
        "| Operation | Size | Reference ms | Candidate ms | "
        "Median ratio | Reference P95 | Candidate P95 | P95 ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for r in results:
        lines.append(
            f"| {r.operation} | {r.size:,} | "
            f"{r.reference_median_ms:.3f} | "
            f"{r.candidate_median_ms:.3f} | "
            f"{r.median_ratio:.2f}x | "
            f"{r.reference_p95_ms:.3f} | "
            f"{r.candidate_p95_ms:.3f} | "
            f"{r.p95_ratio:.2f}x |"
        )

    lines.extend([
        "",
        "## Detailed stability results",
        "",
        "| Operation | Size | Reference CV | Candidate CV | "
        "Median winner | P95 winner |",
        "|---|---:|---:|---:|---|---|",
    ])

    for r in results:
        lines.append(
            f"| {r.operation} | {r.size:,} | "
            f"{r.reference_cv_percent:.3f}% | "
            f"{r.candidate_cv_percent:.3f}% | "
            f"{r.median_winner} | {r.p95_winner} |"
        )

    lines.extend([
        "",
        "## Methodology and limitations",
        "",
        "- FP32 end-to-end OpenCL API wall-clock timings.",
        "- Initialization and compilation excluded.",
        "- API allocations and explicit transfers included.",
        "- Medians are medians of campaign medians.",
        "- Worst P95 is the maximum individual campaign P95.",
        "- Worst P95 is not a guaranteed latency bound.",
        "- CV measures dispersion across campaign medians.",
        "- Ratios divide reference time by candidate time.",
        "- Ratios above 1.0 favor the candidate.",
        "- Winners use exact comparisons without a decision margin.",
        "- Small differences may not be practically significant.",
        "- Matching protocols, seeds and repetition counts required.",
        "- Results compare complete system configurations.",
        "- CPU, memory, drivers and system load may affect results.",
        "- Architecture-specific causality is not established.",
        "- No new compute benchmarks are executed.",
        "- Cross-machine numerical reproducibility requires separate validation.",
        "",
        "## Source provenance",
        "",
        "| Role | Portable bundle | SHA-256 |",
        "|---|---|---|",
    ])

    for role, path in (
        ("Reference", reference_path),
        ("Candidate", candidate_path),
    ):
        digest = source_hashes[role]

        lines.append(
            f"| {role} | {path.name} | `{digest}` |"
        )

    lines.extend([
        "",
        "Source bundles are retained separately.",
        "Hashes identify the portable bundle bytes.",
        "Hashes do not establish source authenticity.",
        "",
        "Generated by Cud4All Cross-Architecture Analytics.",
        "",
    ])

    (directory / "README.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reference", required=True, type=Path
    )
    parser.add_argument(
        "--candidate", required=True, type=Path
    )
    parser.add_argument(
        "--reference-label", required=True
    )
    parser.add_argument(
        "--candidate-label", required=True
    )
    parser.add_argument(
        "--output", required=True, type=Path
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists")

    from tempfile import TemporaryDirectory

    with TemporaryDirectory(
        prefix="cud4all-architecture-sources-"
    ) as temporary:
        root = Path(temporary)

        reference_copy = root / "reference" / args.reference.name
        candidate_copy = root / "candidate" / args.candidate.name

        reference_copy.parent.mkdir()
        candidate_copy.parent.mkdir()

        reference_copy.write_bytes(args.reference.read_bytes())
        candidate_copy.write_bytes(args.candidate.read_bytes())

        results = compare_architectures(
            reference_copy,
            candidate_copy,
        )

        source_hashes = {
            "Reference": source_digest(reference_copy),
            "Candidate": source_digest(candidate_copy),
        }

    groups = grouped(results)

    reference = args.reference_label
    candidate = args.candidate_label

    charts = args.output / "charts"
    charts.mkdir(parents=True, exist_ok=False)

    comparison_chart(
        groups, reference, candidate, charts,
        "01_performance",
        "Median of campaign medians",
        "reference_median_ms",
        "candidate_median_ms",
        "Total time (ms, log scale)",
        logarithmic=True,
    )

    speedup_chart(
        groups, reference, candidate, charts
    )

    comparison_chart(
        groups, reference, candidate, charts,
        "03_latency_p95",
        "Maximum individual campaign P95",
        "reference_p95_ms",
        "candidate_p95_ms",
        "Total time (ms, log scale)",
        logarithmic=True,
    )

    comparison_chart(
        groups, reference, candidate, charts,
        "04_stability",
        "CV of campaign medians",
        "reference_cv_percent",
        "candidate_cv_percent",
        "CV (%)",
        stability=True,
    )


    markdown_report(
        results, reference, candidate,
        args.reference, args.candidate,
        args.output, source_hashes,
    )

    print("=" * 76)
    print("Cud4All - Cross-Architecture Analytics")
    print("=" * 76)
    print("Reference:", reference)
    print("Candidate:", candidate)
    print("Workloads:", len(results))
    print("SVG charts:", len(list(charts.glob("*.svg"))))
    print("PNG charts:", len(list(charts.glob("*.png"))))
    print("Output:", args.output)
    print("Cross-Architecture charts: SUCCESS")


if __name__ == "__main__":
    main()