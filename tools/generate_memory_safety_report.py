import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from pathlib import Path


RED = "#dc3636"
GREY = "#777777"
BG = "#191b1f"
PANEL = "#25282d"
TEXT = "#eeeeee"
MUTED = "#b0b3b8"
GRID = "#41444a"

OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "docs/performance/memory-safety"
)

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
})


def heading(fig, title, subtitle):
    fig.text(
        0.06, 0.94, "CUD4ALL / IGNITION",
        color=RED, fontsize=14, weight="bold"
    )
    fig.text(
        0.06, 0.87, title,
        fontsize=23, weight="bold"
    )
    fig.text(
        0.06, 0.82, subtitle,
        fontsize=11, color=MUTED
    )
    fig.text(
        0.06, 0.035,
        "Persistent Memory Safety V1 | 2026-12-05 | 769b44c",
        fontsize=9, color=MUTED
    )


def save(fig, name):
    from PIL import Image

    assets = Path(__file__).resolve().parents[1] / "assets"

    logo_width = 0.19
    logo_height = (
        logo_width * fig.get_figwidth()
        / fig.get_figheight() * 254 / 890
    )

    logo_x = 0.75
    logo_y = 0.89

    logo_ax = fig.add_axes([
        logo_x, logo_y, logo_width, logo_height
    ])

    with Image.open(assets / "logo-transparent.png") as logo:
        logo_ax.imshow(logo.copy())

    logo_ax.axis("off")

    for extension in ("png", "svg"):
        target = OUTPUT / f"{name}.{extension}"
        fig.savefig(
            target, dpi=220,
            facecolor=BG
        )
        if extension == "svg":
            import xml.etree.ElementTree as ET

            logo_ax.remove()

            fig.savefig(target, facecolor=BG)

            svg = target.read_text(encoding="utf-8")
            original = (assets / "logo.svg").read_text(
                encoding="utf-8"
            )

            root = ET.fromstring(svg)
            _, _, width, height = map(
                float, root.attrib["viewBox"].split()
            )

            scale = logo_width * width / 222.5

            x = logo_x * width - 7.25 * scale
            y = (
                (1 - logo_y - logo_height) * height
                - 12.25 * scale
            )

            embedded = (
                f'<g transform="translate({x} {y}) '
                f'scale({scale})">'
                + original.replace(
                    'viewBox="0 0 280 85"',
                    'viewBox="0 0 280 85" width="280" height="85"',
                    1
                ) + '</g>'
            )

            assert svg.count("</svg>") == 1

            target.write_text(
                svg.replace("</svg>", embedded + "</svg>"),
                encoding="utf-8"
            )

        if extension == "svg":
            content = target.read_text(encoding="utf-8")
            content = chr(10).join(
                line.rstrip() for line in content.splitlines()
            ) + chr(10)
            target.write_text(content, encoding="utf-8")

        print(f"CREATED: {target.name}")

    plt.close(fig)


def validation_matrix():
    fig, ax = plt.subplots(figsize=(12, 7))
    heading(
        fig,
        "Cross-Hardware Validation",
        "Two AMD architectures. Four regression runs. Zero failures."
    )

    fig.subplots_adjust(
        left=0.10, right=0.94,
        bottom=0.20, top=0.74
    )

    x = np.arange(2)

    cpu = ax.bar(
        x - 0.19, [997, 997], 0.34,
        color=GREY, label="CPU"
    )
    gpu = ax.bar(
        x + 0.19, [1106, 1106], 0.34,
        color=RED, label="CPU + OpenCL"
    )

    for bars in (cpu, gpu):
        ax.bar_label(
            bars, padding=6,
            color=TEXT, fontsize=14,
            fontweight="bold"
        )

    ax.set_xticks(
        x, ["Radeon 680M / RDNA 2",
            "RX 7600 / RDNA 3"]
    )
    ax.set_ylabel("Passed test executions")
    ax.set_ylim(0, 1300)
    ax.grid(axis="y", alpha=0.45)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2, frameon=False
    )

    fig.text(
        0.5, 0.075,
        "4,206 passed | 174 skipped | 0 failed",
        ha="center", fontsize=13,
        weight="bold", color=RED
    )

    save(fig, "validation_matrix")


def safety_coverage():
    fig, ax = plt.subplots(figsize=(12, 7))

    heading(
        fig,
        "Memory Safety Test Coverage",
        "106 successful dedicated test cases"
    )

    fig.subplots_adjust(
        left=0.33, right=0.92,
        bottom=0.15, top=0.73
    )

    labels = [
        "Array metadata protection",
        "Memory tracker membership",
        "Session membership enforcement",
        "Direct operator protection",
    ]

    counts = [30, 8, 20, 48]

    bars = ax.barh(
        labels, counts,
        color=RED, height=0.55
    )

    ax.bar_label(
        bars, padding=8,
        color=TEXT, fontsize=14,
        fontweight="bold"
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 56)
    ax.set_xlabel("Passed test cases")
    ax.grid(axis="x", alpha=0.45)
    ax.set_axisbelow(True)

    save(fig, "safety_coverage")


def safety_architecture():
    fig, ax = plt.subplots(figsize=(12, 8))

    heading(
        fig,
        "Persistent Memory Safety Architecture",
        "Supported public API execution path"
    )

    fig.subplots_adjust(
        left=0.04, right=0.96,
        bottom=0.08, top=0.77
    )

    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def node(x, y, w, h, title, detail):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06",
            facecolor=PANEL,
            edgecolor=RED,
            linewidth=1.8
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2, y + h * 0.65,
            title, ha="center",
            fontsize=12, weight="bold"
        )
        ax.text(
            x + w / 2, y + h * 0.28,
            detail, ha="center",
            fontsize=9, color=MUTED
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "color": RED,
                "lw": 1.8
            }
        )

    node(
        0.4, 6.2, 5.2, 1.2,
        "session.execute()",
        "Supported persistent computation"
    )
    node(
        6.4, 6.2, 5.2, 1.2,
        "Direct operators: +  *  @",
        "Rejected for session-managed operands"
    )
    node(
        0.4, 4.5, 5.2, 1.2,
        "Session membership",
        "Backend identity + tracker identity"
    )
    node(
        0.4, 2.8, 5.2, 1.2,
        "Logical memory budget",
        "Output size check when limit is set"
    )
    node(
        0.4, 1.1, 5.2, 1.2,
        "CPU / OpenCL backend",
        "Internal compute methods"
    )
    node(
        6.4, 1.1, 5.2, 1.2,
        "Tracked result",
        "Session marking + memory accounting"
    )
    node(
        6.4, 3.65, 5.2, 1.2,
        "Read-only metadata",
        "shape / dtype / ndim / size / nbytes"
    )

    arrow(3, 6.2, 3, 5.7)
    arrow(3, 4.5, 3, 4.0)
    arrow(3, 2.8, 3, 2.3)
    arrow(5.6, 1.7, 6.4, 1.7)

    ax.text(
        6, 0.25,
        "Logical accounting - not a physical VRAM security sandbox",
        ha="center", color=MUTED,
        fontsize=10
    )

    save(fig, "memory_safety_architecture")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    validation_matrix()
    safety_coverage()
    safety_architecture()

    print("MEMORY SAFETY RED EDITION: COMPLETE")


if __name__ == "__main__":
    main()
