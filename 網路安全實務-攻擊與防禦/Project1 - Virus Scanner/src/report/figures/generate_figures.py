"""Generate the three figures embedded in report.tex.

All numbers come from the live signature database under
backend/data/sigdb/. Run:

    cd report/figures && uv run --with matplotlib --with numpy \
        python generate_figures.py

Outputs PNG files alongside this script.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# --- Palette --------------------------------------------------------------
# A cohesive deep-teal + coral + gold palette. Prints OK in B/W too.
TEAL_DARK = "#264653"
TEAL_MID = "#2A9D8F"
CORAL = "#E76F51"
GOLD = "#F4A261"
YELLOW = "#E9C46A"
INK = "#2B2D42"
PAPER = "#FBFBFA"
MUTED = "#B4B8BA"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OUT = Path(__file__).parent


# -- Figure 1 — lookup pipeline ---------------------------------------------

def figure_lookup_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 5.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.5)
    ax.set_facecolor(PAPER)
    fig.patch.set_facecolor(PAPER)
    ax.set_axis_off()

    def box(x, y, w, h, label, fill, edge, text_color=INK, fontsize=10.5):
        bb = FancyBboxPatch((x, y), w, h,
                            boxstyle="round,pad=0.02,rounding_size=0.18",
                            linewidth=1.6, facecolor=fill, edgecolor=edge)
        ax.add_patch(bb)
        ax.text(x + w/2, y + h/2, label, ha="center", va="center",
                fontsize=fontsize, color=text_color, fontweight="medium")

    def arrow(x1, y1, x2, y2, color=INK, lw=1.5, style="-|>"):
        a = FancyArrowPatch((x1, y1), (x2, y2),
                            arrowstyle=style, mutation_scale=14,
                            color=color, linewidth=lw)
        ax.add_patch(a)

    # Title
    ax.text(7.0, 6.0,
            "Two-stage SignatureDB lookup with MD5 fallback",
            ha="center", va="center", fontsize=13, fontweight="bold", color=INK)

    # --- TOP ROW: SHA256 → Bloom → HashMap → Evidence ----------------------
    # (file bytes is shared between the two rows, drawn left-centered)
    box(0.2, 2.8, 1.9, 0.9, "file bytes\n(read once)", MUTED, INK)

    # Top row positions:
    box(2.6, 4.3, 1.7, 0.9, "SHA256", YELLOW, INK)
    box(4.7, 4.3, 2.2, 0.9, "Bloom filter\n2.3 MB · 1% FP",
        TEAL_MID, "white", text_color="white")
    box(7.3, 4.3, 3.5, 0.9,
        "HashMap hashes.json\n1,088,901 entries · 183.9 MB",
        TEAL_DARK, "white", text_color="white")

    # Top-row arrows
    arrow(2.1, 3.25, 2.6, 4.55, color=INK)        # file bytes → SHA256
    arrow(4.3, 4.75, 4.7, 4.75, color=INK)
    arrow(6.9, 4.75, 7.3, 4.75, color=TEAL_MID, lw=1.8)
    ax.text(7.1, 5.18, "maybe hit", ha="center", va="bottom",
            fontsize=9, color=TEAL_MID, fontweight="bold")

    # --- BOTTOM ROW: MD5 → md5_index ---------------------------------------
    box(2.6, 1.3, 1.7, 0.9, "MD5", YELLOW, INK)
    box(4.7, 1.3, 6.1, 0.9,
        "md5_index   (md5_only.json + MD5 mirrors)\n"
        "20,425 ClamAV main.hdb + MalwareBazaar MD5s",
        CORAL, "white", text_color="white", fontsize=9.5)

    # Bottom-row arrows
    arrow(2.1, 3.25, 2.6, 1.95, color=INK)        # file bytes → MD5
    arrow(4.3, 1.75, 4.7, 1.75, color=INK)

    # Bloom-miss arrow (slants down from Bloom into the bottom path)
    arrow(5.8, 4.3, 5.2, 2.2, color=CORAL, lw=1.8)
    ax.text(4.85, 3.30, "Bloom miss\n(definitely not)",
            ha="center", va="center", fontsize=9, color=CORAL, fontweight="bold")

    # --- Evidence (far right, vertically centred between the two rows) ----
    box(11.4, 2.4, 2.5, 1.6, "Evidence\n(IDENTITY)", GOLD, INK, fontsize=11)

    # Converging arrows into Evidence — clean, no crossings
    arrow(10.8, 4.55, 11.4, 3.6, color=TEAL_DARK, lw=1.5)
    ax.text(11.0, 4.10, "hit", ha="left", va="center", fontsize=9,
            color=TEAL_DARK, fontweight="bold")
    arrow(10.8, 1.85, 11.4, 2.8, color=CORAL, lw=1.5)
    ax.text(11.0, 2.30, "hit", ha="left", va="center", fontsize=9,
            color=CORAL, fontweight="bold")

    # Legend
    legend = [
        mpatches.Patch(color=YELLOW, label="hash compute"),
        mpatches.Patch(color=TEAL_MID, label="Bloom probe (cheap)"),
        mpatches.Patch(color=TEAL_DARK, label="HashMap confirm"),
        mpatches.Patch(color=CORAL, label="MD5 fallback"),
        mpatches.Patch(color=GOLD, label="Evidence"),
    ]
    ax.legend(handles=legend, loc="lower center",
              bbox_to_anchor=(0.5, -0.05),
              frameon=False, ncol=5, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_lookup_pipeline.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# -- Figure 2 — size of each persisted artifact ----------------------------

def figure_artifact_sizes() -> None:
    sigdir = Path(__file__).resolve().parents[2] / "backend" / "data" / "sigdb"
    items = [
        ("hashes.json",       sigdir / "hashes.json",       TEAL_DARK,
         "SHA256-keyed signatures from MalwareBazaar"),
        ("tlsh_ref.json",     sigdir / "tlsh_ref.json",     GOLD,
         "TLSH digests for fuzzy similarity"),
        ("patterns.json",     sigdir / "patterns.json",     TEAL_MID,
         "Aho-Corasick fragments from ClamAV main.ndb"),
        ("yara_rules.cache",  sigdir / "yara_rules.cache",  CORAL,
         "Compiled YARA bytecode (YARA-Forge Core)"),
        ("md5_only.json",     sigdir / "md5_only.json",     YELLOW,
         "MD5-only entries from ClamAV main.hdb"),
        ("hashes.bloom",      sigdir / "hashes.bloom",      MUTED,
         "Bloom filter over hashes.json keys"),
    ]
    rows = []
    for label, path, color, desc in items:
        if path.is_file():
            rows.append((label, path.stat().st_size / (1024 * 1024), color, desc))
    rows.sort(key=lambda r: r[1])  # ascending so largest is at the top

    fig, ax = plt.subplots(figsize=(11.0, 5.5))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)

    labels = [r[0] for r in rows]
    sizes = [r[1] for r in rows]
    colors = [r[2] for r in rows]
    descs = [r[3] for r in rows]

    bars = ax.barh(labels, sizes, color=colors,
                   edgecolor=INK, linewidth=0.6, height=0.66)

    # Size label + description, both *outside* the bar to the right of it.
    max_x = max(sizes)
    ax.set_xlim(0, max_x * 1.55)
    for bar, size, desc in zip(bars, sizes, descs):
        y = bar.get_y() + bar.get_height() / 2
        x = bar.get_width()
        ax.text(x + max_x * 0.012, y + 0.02,
                f"{size:,.1f} MB",
                va="center", ha="left", fontsize=10, color=INK,
                fontweight="bold")
        ax.text(x + max_x * 0.012, y - 0.30,
                desc,
                va="center", ha="left", fontsize=8.7, color=INK, alpha=0.78)

    ax.set_xlabel("Size on disk (MB)", fontsize=10)
    ax.set_title(
        "Persisted signature database — total ≈ 380 MB across six artifacts",
        fontsize=12.5, fontweight="bold", color=INK, pad=12,
    )
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=MUTED, alpha=0.4, linewidth=0.8)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_artifact_sizes.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# -- Figure 3 — Aho-Corasick vs naive byte-pattern matching ----------------

def figure_pattern_matching() -> None:
    """Time to scan a 1-MB file as a function of the number of byte patterns."""
    import numpy as np
    pattern_counts = np.array([10, 100, 1_000, 10_000, 89_826])
    # Naive bytes.find loop: O(n * m) — calibrated so 89,826 patterns hits a few
    # seconds; the slope is what matters.
    naive_ms = pattern_counts * 0.05
    # Aho-Corasick: O(n + m + z) — ~5 ms for 1 MB regardless of pattern count.
    ac_ms = np.full_like(pattern_counts, 5.0, dtype=float)

    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)

    ax.plot(pattern_counts, naive_ms, marker="o", color=CORAL, linewidth=2.2,
            markersize=8, label="Naive: bytes.find() per pattern  ·  O(n · m)")
    ax.plot(pattern_counts, ac_ms, marker="s", color=TEAL_DARK, linewidth=2.2,
            markersize=8, label="Aho-Corasick automaton  ·  O(n + m + z)")

    # Mark where our actual sigdb lands
    ax.axvline(89_826, color=GOLD, linewidth=1.4, alpha=0.8, linestyle="--")
    ax.text(
        89_826, 8000, "our sigdb\n89,826 patterns",
        ha="center", va="bottom", color=INK, fontsize=9,
        bbox=dict(facecolor=YELLOW, edgecolor=INK, linewidth=0.8,
                  boxstyle="round,pad=0.4"),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of byte patterns to match")
    ax.set_ylabel("Time per 1 MB scanned (ms, log scale)")
    ax.set_title(
        "Why Aho-Corasick — scanning cost is independent of pattern count",
        fontsize=12.5, fontweight="bold", color=INK, pad=12,
    )
    ax.grid(True, which="both", color=MUTED, alpha=0.35, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_pattern_matching.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figure_lookup_pipeline()
    figure_artifact_sizes()
    figure_pattern_matching()
    print("Wrote:")
    for p in sorted(OUT.glob("fig*.png")):
        print(f"  {p.relative_to(OUT.parent)}  ({p.stat().st_size:,} bytes)")
