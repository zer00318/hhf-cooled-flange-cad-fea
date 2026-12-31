"""ISO-GPS / GD&T multi-view engineering drawing generator (PDF + PNG) and
1D Worst-Case / RSS fastener & flatness tolerance stackup for the HHF test flange.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np

from .cad_model import FlangeDimensions


@dataclass(frozen=True)
class StackupResult:
    nominal_clearance_mm: float
    worst_case_min_clearance_mm: float
    rss_min_clearance_mm: float
    passes_fixed_fastener: bool


def m6_fastener_tolerance_stackup(
    bolt_od_max_mm: float = 6.0,
    hole_dia_min_mm: float = 6.50,
    flange_pos_tol_mm: float = 0.10,
    mating_pos_tol_mm: float = 0.10,
) -> StackupResult:
    """ISO 273 / ASME Y14.5 fixed-fastener radial clearance check for 4x M6 pattern.

    Minimum radial clearance (MMC):
      c_wc = (D_hole_min - d_bolt_max)/2 - (t_flange/2 + t_mating/2)
      c_rss = (D_hole_min - d_bolt_max)/2 - sqrt((t_flange/2)^2 + (t_mating/2)^2)
    """
    nom_radial = 0.5 * (hole_dia_min_mm - bolt_od_max_mm)
    wc = nom_radial - 0.5 * (flange_pos_tol_mm + mating_pos_tol_mm)
    rss = nom_radial - np.hypot(0.5 * flange_pos_tol_mm, 0.5 * mating_pos_tol_mm)
    return StackupResult(
        nominal_clearance_mm=float(nom_radial),
        worst_case_min_clearance_mm=float(wc),
        rss_min_clearance_mm=float(rss),
        passes_fixed_fastener=bool(wc > 0.0),
    )


def _draw_fcf(ax, x: float, y: float, cells: list[str], fontsize: float = 6.5) -> None:
    """Draw an ISO-GPS Feature Control Frame at (x, y) in axes data coordinates."""
    txt = " | ".join(cells)
    ax.text(
        x,
        y,
        txt,
        fontsize=fontsize,
        family="monospace",
        va="center",
        ha="left",
        bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="black", lw=0.9),
    )


def generate_iso_gps_drawing(
    pdf_path: Path,
    png_path: Path,
    dims: FlangeDimensions = FlangeDimensions(),
    mass_info: Dict[str, float] | None = None,
) -> StackupResult:
    """Render an A3-proportioned ISO-GPS multi-view technical drawing (Top, Front, Section A-A)."""
    stackup = m6_fastener_tolerance_stackup()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(16.54, 11.69))  # ISO A3 landscape in inches
    fig.patch.set_facecolor("white")

    # Outer drawing border
    border_ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    border_ax.set_xlim(0, 100)
    border_ax.set_ylim(0, 100)
    border_ax.axis("off")
    border_ax.add_patch(Rectangle((0.5, 0.5), 99, 99, fill=False, ec="black", lw=1.6))
    border_ax.add_patch(Rectangle((1.2, 1.2), 97.6, 97.6, fill=False, ec="black", lw=0.6))

    # --- 1. TOP VIEW (X-Y plane) ---
    ax_top = fig.add_axes([0.06, 0.48, 0.42, 0.44])
    ax_top.set_aspect("equal")
    ax_top.set_xlim(-42, 46)
    ax_top.set_ylim(-32, 34)
    ax_top.axis("off")
    ax_top.set_title("TOP VIEW (PLAN — FIRST ANGLE ISO-E)", fontsize=10, fontweight="bold", pad=6)

    # CuCrZr baseplate
    ax_top.add_patch(Rectangle((-30, -20), 60, 40, fill=True, fc="#f7ece4", ec="black", lw=1.4))
    # Hidden cooling channel edges (dashed)
    ax_top.plot([-30, 30], [5, 5], "k--", lw=0.9)
    ax_top.plot([-30, 30], [-5, -5], "k--", lw=0.9)
    ax_top.plot([-33, 33], [0, 0], "b-.", lw=0.7)  # Axis Datum B
    # Tungsten armor tile
    ax_top.add_patch(Rectangle((-16, -14), 32, 28, fill=True, fc="#d6dce5", ec="black", lw=1.4))
    ax_top.text(0, 0, "W ARMOR TILE\n32.0 x 28.0", ha="center", va="center", fontsize=7.5, fontweight="bold")
    # 4x M6 counterbored bolt pattern
    for sx in (-22, 22):
        for sy in (-13, 13):
            ax_top.add_patch(Circle((sx, sy), 5.5, fill=False, ec="black", lw=1.0))
            ax_top.add_patch(Circle((sx, sy), 3.3, fill=True, fc="white", ec="black", lw=1.2))
            ax_top.plot([sx - 7, sx + 7], [sy, sy], "k-.", lw=0.5)
            ax_top.plot([sx, sx], [sy - 7, sy + 7], "k-.", lw=0.5)
    # 2x TC wells from +Y edge
    ax_top.plot([-1, -1], [8, 20], "k--", lw=0.9)
    ax_top.plot([1, 1], [8, 20], "k--", lw=0.9)
    # Section A-A cut line at x = 0
    ax_top.plot([0, 0], [-22.5, 25], "r-.", lw=1.1)
    ax_top.text(1.4, 24.5, "A", color="red", fontsize=10, fontweight="bold")
    ax_top.text(1.4, -22.2, "A", color="red", fontsize=10, fontweight="bold")
    # Dimensions & GD&T callouts
    ax_top.annotate("", xy=(-30, -24), xytext=(30, -24), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax_top.text(0, -26.5, "60.0 +/- 0.1", ha="center", fontsize=8)
    ax_top.annotate("", xy=(-22, -29), xytext=(22, -29), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax_top.text(0, -31.2, "[44.0] BASIC", ha="center", fontsize=7.5)
    ax_top.annotate("", xy=(-35, -20), xytext=(-35, 20), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax_top.text(-37.5, 0, "40.0 +/- 0.1", va="center", ha="center", rotation=90, fontsize=8)
    ax_top.annotate("", xy=(34, -13), xytext=(34, 13), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax_top.text(36.5, 0, "[26.0]", va="center", ha="center", rotation=90, fontsize=7.5)
    ax_top.annotate("4x Ø6.6 ±0.1 THRU\nCBORE Ø11.0 x 6.0 DEEP", xy=(22, 13), xytext=(20, 23),
                    arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7)
    _draw_fcf(ax_top, 14, 30.5, ["POS", "Ø0.10 (M)", "A", "B", "C"], fontsize=6.5)
    ax_top.text(-30, 23, "DATUM C: Primary M6 Hole (-22,-13)", fontsize=6.5, family="monospace")

    # --- 2. FRONT VIEW (X-Z plane) ---
    ax_front = fig.add_axes([0.06, 0.11, 0.42, 0.32])
    ax_front.set_aspect("equal")
    ax_front.set_xlim(-42, 46)
    ax_front.set_ylim(-10, 32)
    ax_front.axis("off")
    ax_front.set_title("FRONT ELEVATION (X–Z)", fontsize=10, fontweight="bold", pad=4)

    ax_front.add_patch(Rectangle((-30, 0), 60, 16, fill=True, fc="#f7ece4", ec="black", lw=1.4))
    ax_front.add_patch(Rectangle((-16, 16), 32, 6, fill=True, fc="#d6dce5", ec="black", lw=1.4))
    # Hidden channel & bolt holes
    ax_front.plot([-30, 30], [13, 13], "k--", lw=0.9)
    ax_front.plot([-30, 30], [3, 3], "k--", lw=0.9)
    ax_front.plot([-34, 34], [8, 8], "b-.", lw=0.7)
    for bx in (-22, 22):
        ax_front.plot([bx - 3.3, bx - 3.3], [0, 10], "k--", lw=0.7)
        ax_front.plot([bx + 3.3, bx + 3.3], [0, 10], "k--", lw=0.7)
        ax_front.plot([bx - 5.5, bx - 5.5], [10, 16], "k--", lw=0.7)
        ax_front.plot([bx + 5.5, bx + 5.5], [10, 16], "k--", lw=0.7)
    # Datum A symbol at z=0
    ax_front.plot([-34, 34], [0, 0], "k-", lw=1.2)
    ax_front.text(-37, -3.5, "DATUM [A]", fontsize=7.5, fontweight="bold",
                  bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="black"))
    _draw_fcf(ax_front, -37, -8.0, ["FLATNESS", "0.02"], fontsize=6.5)
    _draw_fcf(ax_front, 12, 25.5, ["PARALLELISM", "0.03", "A"], fontsize=6.5)
    ax_front.annotate("Ra 1.6 (Brazed)", xy=(16, 16), xytext=(17.5, 20.5),
                      arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7)
    ax_front.annotate("", xy=(-35, 0), xytext=(-35, 16), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax_front.text(-37.5, 8, "16.0 ±0.05", va="center", ha="center", rotation=90, fontsize=7.5)
    ax_front.annotate("", xy=(35, 0), xytext=(35, 22), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax_front.text(37.5, 11, "22.0 ±0.10", va="center", ha="center", rotation=90, fontsize=7.5)

    # --- 3. SECTION A-A (Y-Z plane at x = 0) ---
    ax_sec = fig.add_axes([0.52, 0.48, 0.42, 0.44])
    ax_sec.set_aspect("equal")
    ax_sec.set_xlim(-32, 36)
    ax_sec.set_ylim(-10, 32)
    ax_sec.axis("off")
    ax_sec.set_title("SECTION A–A (Y–Z MIDPLANE AT X = 0)", fontsize=10, fontweight="bold", pad=6)

    ax_sec.add_patch(Rectangle((-20, 0), 40, 16, fill=True, fc="#f7ece4", ec="black", lw=1.4, hatch="///"))
    ax_sec.add_patch(Rectangle((-14, 16), 28, 6, fill=True, fc="#d6dce5", ec="black", lw=1.4, hatch="\\\\\\"))
    # Cooling channel circle
    ax_sec.add_patch(Circle((0, 8), 5.0, fill=True, fc="white", ec="black", lw=1.5))
    ax_sec.plot([-7, 7], [8, 8], "b-.", lw=0.7)
    ax_sec.plot([0, 0], [1, 15], "b-.", lw=0.7)
    # 2x TC wells on +Y side
    for tz in (dims.tc_z_top, dims.tc_z_bot):
        ax_sec.add_patch(Rectangle((8, tz - 1.0), 12, 2.0, fill=True, fc="white", ec="black", lw=1.1))
    ax_sec.annotate("Ø10.0 H7 COOLING BORE\nDATUM [B] (Ra 1.6)", xy=(3.5, 11.5), xytext=(-31, 25),
                    arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7.5)
    _draw_fcf(ax_sec, -31, 20.5, ["PERP", "Ø0.05", "A"], fontsize=6.5)
    ax_sec.annotate("2x Ø2.0 x 12.0 DEEP\nTC WELLS (z=4.5, 13.5)", xy=(14, 13.5), xytext=(15, 25),
                    arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7)
    ax_sec.annotate("5 MW/m² TARGET FACE", xy=(0, 22), xytext=(-10, 28.5),
                    arrowprops=dict(arrowstyle="->", lw=0.9, color="red"), fontsize=8, color="red", fontweight="bold")
    ax_sec.annotate("", xy=(-20, -4), xytext=(20, -4), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax_sec.text(0, -6.5, "40.0 ±0.10", ha="center", fontsize=8)
    ax_sec.annotate("", xy=(-14, 24), xytext=(14, 24), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax_sec.text(0, 25.0, "28.0 ±0.05 (W)", ha="center", fontsize=7.5)

    # --- 4. ENGINEERING NOTES, STACKUP & ISO TITLE BLOCK ---
    ax_tb = fig.add_axes([0.52, 0.06, 0.44, 0.38])
    ax_tb.set_xlim(0, 100)
    ax_tb.set_ylim(0, 100)
    ax_tb.axis("off")

    notes = [
        "GENERAL NOTES (ISO 8015 / ISO 2768-mK):",
        "1. ALL DIMENSIONS IN MILLIMETERS. GENERAL SURFACE ROUGHNESS: Ra 3.2 um.",
        "2. BASE FLANGE: CuCrZr (CW106C) SOLUTION ANNEALED & AGED.",
        "3. ARMOR TILE: PURE TUNGSTEN (ITER-GRADE W), VACUUM BRAZED TO CuCrZr.",
        "4. LEAK CHECK COOLING BORE AT 2.0 MPa HELIUM / HYDROSTATIC TEST.",
        "5. M6 FIXED-FASTENER STACKUP (D_min=6.50, d_max=6.00, t_flange=t_mate=0.10):",
        f"   Nominal radial clearance = {stackup.nominal_clearance_mm:.3f} mm | "
        f"Worst-Case = +{stackup.worst_case_min_clearance_mm:.3f} mm | "
        f"RSS = +{stackup.rss_min_clearance_mm:.3f} mm (PASS).",
    ]
    ax_tb.text(1, 96, "\n".join(notes), va="top", ha="left", fontsize=7.6, family="monospace", linespacing=1.45)

    # Title block box
    ax_tb.add_patch(Rectangle((0, 0), 100, 44, fill=False, ec="black", lw=1.4))
    ax_tb.plot([0, 100], [28, 28], "k-", lw=0.9)
    ax_tb.plot([0, 100], [14, 14], "k-", lw=0.9)
    ax_tb.plot([58, 58], [0, 44], "k-", lw=0.9)
    ax_tb.text(2, 39, "TITLE: WATER-COOLED W–CuCrZr HHF TEST FLANGE", fontsize=8.5, fontweight="bold")
    ax_tb.text(2, 32, "DWG NO: HHF-FLG-001-REV-A   |   ORIGINAL REFERENCE CAD", fontsize=7.5, family="monospace")
    ax_tb.text(60, 39, "SCALE: 1:1 (A3)", fontsize=7.5, family="monospace")
    ax_tb.text(60, 32, "UNITS: mm (ISO-E)", fontsize=7.5, family="monospace")
    ax_tb.text(2, 22, "DESIGN / FEA: Venkata Sai Pranav Regulagedda", fontsize=7.5, family="monospace")
    ax_tb.text(2, 16, "CAD KERNEL: OpenCASCADE (STEP AP214) + FEniCSx 3D FEA", fontsize=7.2, family="monospace")
    mass_str = (
        f"MASS: {mass_info['mass_total_g']:.1f} g (W: {mass_info['mass_tungsten_g']:.1f} g, CuCrZr: {mass_info['mass_cucrzr_g']:.1f} g)"
        if mass_info
        else "MASS: SEE CAD REPORT"
    )
    ax_tb.text(60, 22, "DATE: 2026-12-31", fontsize=7.5, family="monospace")
    ax_tb.text(60, 16, "STD: ISO 1101 / 2768-mK", fontsize=7.5, family="monospace")
    ax_tb.text(2, 6, mass_str, fontsize=7.5, family="monospace", fontweight="bold")
    ax_tb.text(60, 6, "STATUS: VERIFIED", fontsize=7.5, family="monospace", fontweight="bold")

    fig.savefig(pdf_path, dpi=200)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    return stackup
