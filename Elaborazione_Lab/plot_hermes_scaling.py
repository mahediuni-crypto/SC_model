"""Generate clean, readable figures for Section 2.2 (Hermes Ic(T, B) & T_cs(B, I)).

Reads the exact Hermes lift-factor table and analytical scaling law from
`data/materials.py` and saves two separate figures inside `Elaborazione_Lab/`:
  1. `hermes_lift_fit.png`    : Hermes table markers vs. 4-parameter analytical fit
  2. `hermes_tcs_surface.png` : Exact Newton-inverted T_cs(B, I_tape) curves
"""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.materials import HERMES_LIFT_FACTORS, HTSTape


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    tape = HTSTape(
        width=4e-3,
        thickness=65e-6,
        t_rebco=2.5e-6,
        t_copper=10e-6,
        t_substrate=40e-6,
        hermes_ic77_sf=120.0,
    )

    plt.rcParams.update({
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "legend.fontsize": 9.4,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    # =========================================================================
    # FIGURE 1: Hermes Data Book Lift Factors vs. 4-Parameter Analytical Fit
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7.4, 4.9), dpi=240)
    B_grid = np.linspace(0.0, 20.0, 300)
    temps = [4.2, 20.0, 30.0, 40.0, 50.0, 60.0, 77.3]
    colors = ["#003366", "#1F6FA8", "#2A8C6E", "#6CA644", "#D98A2B", "#C84B31", "#7A3E65"]
    markers = ["o", "s", "^", "D", "v", "P", "X"]

    for T_val, col, mk in zip(temps, colors, markers):
        table = HERMES_LIFT_FACTORS[T_val]
        B_pts = np.array(sorted(table.keys()), dtype=float)
        Ic_pts = tape.ic_scale_A * np.array([table[b] for b in B_pts], dtype=float)
        Ic_fit = tape.critical_current(T_val, B_grid)

        ax.semilogy(B_grid, Ic_fit, "-", color=col, lw=1.9)
        ax.semilogy(B_pts, Ic_pts, mk, color=col, ms=5.0, label=f"$T = {T_val:g}$ K")

    # Highlight 15 T design field and 8 T Hermes high-T limit
    ax.axvline(15.0, color="#222222", lw=1.3, ls="--")
    ax.text(15.25, 1650.0, "Design peak\n$B = 15$ T", fontsize=9.5, fontweight="bold", color="#222222", va="top")

    ax.axvspan(8.0, 20.0, color="#003366", alpha=0.05)
    ax.text(11.4, 1350.0, "Analytical extrapolation\nfor $T \\geq 30$ K, $B > 8$ T",
            fontsize=8.8, color="#003366", ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="#003366", alpha=0.88, lw=0.6, pad=2.5))

    # Mark 20 K, 15 T sizing reference
    ic_20_15 = float(tape.critical_current(20.0, 15.0))
    ax.plot(15.0, ic_20_15, "o", mfc="white", mec="#C84B31", mew=2.0, ms=8.0, zorder=6)
    ax.annotate(
        f"20 K, 15 T:\n$I_c = {ic_20_15:.1f}$ A/tape",
        xy=(15.0, ic_20_15), xytext=(9.2, 470.0),
        fontsize=9.3, fontweight="bold", color="#C84B31",
        arrowprops=dict(arrowstyle="->", color="#C84B31", lw=1.2),
    )

    ax.plot([], [], "k-", lw=1.8, label="Analytical fit (3.8% RMSE, $T\\leq 40$ K)")
    ax.plot([], [], "ko", ms=4.8, label="Hermes Data Book ($B \\parallel c$)")
    ax.set_xlabel("Perpendicular magnetic field $B$ ($B \\parallel c$) [T]")
    ax.set_ylabel(r"Single-tape critical current $I_c(T, B)$ [A]")
    ax.set_title("Hermes Data Book vs. 4-Parameter Analytical $I_c(T, B)$ Model")
    ax.set_xlim(-0.4, 20.5)
    ax.set_ylim(10.0, 2600.0)
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95, fontsize=8.3)

    fig.tight_layout()
    p1 = os.path.join(out_dir, "hermes_lift_fit.png")
    fig.savefig(p1, dpi=240)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Exact Newton-Inverted Current-Sharing Temperature T_cs(B, I)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7.4, 4.9), dpi=240)
    B_tcs = np.linspace(0.0, 20.0, 300)
    I_nom = 50000.0 / 304.0  # 164.47 A/tape in the 4x76 reference CICC

    curves = [
        (100.0, "#2A8C6E", "--", "100 A/tape (low load)"),
        (I_nom, "#003366", "-", f"{I_nom:.1f} A/tape (50 kA / 304 tapes, nominal)"),
        (200.0, "#D98A2B", "-.", "200 A/tape"),
        (250.0, "#C84B31", ":", "250 A/tape (high load)"),
    ]
    for cur, col, ls, lbl in curves:
        tcs_vals = tape.current_sharing_temperature(B_tcs, cur)
        lw = 2.6 if abs(cur - I_nom) < 1e-6 else 1.8
        ax.plot(B_tcs, tcs_vals, ls, color=col, lw=lw, label=lbl)

    # Mark nominal peak-field operating point (B = 14.993 T, T_cs = 20.13 K)
    B_pk = 14.993
    tcs_pk = float(tape.current_sharing_temperature(B_pk, I_nom))
    ax.axvline(B_pk, color="#444444", lw=1.1, ls=":")
    ax.plot(B_pk, tcs_pk, "o", color="#C84B31", ms=8.0, zorder=6)
    ax.annotate(
        f"Peak field ($B = {B_pk:.2f}$ T)\n$T_{{cs}} = {tcs_pk:.2f}$ K",
        xy=(B_pk, tcs_pk), xytext=(9.6, 46.5),
        fontsize=9.6, fontweight="bold", color="#003366",
        arrowprops=dict(arrowstyle="->", color="#003366", lw=1.2),
    )

    # Show 5 K margin band below T_cs at B_pk
    ax.annotate(
        "", xy=(B_pk, tcs_pk - 5.0), xytext=(B_pk, tcs_pk),
        arrowprops=dict(arrowstyle="<->", color="#C84B31", lw=1.6),
    )
    ax.annotate(
        r"Required $\Delta T_{cs} \geq 5$ K" + f"\n($T_s \\leq {tcs_pk-5.0:.1f}$ K)",
        xy=(B_pk + 0.10, tcs_pk - 2.8), xytext=(15.7, 25.0),
        fontsize=9.0, color="#C84B31", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#C84B31", lw=1.1),
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
    )

    ax.set_xlabel("Magnetic field $B$ [T]")
    ax.set_ylabel(r"Current-sharing temperature $T_{cs}(B, I_{\mathrm{tape}})$ [K]")
    ax.set_title(r"Inverted Current-Sharing Temperature $T_{cs}(B, I_{\mathrm{tape}})$")
    ax.set_xlim(0.0, 20.0)
    ax.set_ylim(0.0, 82.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9.0)

    fig.tight_layout()
    p2 = os.path.join(out_dir, "hermes_tcs_surface.png")
    fig.savefig(p2, dpi=240)
    plt.close(fig)

    print(f"Saved: {p1}")
    print(f"Saved: {p2}")


if __name__ == "__main__":
    main()
