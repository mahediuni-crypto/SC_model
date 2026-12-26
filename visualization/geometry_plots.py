"""Geometry visualization functions."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.conductors import StackedSlotCable
from data.coils import Solenoid


def plot_cable_cross_section(cable, ax=None):
    """Plot cable cross-section for CICC or stacked-slot assemblies."""
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(4, 4))

    if isinstance(cable, StackedSlotCable):
        s_mm = 1e3
        # Circular SS jacket
        ax.add_patch(plt.Circle((0, 0), cable.jacket_outer_radius * s_mm,
                                fc="#2e2e2e", ec="silver", lw=1.5,
                                label="SS jacket"))

        # Copper former
        ax.add_patch(plt.Circle((0, 0), cable.former_outer_radius * s_mm,
                                fc="#B5B5B5", alpha=0.55, ec='#888888', lw=1.2,
                                label=f"{cable.former_material} former"))

        # Central helium channel
        ax.add_patch(plt.Circle((0, 0), cable.helium_radius * s_mm,
                                fc="#3399FF", alpha=0.75, ec='#1166CC', lw=0.8,
                                label="He channel"))
        ax.text(0, 0, "He", ha='center', va='center',
                fontsize=7.5, color='white', fontweight='bold')

        # HTS stacks are radial petals: their long axis points away from He.
        tangential_width = cable.stack.width * s_mm
        radial_height = cable.stack.height * s_mm
        for i, (cx, cy, theta) in enumerate(cable.stack_geometry):
            rect = mpatches.Rectangle(
                (cx * s_mm - tangential_width / 2, cy * s_mm - radial_height / 2),
                tangential_width,
                radial_height,
                angle=np.degrees(theta + np.pi / 2),
                rotation_point="center",
                fc="#FFCC44", ec="#996600", lw=0.8,
                label="HTS stack" if i == 0 else "")
            ax.add_patch(rect)

        xlim = cable.jacket_outer_radius * s_mm * 1.15
        ax.set_xlim(-xlim, xlim)
        ax.set_ylim(-xlim, xlim)
        ax.set_aspect('equal')
        ax.set_title(
            f"VIPER-like CICC cross-section\n"
            f"({cable.N_slots} slots × {cable.stack.N_tapes} tapes = "
            f"{cable.N_slots * cable.stack.N_tapes} tapes, OD={cable.jacket_outer_diameter*1e3:.1f} mm)",
            fontsize=9.5,
        )
        ax.legend(loc='upper right', fontsize=7.5, framealpha=0.88)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.grid(alpha=0.2)
        # Add scale bar
        scale_length = 5.0  # 5 mm
        ax.plot([-xlim + 1.0, -xlim + 1.0 + scale_length], [-xlim + 1.2, -xlim + 1.2], 'k-', lw=2)
        ax.text(-xlim + 1.0 + scale_length / 2, -xlim + 1.8, f'{scale_length:.0f} mm',
                ha='center', va='bottom', fontsize=8)
        if standalone:
            plt.tight_layout(); plt.show()
        return ax

    s = cable.conduit_side
    jk = cable.jacket_thick
    r_avail = s / 2 - jk

    ax.add_patch(plt.Rectangle((-s/2, -s/2), s, s,
                                fc="#2e2e2e", ec="silver", lw=1.5,
                                label="SS jacket"))

    r_he = r_avail * 0.28
    ax.add_patch(plt.Circle((0, 0), r_he,
                              fc="#3399FF", alpha=0.7, ec='#1166CC', lw=0.8,
                              label="He channel"))
    ax.text(0, 0, "He", ha='center', va='center',
            fontsize=7, color='white', fontweight='bold')

    r_tape = r_avail * 0.62
    w = cable.tape.width
    t = cable.tape.thickness * 4
    w = min(w, r_avail * 0.9)

    angles = np.linspace(0, 2*np.pi, cable.N_tapes, endpoint=False)
    for i, theta in enumerate(angles):
        cx = r_tape * np.cos(theta)
        cy = r_tape * np.sin(theta)
        half_w = w / 2
        half_t = t / 2
        corners_local = np.array([
            [-half_w, -half_t],
            [ half_w, -half_t],
            [ half_w,  half_t],
            [-half_w,  half_t],
        ])
        rot = np.array([[np.cos(theta + np.pi/2), -np.sin(theta + np.pi/2)],
                        [np.sin(theta + np.pi/2),  np.cos(theta + np.pi/2)]])
        corners = corners_local @ rot.T + [cx, cy]
        ax.add_patch(plt.Polygon(corners, fc="#FFCC44", ec="#996600", lw=0.8,
                                  label="HTS tape" if i == 0 else ""))

    ax.set_xlim(-s * 0.62, s * 0.62)
    ax.set_ylim(-s * 0.62, s * 0.62)
    ax.set_aspect('equal')
    ax.set_title(f"CICC cross-section\n"
                 f"({cable.N_tapes} HTS tapes, "
                 f"{cable.conduit_side*1e3:.0f} mm conduit)", fontsize=9)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.7)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.grid(alpha=0.15)
    if standalone:
        plt.tight_layout(); plt.show()
    return ax


def plot_solenoid_cross_section(sol: Solenoid, ax=None, double_pancake=None):
    """Plot solenoid r-z cross-section with dimensions and highlighted equatorial double pancake."""
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(5.5, 7))

    d = sol.cable.conduit_side
    dp_indices = set(double_pancake.turn_indices) if double_pancake is not None else set()
    if not dp_indices and sol.layers:
        unique_z = sorted({round(lay.z_center, 10) for lay in sol.layers}, key=abs)
        eq_z = set(unique_z[:2])
        dp_indices = {
            idx for idx, lay in enumerate(sol.layers) if round(lay.z_center, 10) in eq_z
        }

    added_turn_label = False
    added_dp_label = False
    for idx, lay in enumerate(sol.layers):
        is_dp = idx in dp_indices
        fc = "#EF4444" if is_dp else "#FFCC44"
        ec = "#7F1D1D" if is_dp else "#996600"
        lw = 0.7 if is_dp else 0.4
        label = None
        if is_dp and not added_dp_label:
            label = "Equatorial double pancake"
            added_dp_label = True
        elif not is_dp and not added_turn_label:
            label = "CICC turns"
            added_turn_label = True
        ax.add_patch(plt.Rectangle(
            (lay.r_center - d / 2, lay.z_center - d / 2), d, d,
            fc=fc, ec=ec, lw=lw, alpha=0.92, label=label))

    x_max = sol.r_outer * 1.38
    ax.axhspan(-sol.height / 2, sol.height / 2,
               xmin=0, xmax=sol.r_inner / x_max,
               fc="#3399FF", alpha=0.14, label=f"Clear bore (r_in={sol.r_inner*100:.0f} cm)")
    ax.axvline(0, color='gray', lw=0.9, ls='--', label='Symmetry axis')

    ax.set_xlim(0, x_max)
    ax.set_ylim(-sol.height * 0.76, sol.height * 0.74)
    ax.set_xlabel("r (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(
        f"Solenoid r-z cross-section\n"
        f"Nr={sol.n_radial} radial × Nz={sol.n_axial} axial = {sol.total_turns} turns",
        fontsize=9.5,
    )
    ax.set_aspect('equal')
    ax.legend(fontsize=7.5, loc='upper right', framealpha=0.9)
    ax.grid(alpha=0.18)

    # Radial build annotation (bottom, with generous margin so it is never clipped)
    y_ann = -sol.height / 2 - sol.height * 0.11
    ax.annotate('', xy=(sol.r_outer, y_ann), xytext=(sol.r_inner, y_ann),
                arrowprops=dict(arrowstyle='<->', color='#DC2626', lw=1.3))
    ax.text((sol.r_inner + sol.r_outer) / 2, y_ann - sol.height * 0.045,
            f"Δr = {(sol.r_outer - sol.r_inner)*100:.1f} cm\n(r_out = {sol.r_outer*100:.1f} cm)",
            ha='center', va='top', fontsize=8, color='#DC2626')

    # Bore radius annotation (bottom-left)
    ax.annotate('', xy=(sol.r_inner, y_ann), xytext=(0.0, y_ann),
                arrowprops=dict(arrowstyle='<->', color='#1D4ED8', lw=1.1))
    ax.text(sol.r_inner / 2, y_ann - sol.height * 0.045,
            f"r_in = {sol.r_inner*100:.0f} cm",
            ha='center', va='top', fontsize=8, color='#1D4ED8')

    # Axial height annotation (right of winding)
    x_ann = sol.r_outer + (x_max - sol.r_outer) * 0.30
    ax.annotate('', xy=(x_ann, sol.height / 2), xytext=(x_ann, -sol.height / 2),
                arrowprops=dict(arrowstyle='<->', color='#111827', lw=1.2))
    ax.text(x_ann + (x_max - sol.r_outer) * 0.08, 0.0,
            f"H = {sol.height*100:.1f} cm",
            ha='left', va='center', rotation=90, fontsize=8.5, color='#111827')

    if standalone:
        plt.tight_layout(); plt.show()
    return ax


def plot_geometry_overview(sol: Solenoid, cable, double_pancake=None):
    """Plot combined geometry overview."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.suptitle("Solenoid & CICC Geometry Overview", fontsize=13.5, fontweight='bold')
    plot_cable_cross_section(cable, ax=ax1)
    plot_solenoid_cross_section(sol, ax=ax2, double_pancake=double_pancake)
    plt.tight_layout()
    plt.savefig("solenoid_geometry.png", dpi=160, bbox_inches='tight')
    plt.show()
    print("Saved: solenoid_geometry.png")