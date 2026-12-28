"""Magnetic field visualization functions."""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.coils import Solenoid
from data.solutions import MagneticFieldSolution
from solvers.conductor_field import ConductorFieldSolution
from solvers.magnetic_field import BFieldSolver
from geometry.double_pancake import DoublePancake


def plot_bfield(
    sol: MagneticFieldSolution,
    solenoid: Solenoid,
    conductor_field: ConductorFieldSolution | None = None,
    target_field_T: float = 15.0,
):
    """Plot a 2x2 magnetic-field summary (2D map, conductor distribution, radial & axial cuts)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))
    fig.suptitle("Solenoid Magnetic Field Diagnostics  B(r, z)", fontsize=14, fontweight='bold')

    R2d, Z2d = np.meshgrid(sol.r, sol.z, indexing='ij')
    z_min_cm, z_max_cm = float(sol.z[0] * 100), float(sol.z[-1] * 100)
    r_max_cm = float(sol.r[-1] * 100)
    r_in_cm = solenoid.r_inner * 100
    r_out_cm = solenoid.r_outer * 100
    half_h_cm = solenoid.height / 2 * 100

    # ------------------------------------------------------------------
    # Panel (0, 0): 2D background |B| magnitude and field lines
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    bmag_max = float(np.nanmax(sol.Bmag))
    bmag_levels = np.linspace(0.0, max(bmag_max, 1e-6), 41)
    cm = ax.contourf(Z2d * 100, R2d * 100, sol.Bmag, levels=bmag_levels, cmap='plasma')
    plt.colorbar(cm, ax=ax, label='|B| (T)', shrink=0.92)
    ax.streamplot(
        sol.z * 100,
        sol.r * 100,
        sol.Bz,
        sol.Br,
        color='white',
        density=1.0,
        linewidth=0.65,
        arrowsize=0.8,
    )
    ax.add_patch(plt.Rectangle(
        (-half_h_cm, r_in_cm),
        solenoid.height * 100,
        r_out_cm - r_in_cm,
        fc='none', ec='cyan', lw=1.6, ls='--', label='Winding',
    ))
    if conductor_field is not None and conductor_field.samples:
        peak = conductor_field.peak
        ax.scatter(
            peak.z_m * 100, peak.r_m * 100, marker="*", s=160,
            c="white", edgecolors="black", linewidths=0.8, zorder=5,
            label=f"Coupled peak ({peak.Bmag_T:.2f} T)",
        )
    ax.set_xlim(z_min_cm, z_max_cm)
    ax.set_ylim(0.0, r_max_cm)
    ax.set_xlabel("z (cm)")
    ax.set_ylabel("r (cm)")
    ax.set_title("Background |B| map & field lines")
    ax.legend(fontsize=8.5, loc='upper right', framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel (0, 1): Coupled conductor |B| vs r colored by |z| (or Br map fallback)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    if conductor_field is not None and conductor_field.samples:
        r_samples_cm = np.array([s.r_m * 100.0 for s in conductor_field.samples])
        abs_z_samples_cm = np.array([abs(s.z_m) * 100.0 for s in conductor_field.samples])
        bmag_samples_T = np.array([s.Bmag_T for s in conductor_field.samples])

        # Draw higher-|z| (end) samples first so equatorial midplane points remain visible on top
        order = np.argsort(-abs_z_samples_cm)
        sc = ax.scatter(
            r_samples_cm[order],
            bmag_samples_T[order],
            c=abs_z_samples_cm[order],
            cmap='viridis_r',
            s=8,
            alpha=0.65,
            edgecolors='none',
            rasterized=True,
        )
        plt.colorbar(sc, ax=ax, label='|z| from midplane (cm)', shrink=0.92)

        peak = conductor_field.peak
        ax.axhline(
            target_field_T, color='#DC2626', ls='--', lw=1.4,
            label=f"Conductor limit ({target_field_T:g} T)",
        )
        ax.scatter(
            peak.r_m * 100.0, peak.Bmag_T, marker="*", s=180,
            c="#FFD166", edgecolors="black", linewidths=0.9, zorder=6,
            label=f"Coupled peak ({peak.Bmag_T:.2f} T at r={peak.r_m*100:.1f} cm)",
        )
        r_pad = max(1.0, 0.06 * (r_out_cm - r_in_cm))
        ax.set_xlim(r_in_cm - r_pad, r_out_cm + r_pad)
        ax.set_ylim(0.0, max(target_field_T, peak.Bmag_T) + 1.2)
        ax.set_xlabel("r (cm)")
        ax.set_ylabel("Coupled |B| on HTS stacks (T)")
        ax.set_title("Conductor field distribution vs radius (incl. self-field)")
        ax.legend(fontsize=8.5, loc='upper right', framealpha=0.9)
        ax.grid(alpha=0.3)
    else:
        br_max = float(np.nanmax(np.abs(sol.Br)))
        br_max = max(br_max, 1e-6)
        cm2 = ax.contourf(
            Z2d * 100, R2d * 100, sol.Br,
            levels=np.linspace(-br_max, br_max, 41), cmap='RdBu_r',
        )
        plt.colorbar(cm2, ax=ax, label='Br (T)', shrink=0.92)
        ax.add_patch(plt.Rectangle(
            (-half_h_cm, r_in_cm),
            solenoid.height * 100,
            r_out_cm - r_in_cm,
            fc='none', ec='black', lw=1.4, ls='--', label='Winding',
        ))
        ax.set_xlim(z_min_cm, z_max_cm)
        ax.set_ylim(0.0, r_max_cm)
        ax.set_xlabel("z (cm)")
        ax.set_ylabel("r (cm)")
        ax.set_title("Background radial field Br (fringing)")
        ax.legend(fontsize=8.5, loc='upper right', framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel (1, 0): Radial profile Bz(r) at equatorial plane z = 0
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    r_profile = np.linspace(0.0, sol.r[-1], 300)
    field_solver = BFieldSolver(solenoid) if solenoid.layers else None
    if field_solver is not None:
        _, Bz_radial = field_solver.field_at_points(
            r_profile,
            np.zeros_like(r_profile),
        )
    else:
        r_profile = sol.r
        z0_idx = int(np.argmin(np.abs(sol.z)))
        Bz_radial = sol.Bz[:, z0_idx]

    ax.axvspan(r_in_cm, r_out_cm, alpha=0.12, color='steelblue', label='Winding span')
    ax.axhline(0.0, color='black', ls=':', lw=1.0, alpha=0.7)
    ax.axhline(
        target_field_T, color='gray', ls='--', lw=1.2,
        label=f"Conductor limit ({target_field_T:g} T)",
    )
    ax.plot(
        r_profile * 100, Bz_radial, color='#1D4ED8', lw=2.0,
        label=(
            f"Bz(r, z=0) [axis {Bz_radial[0]:.2f} T, "
            f"max {Bz_radial.max():.2f} T, min {Bz_radial.min():.2f} T]"
        ),
    )
    peak_y_rad = max(target_field_T, float(Bz_radial.max()))
    if conductor_field is not None and conductor_field.samples:
        peak = conductor_field.peak
        peak_y_rad = max(peak_y_rad, peak.Bmag_T)
        ax.scatter(
            peak.r_m * 100, peak.Bmag_T, marker="*", s=160,
            c="#FFD166", edgecolors="black", linewidths=0.8, zorder=5,
            label=f"Coupled conductor peak ({peak.Bmag_T:.2f} T)",
        )
    ax.set_xlim(0.0, r_max_cm)
    ax.set_ylim(min(-1.0, float(Bz_radial.min()) - 1.0), peak_y_rad + 1.4)
    ax.set_xlabel("r (cm)")
    ax.set_ylabel("Axial field Bz (T)")
    ax.set_title("Equatorial radial profile Bz(r, z=0)")
    ax.legend(fontsize=8.0, loc='upper right', framealpha=0.9)
    ax.grid(alpha=0.3)

    # ------------------------------------------------------------------
    # Panel (1, 1): Axial profile Bz(z) (symmetry axis vs inner bore)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    z_profile = np.linspace(sol.z[0], sol.z[-1], 240)
    if field_solver is not None:
        _, Bz_inner = field_solver.field_at_points(
            np.full_like(z_profile, solenoid.r_inner),
            z_profile,
        )
        _, Bz_axis_fine = field_solver.field_at_points(
            np.zeros_like(z_profile),
            z_profile,
        )
    else:
        z_profile = sol.z
        Bz_axis_fine = sol.Bz[0, :]
        r_inner_idx = int(np.argmin(np.abs(sol.r - solenoid.r_inner)))
        Bz_inner = sol.Bz[r_inner_idx, :]

    ax.axvspan(-half_h_cm, half_h_cm, alpha=0.12, color='steelblue', label='Winding span')
    ax.plot(
        z_profile * 100, Bz_inner, color='#1D4ED8', lw=2.0,
        label=f"Bz inner bore (r={r_in_cm:.0f} cm, max {Bz_inner.max():.2f} T)",
    )
    ax.plot(
        z_profile * 100, Bz_axis_fine, color='#FF6B35', lw=2.0,
        label=f"Bz on axis (r=0, max {Bz_axis_fine.max():.2f} T)",
    )
    ax.axhline(
        target_field_T, color='gray', ls='--', lw=1.2,
        label=f"Conductor limit ({target_field_T:g} T)",
    )
    peak_y = max(target_field_T, float(Bz_inner.max()))
    if conductor_field is not None and conductor_field.samples:
        peak = conductor_field.peak
        peak_y = max(peak_y, peak.Bmag_T)
        ax.scatter(
            peak.z_m * 100, peak.Bmag_T, marker="*", s=160,
            c="#FFD166", edgecolors="black", linewidths=0.8, zorder=5,
            label=f"Coupled conductor peak ({peak.Bmag_T:.2f} T)",
        )
    ax.set_xlim(z_min_cm, z_max_cm)
    y_min = min(float(Bz_axis_fine.min()), float(Bz_inner.min()))
    ax.set_ylim(max(0.0, y_min - 1.0), peak_y + 1.4)
    ax.set_xlabel("z (cm)")
    ax.set_ylabel("Axial field Bz (T)")
    ax.set_title("Axial field profile Bz(z) (axis vs inner bore)")
    ax.legend(fontsize=8.0, loc='lower center', framealpha=0.9)
    ax.grid(alpha=0.3)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    plt.savefig("solenoid_bfield.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: solenoid_bfield.png")

    # Also export 4 large, zoomed standalone panels for the LaTeX report.
    save_bfield_panels(
        sol=sol,
        solenoid=solenoid,
        conductor_field=conductor_field,
        target_field_T=target_field_T,
        out_dir=os.path.join("REPORT", "figures"),
    )


def save_bfield_panels(
    sol: MagneticFieldSolution,
    solenoid: Solenoid,
    conductor_field: ConductorFieldSolution | None = None,
    target_field_T: float = 15.0,
    out_dir: str = os.path.join("REPORT", "figures"),
) -> None:
    """Save the four magnetic-field diagnostics as separate zoomed report figures."""
    os.makedirs(out_dir, exist_ok=True)

    R2d, Z2d = np.meshgrid(sol.r, sol.z, indexing='ij')
    z_min_cm, z_max_cm = float(sol.z[0] * 100), float(sol.z[-1] * 100)
    r_max_cm = float(sol.r[-1] * 100)
    r_in_cm = solenoid.r_inner * 100
    r_out_cm = solenoid.r_outer * 100
    half_h_cm = solenoid.height / 2 * 100

    field_solver = BFieldSolver(solenoid) if solenoid.layers else None

    rc_overrides = {
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
    }

    with plt.rc_context(rc_overrides):
        # 1. 2D background |B| map & field lines
        fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=240)
        bmag_max = float(np.nanmax(sol.Bmag))
        bmag_levels = np.linspace(0.0, max(bmag_max, 1e-6), 41)
        cm = ax.contourf(Z2d * 100, R2d * 100, sol.Bmag, levels=bmag_levels, cmap='plasma')
        cbar = fig.colorbar(cm, ax=ax, shrink=0.94)
        cbar.set_label(r'Background $|B|$ [T]')
        ax.streamplot(
            sol.z * 100, sol.r * 100, sol.Bz, sol.Br,
            color='white', density=1.05, linewidth=0.75, arrowsize=0.9,
        )
        ax.add_patch(plt.Rectangle(
            (-half_h_cm, r_in_cm), solenoid.height * 100, r_out_cm - r_in_cm,
            fc='none', ec='cyan', lw=1.8, ls='--', label='Winding cross-section',
        ))
        if conductor_field is not None and conductor_field.samples:
            peak = conductor_field.peak
            ax.scatter(
                peak.z_m * 100, peak.r_m * 100, marker="*", s=220,
                c="white", edgecolors="black", linewidths=0.9, zorder=5,
                label=f"Coupled peak ({peak.Bmag_T:.2f} T)",
            )
        ax.set_xlim(z_min_cm, z_max_cm)
        ax.set_ylim(0.0, r_max_cm)
        ax.set_xlabel("Axial coordinate $z$ [cm]")
        ax.set_ylabel("Radial coordinate $r$ [cm]")
        ax.set_title(r"Background Solenoid $|B|(r, z)$ Map and Field Lines")
        ax.legend(loc='upper right', framealpha=0.93)
        fig.tight_layout()
        p1 = os.path.join(out_dir, "bfield_map_2d.png")
        fig.savefig(p1, dpi=240, bbox_inches='tight')
        plt.close(fig)

        # 2. Coupled conductor |B| vs r across all 342 turns
        if conductor_field is not None and conductor_field.samples:
            fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=240)
            r_samples_cm = np.array([s.r_m * 100.0 for s in conductor_field.samples])
            abs_z_samples_cm = np.array([abs(s.z_m) * 100.0 for s in conductor_field.samples])
            bmag_samples_T = np.array([s.Bmag_T for s in conductor_field.samples])
            order = np.argsort(-abs_z_samples_cm)
            sc = ax.scatter(
                r_samples_cm[order], bmag_samples_T[order],
                c=abs_z_samples_cm[order], cmap='viridis_r',
                s=11, alpha=0.68, edgecolors='none', rasterized=True,
            )
            cbar = fig.colorbar(sc, ax=ax, shrink=0.94)
            cbar.set_label(r'$|z|$ from mid-plane [cm]')
            peak = conductor_field.peak
            ax.axhline(
                target_field_T, color='#DC2626', ls='--', lw=1.6,
                label=f"Conductor limit ({target_field_T:g} T)",
            )
            ax.scatter(
                peak.r_m * 100.0, peak.Bmag_T, marker="*", s=240,
                c="#FFD166", edgecolors="black", linewidths=1.0, zorder=6,
                label=f"Coupled peak ({peak.Bmag_T:.2f} T at $r={peak.r_m*100:.1f}$ cm)",
            )
            r_pad = max(1.0, 0.06 * (r_out_cm - r_in_cm))
            ax.set_xlim(r_in_cm - r_pad, r_out_cm + r_pad)
            ax.set_ylim(0.0, max(target_field_T, peak.Bmag_T) + 1.3)
            ax.set_xlabel("Radial coordinate $r$ [cm]")
            ax.set_ylabel(r"Coupled $|B|$ on HTS stacks [T]")
            ax.set_title("Coupled Conductor Field Distribution vs. Radius (Incl. Self-Field)")
            ax.legend(loc='upper right', framealpha=0.94)
            ax.grid(alpha=0.3, ls='--')
            fig.tight_layout()
            p2 = os.path.join(out_dir, "bfield_conductor_vs_r.png")
            fig.savefig(p2, dpi=240, bbox_inches='tight')
            plt.close(fig)

        # 3. Equatorial radial profile Bz(r, z = 0)
        fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=240)
        r_profile = np.linspace(0.0, sol.r[-1], 300)
        if field_solver is not None:
            _, Bz_radial = field_solver.field_at_points(r_profile, np.zeros_like(r_profile))
        else:
            r_profile = sol.r
            z0_idx = int(np.argmin(np.abs(sol.z)))
            Bz_radial = sol.Bz[:, z0_idx]

        ax.axvspan(r_in_cm, r_out_cm, alpha=0.14, color='#003366', label='Winding radial span')
        ax.axhline(0.0, color='black', ls=':', lw=1.1, alpha=0.75)
        ax.axhline(
            target_field_T, color='#606870', ls='--', lw=1.4,
            label=f"Conductor limit ({target_field_T:g} T)",
        )
        ax.plot(
            r_profile * 100, Bz_radial, color='#003366', lw=2.3,
            label=(
                f"$B_z(r, 0)$ [axis {Bz_radial[0]:.2f} T, "
                f"max {Bz_radial.max():.2f} T, min {Bz_radial.min():.2f} T]"
            ),
        )
        peak_y_rad = max(target_field_T, float(Bz_radial.max()))
        if conductor_field is not None and conductor_field.samples:
            peak = conductor_field.peak
            peak_y_rad = max(peak_y_rad, peak.Bmag_T)
            ax.scatter(
                peak.r_m * 100, peak.Bmag_T, marker="*", s=220,
                c="#FFD166", edgecolors="black", linewidths=0.9, zorder=5,
                label=f"Coupled conductor peak ({peak.Bmag_T:.2f} T)",
            )
        ax.set_xlim(0.0, r_max_cm)
        ax.set_ylim(min(-1.0, float(Bz_radial.min()) - 1.2), peak_y_rad + 1.5)
        ax.set_xlabel("Radial coordinate $r$ [cm]")
        ax.set_ylabel(r"Axial magnetic field $B_z$ [T]")
        ax.set_title(r"Equatorial Radial Field Profile $B_z(r, z = 0)$")
        ax.legend(loc='upper right', framealpha=0.94, fontsize=9.0)
        ax.grid(alpha=0.3, ls='--')
        fig.tight_layout()
        p3 = os.path.join(out_dir, "bfield_radial_cut.png")
        fig.savefig(p3, dpi=240, bbox_inches='tight')
        plt.close(fig)

        # 4. Axial field profile Bz(z): symmetry axis vs. inner bore
        fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=240)
        z_profile = np.linspace(sol.z[0], sol.z[-1], 240)
        if field_solver is not None:
            _, Bz_inner = field_solver.field_at_points(np.full_like(z_profile, solenoid.r_inner), z_profile)
            _, Bz_axis_fine = field_solver.field_at_points(np.zeros_like(z_profile), z_profile)
        else:
            z_profile = sol.z
            Bz_axis_fine = sol.Bz[0, :]
            r_inner_idx = int(np.argmin(np.abs(sol.r - solenoid.r_inner)))
            Bz_inner = sol.Bz[r_inner_idx, :]

        ax.axvspan(-half_h_cm, half_h_cm, alpha=0.14, color='#003366', label='Winding axial span')
        ax.plot(
            z_profile * 100, Bz_inner, color='#003366', lw=2.3,
            label=f"$B_z$ inner bore ($r={r_in_cm:.0f}$ cm, max {Bz_inner.max():.2f} T)",
        )
        ax.plot(
            z_profile * 100, Bz_axis_fine, color='#C84B31', lw=2.3,
            label=f"$B_z$ on axis ($r=0$, max {Bz_axis_fine.max():.2f} T)",
        )
        ax.axhline(
            target_field_T, color='#606870', ls='--', lw=1.4,
            label=f"Conductor limit ({target_field_T:g} T)",
        )
        peak_y = max(target_field_T, float(Bz_inner.max()))
        if conductor_field is not None and conductor_field.samples:
            peak = conductor_field.peak
            peak_y = max(peak_y, peak.Bmag_T)
            ax.scatter(
                peak.z_m * 100, peak.Bmag_T, marker="*", s=220,
                c="#FFD166", edgecolors="black", linewidths=0.9, zorder=5,
                label=f"Coupled conductor peak ({peak.Bmag_T:.2f} T)",
            )
        ax.set_xlim(z_min_cm, z_max_cm)
        y_min = min(float(Bz_axis_fine.min()), float(Bz_inner.min()))
        ax.set_ylim(max(0.0, y_min - 1.2), peak_y + 1.5)
        ax.set_xlabel("Axial coordinate $z$ [cm]")
        ax.set_ylabel(r"Axial magnetic field $B_z$ [T]")
        ax.set_title(r"Axial Field Profile $B_z(z)$: Symmetry Axis vs. Inner Bore")
        ax.legend(loc='lower center', framealpha=0.94, fontsize=9.0)
        ax.grid(alpha=0.3, ls='--')
        fig.tight_layout()
        p4 = os.path.join(out_dir, "bfield_axial_cut.png")
        fig.savefig(p4, dpi=240, bbox_inches='tight')
        plt.close(fig)

    print(f"Saved 4 standalone B-field panels in: {out_dir}")


def plot_double_pancake_field(
    field: ConductorFieldSolution,
    double_pancake: DoublePancake,
) -> None:
    """Plot one field summary cell for each CICC in the 2-by-radial DP layout."""
    solenoid = double_pancake.solenoid
    radial_turns = sorted(
        double_pancake.turn_indices,
        key=lambda index: solenoid.layers[index].r_center,
    )
    radial_count = solenoid.n_radial
    if len(radial_turns) != 2 * radial_count:
        raise ValueError(
            f"Expected two complete rows of {radial_count} CICC turns, "
            f"found {len(radial_turns)} turns"
        )

    layer_z = sorted({turn.z_center for turn in solenoid.layers})
    z_to_layer = {z: index + 1 for index, z in enumerate(layer_z)}
    rows = sorted(
        double_pancake.pancake_z_positions_m,
        key=lambda z: z_to_layer[min(layer_z, key=lambda value: abs(value - z))],
    )
    field_matrix = np.empty((2, radial_count))
    peak_by_cell = {}
    for row_index, z_position in enumerate(rows):
        row_turns = sorted(
            (
                index for index in double_pancake.turn_indices
                if np.isclose(solenoid.layers[index].z_center, z_position, atol=1e-10, rtol=0.0)
            ),
            key=lambda index: solenoid.layers[index].r_center,
        )
        if len(row_turns) != radial_count:
            raise ValueError("An equatorial pancake row does not contain all radial CICC turns")
        for radial_index, turn_index in enumerate(row_turns):
            turn_samples = field.samples_for_turn(turn_index)
            cell_peak = max(turn_samples, key=lambda sample: sample.Bmag_T)
            field_matrix[row_index, radial_index] = cell_peak.Bmag_T
            peak_by_cell[(row_index, radial_index)] = cell_peak

    fig, ax = plt.subplots(figsize=(12, 4.8))
    image = ax.imshow(
        field_matrix,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="plasma",
        extent=(-0.5, radial_count - 0.5, 1.5, -0.5),
        vmin=float(np.min(field_matrix)),
        vmax=float(np.max(field_matrix)),
    )
    plt.colorbar(image, ax=ax, label="Maximum sampled combined |B| within CICC (T)")
    ax.set_xticks(np.arange(radial_count + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(3) - 0.5, minor=True)
    ax.grid(which="minor", color="black", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    peak = field.peak
    peak_cell = next(
        cell for cell, sample in peak_by_cell.items() if sample is peak
    )
    ax.add_patch(plt.Rectangle(
        (peak_cell[1] - 0.48, peak_cell[0] - 0.48),
        0.96,
        0.96,
        fill=False,
        edgecolor="cyan",
        linewidth=2.5,
    ))
    for row_index in range(2):
        for radial_index in range(radial_count):
            cicc_number = row_index * radial_count + radial_index + 1
            value = field_matrix[row_index, radial_index]
            ax.text(
                radial_index,
                row_index,
                f"CICC {cicc_number:02d}\n{value:.2f} T",
                ha="center",
                va="center",
                fontsize=8,
                color="white",
                bbox={"boxstyle": "round,pad=0.15", "fc": "black", "alpha": 0.45},
            )
    layer_numbers = [z_to_layer[min(layer_z, key=lambda value: abs(value - z))] for z in rows]
    ax.set_xticks(np.arange(radial_count), [str(index + 1) for index in range(radial_count)])
    ax.set_yticks([0, 1], [f"Axial layer {layer}" for layer in layer_numbers])
    ax.set_xlabel("Radial CICC position (inner radius to outer radius)")
    ax.set_ylabel("Double-pancake axial row")
    ax.set_title(
        f"Equatorial double pancake: {radial_count} radial CICC × 2 axial rows\n"
        "Each square is one CICC cross-section; color/value is its local sampled peak field"
    )
    fig.tight_layout()
    fig.savefig("double_pancake_field.png", dpi=160, bbox_inches="tight")
    plt.show()
    print("Saved: double_pancake_field.png")