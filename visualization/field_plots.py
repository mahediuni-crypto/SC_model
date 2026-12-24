"""Magnetic field visualization functions."""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.coils import Solenoid
from data.solutions import MagneticFieldSolution
from solvers.conductor_field import ConductorFieldSolution
from geometry.double_pancake import DoublePancake


def plot_bfield(
    sol: MagneticFieldSolution,
    solenoid: Solenoid,
    conductor_field: ConductorFieldSolution | None = None,
):
    """Plot magnetic field solution."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Magnetic Field  B(r, z)", fontsize=13, fontweight='bold')

    R2d, Z2d = np.meshgrid(sol.r, sol.z, indexing='ij')

    ax = axes[0]
    cm = ax.contourf(Z2d*100, R2d*100, sol.Bmag, levels=40, cmap='plasma')
    plt.colorbar(cm, ax=ax, label='|B| (T)', shrink=0.85)
    ax.streamplot(sol.z*100, sol.r*100,
                  sol.Bz, sol.Br,
                  color='white', density=1.0,
                  linewidth=0.6, arrowsize=0.8)
    ax.add_patch(plt.Rectangle(
        (-solenoid.height/2*100, solenoid.r_inner*100),
        solenoid.height*100, (solenoid.r_outer - solenoid.r_inner)*100,
        fc='none', ec='cyan', lw=1.5, ls='--', label='Winding'))
    ax.set_xlabel("z (cm)"); ax.set_ylabel("r (cm)")
    ax.set_title("Solenoid background |B| + field lines")
    if conductor_field is not None:
        peak = conductor_field.peak
        ax.scatter(peak.z_m * 100, peak.r_m * 100, marker="*", s=150,
                   c="white", edgecolors="black", linewidths=0.8,
                   label=f"Coupled peak {peak.Bmag_T:.3f} T")
    ax.legend(fontsize=8)

    ax = axes[1]
    vmax = np.percentile(np.abs(sol.Bz), 98)
    cm2 = ax.contourf(Z2d*100, R2d*100, sol.Bz,
                        levels=np.linspace(-vmax, vmax, 41), cmap='RdBu_r')
    plt.colorbar(cm2, ax=ax, label='Bz (T)', shrink=0.85)
    ax.set_xlabel("z (cm)"); ax.set_ylabel("r (cm)")
    ax.set_title("Solenoid background Bz (signed)")

    ax = axes[2]
    Bz_axis = sol.Bz[0, :]
    ax.plot(sol.z*100, Bz_axis, color='#FF6B35', lw=2, label='Bz  (r=0)')
    ax.axhline(15.0, color='gray', ls='--', lw=1.2,
               label='Target 15 T')
    ax.axvspan(-solenoid.height/2*100, solenoid.height/2*100,
               alpha=0.12, color='blue', label='Winding span')
    ax.set_xlabel("z (cm)"); ax.set_ylabel("Bz (T)")
    ax.set_title("On-axis field profile")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("solenoid_bfield.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: solenoid_bfield.png")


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