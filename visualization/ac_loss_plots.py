"""AC-loss visualization functions for the equatorial double pancake."""

from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from geometry.double_pancake import DoublePancake
from solvers.ac_loss import DoublePancakeACLossSolution


def plot_ac_loss(
    ac_loss: DoublePancakeACLossSolution,
    double_pancake: DoublePancake,
    filename: str = "double_pancake_ac_loss.png",
) -> None:
    """Plot transient power waveforms, integrated energy breakdown, and per-turn radial losses."""
    solenoid = double_pancake.solenoid
    t_s = ac_loss.time_s
    i_kA = ac_loss.current_A / 1e3
    t_ramp = ac_loss.operating_current_A / ac_loss.ramp_rate_A_per_s
    t_hold_end = t_ramp + ac_loss.hold_duration_s
    t_down_end = t_hold_end + t_ramp

    fig = plt.figure(figsize=(14.5, 9.6))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.28)
    fig.suptitle(
        "Equatorial Double-Pancake Transient AC Loss Diagnostics",
        fontsize=14,
        fontweight="bold",
    )

    # ------------------------------------------------------------------
    # Panel 1 (top, spanning both columns): Transient power P(t) & I(t)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    ax.axvspan(0.0, t_ramp, color="#DBEAFE", alpha=0.35, label="Ramp-up / ramp-down")
    ax.axvspan(t_ramp, t_hold_end, color="#FEF3C7", alpha=0.55, label="Hold (constant I)")
    ax.axvspan(t_hold_end, t_down_end, color="#DBEAFE", alpha=0.35)
    ax.axvspan(t_down_end, float(t_s[-1]), color="#F3F4F6", alpha=0.7, label="Post-pulse")

    l1, = ax.plot(t_s, ac_loss.power_total_W, color="#111827", lw=2.2, label="Total AC power")
    l2, = ax.plot(t_s, ac_loss.power_hysteresis_W, color="#DC2626", lw=1.7, ls="-", label="HTS hysteresis")
    l3, = ax.plot(t_s, ac_loss.power_coupling_W, color="#2563EB", lw=1.7, ls="--", label="Inter-tape coupling")
    l4, = ax.plot(t_s, ac_loss.power_eddy_cu_W, color="#D97706", lw=1.5, ls="-.", label="Cu former eddy")

    ax.scatter(
        [ac_loss.peak_power_time_s],
        [ac_loss.peak_power_W],
        color="#DC2626",
        edgecolors="black",
        s=70,
        zorder=6,
    )
    ax.annotate(
        f"Peak: {ac_loss.peak_power_W:.1f} W\n(t = {ac_loss.peak_power_time_s:.1f} s)",
        xy=(ac_loss.peak_power_time_s, ac_loss.peak_power_W),
        xytext=(ac_loss.peak_power_time_s + 28.0, ac_loss.peak_power_W * 0.92),
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#9CA3AF", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#374151", "lw": 1.0},
    )

    ax.set_xlim(float(t_s[0]), float(t_s[-1]))
    ax.set_ylim(0.0, ac_loss.peak_power_W * 1.14)
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Dissipated power in double pancake (W)")
    ax.set_title(
        f"Transient power waveforms across trapezoidal cycle "
        f"(E_tot = {ac_loss.energy_per_cycle_J/1e3:.2f} kJ, P_avg = {ac_loss.average_power_W:.2f} W)"
    )
    ax.grid(alpha=0.3)

    ax_i = ax.twinx()
    l5, = ax_i.plot(t_s, i_kA, color="#059669", lw=1.6, ls=":", label="Transport current I(t)")
    ax_i.set_ylabel("Transport current I (kA)", color="#059669")
    ax_i.tick_params(axis="y", labelcolor="#059669")
    ax_i.set_ylim(0.0, float(np.max(i_kA)) * 1.15)

    handles = [l1, l2, l3, l4, l5]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="upper left", fontsize=8.5, ncol=3, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 2 (bottom-left): Integrated cycle energy by mechanism (log scale)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    e_tot_kJ = max(ac_loss.energy_per_cycle_J / 1e3, 1e-12)
    mech_names = [
        "HTS hysteresis\n(up + down)",
        "Inter-tape\ncoupling",
        "Cu former\neddy",
        "SS jacket\neddy",
    ]
    mech_values_kJ = np.array([
        ac_loss.energy_hysteresis_J / 1e3,
        ac_loss.energy_coupling_J / 1e3,
        ac_loss.energy_eddy_cu_J / 1e3,
        ac_loss.energy_eddy_ss_J / 1e3,
    ])
    mech_colors = ["#DC2626", "#2563EB", "#D97706", "#6B7280"]
    y_pos = np.arange(len(mech_names))

    bars = ax2.barh(
        y_pos,
        np.maximum(mech_values_kJ, 1e-6),
        color=mech_colors,
        alpha=0.88,
        edgecolor="#1F2937",
        linewidth=0.8,
    )
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos, mech_names)
    ax2.invert_yaxis()
    x_min = max(1e-4, float(np.min(mech_values_kJ[mech_values_kJ > 0])) * 0.25)
    x_max = float(np.max(mech_values_kJ)) * 120.0
    ax2.set_xlim(x_min, x_max)
    ax2.set_xlabel("Integrated energy per cycle (kJ, log scale)")
    ax2.set_title("Cycle energy breakdown by mechanism")
    ax2.grid(axis="x", which="both", alpha=0.28)

    for bar, val_kJ, idx in zip(bars, mech_values_kJ, range(len(mech_values_kJ))):
        pct = 100.0 * val_kJ / e_tot_kJ
        if idx == 0:
            note = (
                f"{val_kJ:.2f} kJ ({pct:.1f}%)\n"
                f"[up {ac_loss.energy_hysteresis_up_J/1e3:.2f} / dn {ac_loss.energy_hysteresis_down_J/1e3:.2f}]"
            )
        elif val_kJ >= 0.01:
            note = f"{val_kJ:.3f} kJ ({pct:.2f}%)"
        else:
            note = f"{val_kJ:.4f} kJ ({pct:.3f}%)"
        ax2.text(
            max(val_kJ, 1e-6) * 1.25,
            bar.get_y() + bar.get_height() / 2.0,
            note,
            va="center",
            ha="left",
            fontsize=8.0,
            color="#111827",
        )

    # ------------------------------------------------------------------
    # Panel 3 (bottom-right): Per-turn radial energy distribution in DP
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 1])
    radial_count = solenoid.n_radial
    turn_r = ac_loss.turn_radii_m
    turn_len = ac_loss.turn_lengths_m
    turn_e = ac_loss.turn_energy_J

    # Group the 2 symmetric equatorial pancakes by radial layer (inner -> outer)
    unique_r = np.sort(np.unique(np.round(turn_r, 8)))
    radial_e_sum_kJ = np.zeros(len(unique_r))
    radial_e_per_m_J = np.zeros(len(unique_r))
    for i, r_val in enumerate(unique_r):
        mask = np.isclose(turn_r, r_val, atol=1e-6)
        radial_e_sum_kJ[i] = float(np.sum(turn_e[mask])) / 1e3
        radial_e_per_m_J[i] = float(np.sum(turn_e[mask]) / max(np.sum(turn_len[mask]), 1e-12))

    turn_nums = np.arange(1, len(unique_r) + 1)
    b_rad = ax3.bar(
        turn_nums,
        radial_e_sum_kJ,
        width=0.62,
        color="#3B82F6",
        alpha=0.80,
        edgecolor="#1E3A8A",
        linewidth=0.8,
        label="Turn-pair energy (2 rows) [kJ]",
    )
    ax3.set_xticks(turn_nums, [f"T{k}\n({r*100:.0f})" for k, r in zip(turn_nums, unique_r)], fontsize=7.8)
    ax3.set_xlabel("Radial CICC position (turn # and radius in cm)")
    ax3.set_ylabel("Energy per radial turn-pair (kJ)", color="#1E3A8A")
    ax3.tick_params(axis="y", labelcolor="#1E3A8A")
    ax3.set_ylim(0.0, float(np.max(radial_e_sum_kJ)) * 1.22)
    ax3.set_title(f"Radial AC-loss distribution across {radial_count} turns (2 equatorial rows)")
    ax3.grid(axis="y", alpha=0.3)

    ax3_r = ax3.twinx()
    l_lin, = ax3_r.plot(
        turn_nums,
        radial_e_per_m_J,
        color="#DC2626",
        marker="o",
        markersize=5,
        lw=1.8,
        label="Linear energy density [J/m]",
    )
    ax3_r.set_ylabel("Linear energy density (J/m)", color="#DC2626")
    ax3_r.tick_params(axis="y", labelcolor="#DC2626")
    ax3_r.set_ylim(0.0, float(np.max(radial_e_per_m_J)) * 1.22)

    ax3.legend([b_rad, l_lin], [b_rad.get_label(), l_lin.get_label()], loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.savefig(filename, dpi=160, bbox_inches="tight")
    plt.show()
    print(f"Saved: {filename}")
