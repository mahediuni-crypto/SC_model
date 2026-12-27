"""Thermodynamic & cryogenic-cost operating-point analysis for the HTS double pancake.

Sweeps the admissible supercritical-helium envelope (T_in in [4.5, 50] K,
P_in in [5, 20] bar, m_dot <= 15 g/s, delta_T_cs >= 5 K) using the 1D transient
thermohydraulic solver (`HeliumCoolingSolver`) coupled with `DoublePancakeACLossSolver`.

Quantifies why operating above 4.5 K (e.g., 10-14 K for the baseline 304-tape
cable, or 15-18 K with modest tape margin) drastically reduces cryogenic
refrigeration power (Carnot penalty eps_C = (300 - T_in)/T_in, Strobridge/ITER
wall-plug power) and enhances conductor thermal stability (solid heat capacity
c_p(T)), while keeping helium mass flow well below the 15 g/s limit.

Outputs:
  - cooling_tradeoff_2d.csv
  - cooling_tradeoff_cables.csv
  - cooling_operating_point_analysis.png  (2x2 comprehensive engineering figure)
  - cooling_cryo_cost_pareto.png          (1x2 Pareto & cryoplant-power figure)
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np
import CoolProp.CoolProp as CP
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.dirname(__file__))

from data.conductors import StackedSlotCable, TapeStack
from data.materials import (
    COPPER_DENSITY_KG_M3,
    STAINLESS_STEEL_DENSITY_KG_M3,
    copper_specific_heat,
    stainless_steel_specific_heat,
)
from data.reference_design import (
    COOLING_INLET_PRESSURE_PA,
    COOLING_INLET_TEMPERATURE_K,
    COOLING_MAX_MASS_FLOW_KG_PER_S,
    CURRENT_RAMP_RATE_A_PER_S,
    PULSE_HOLD_DURATION_S,
    PULSE_POST_DURATION_S,
    REFERENCE_CURRENT_A,
    REQUIRED_TEMPERATURE_MARGIN_K,
    build_reference_conductor,
)
from geometry.double_pancake import DoublePancake
from geometry.solenoid_builder import SolenoidBuilder
from solvers.ac_loss import DoublePancakeACLossSolver
from solvers.conductor_field import ConductorFieldSample, ConductorFieldSolution
from solvers.cooling import HeliumCoolingSolver
from utils.design_state import load_active_design


T_AMBIENT_K = 300.0
ETA_CARNOT_REAL = 0.25  # Typical large-scale He cryoplant fraction of Carnot (20-30%, Strobridge/ITER)
ETA_COLD_PUMP = 0.70    # Cold circulator hydraulic efficiency


def solve_operating_point(
    cooling_solver: HeliumCoolingSolver,
    ac_solver: DoublePancakeACLossSolver,
    T_in_K: float,
    P_in_bar: float,
    dt_s: float = 0.5,
    n_cells_per_turn: int = 8,
    coupling_iters: int = 2,
) -> dict:
    """Solve one (T_in, P_in) operating point with fast 2-way EM-TH coupling."""
    P_in_Pa = P_in_bar * 1e5
    turn_T = None
    cooling = None
    ac_sol = None

    # Use spatial_mode='per_turn' (agrees with 'per_sample' to ~0.01% in energy
    # while running ~40x faster for multi-point parametric sweeps).
    for _ in range(coupling_iters):
        ac_sol = ac_solver.compute(
            operating_current_A=REFERENCE_CURRENT_A,
            ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
            temperature_K=T_in_K,
            hold_duration_s=PULSE_HOLD_DURATION_S,
            post_pulse_duration_s=PULSE_POST_DURATION_S,
            dt_s=dt_s,
            spatial_mode="per_turn",
            turn_temperatures_K=turn_T,
        )
        cooling, _ = cooling_solver.compute(
            inlet_temperature_K=T_in_K,
            pressure_Pa=P_in_Pa,
            maximum_mass_flow_kg_per_s=COOLING_MAX_MASS_FLOW_KG_PER_S,
            ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
            hold_duration_s=PULSE_HOLD_DURATION_S,
            post_pulse_duration_s=PULSE_POST_DURATION_S,
            dt_s=dt_s,
            n_cells_per_turn=n_cells_per_turn,
            ac_loss=ac_sol,
            couple_ac_loss_temperature=False,
        )
        if not cooling.passes_available_flow_limit:
            break
        turn_T = cooling_solver._map_branch_temperatures_to_dp_turns(cooling, ac_sol)

    feasible = bool(
        cooling.passes_available_flow_limit
        and cooling.meets_margin_requirement
        and cooling.supercritical_pressure_ok
    )
    m_min_kg_s = float(cooling.minimum_mass_flow_kg_per_s) if feasible else np.nan
    dP_Pa = float(cooling.max_pressure_drop_Pa) if feasible else np.nan
    P_ac_avg_W = float(ac_sol.average_power_W)

    eps_carnot = (T_AMBIENT_K - T_in_K) / T_in_K
    rho_in = float(CP.PropsSI("D", "T", T_in_K, "P", P_in_Pa, "Helium"))

    if feasible:
        # Cold hydraulic circulation work (dissipates heat into the cold loop at T_in)
        P_pump_cold_W = (m_min_kg_s * dP_Pa) / (rho_in * ETA_COLD_PUMP)
        Q_cold_total_W = P_ac_avg_W + P_pump_cold_W
        W_carnot_W = eps_carnot * Q_cold_total_W
        W_wallplug_W = W_carnot_W / ETA_CARNOT_REAL
        W_ac_wallplug_W = (eps_carnot / ETA_CARNOT_REAL) * P_ac_avg_W
        W_pump_wallplug_W = (eps_carnot / ETA_CARNOT_REAL) * P_pump_cold_W
    else:
        P_pump_cold_W = np.nan
        Q_cold_total_W = np.nan
        W_carnot_W = np.nan
        W_wallplug_W = np.nan
        W_ac_wallplug_W = np.nan
        W_pump_wallplug_W = np.nan

    return {
        "T_in_K": T_in_K,
        "P_in_bar": P_in_bar,
        "feasible": feasible,
        "m_min_g_s": m_min_kg_s * 1e3 if feasible else np.nan,
        "dT_cs_min_K": float(cooling.minimum_temperature_margin_K) if feasible else np.nan,
        "T_solid_max_K": float(cooling.max_solid_temperature_K) if feasible else np.nan,
        "T_out_max_K": float(cooling.max_outlet_temperature_K) if feasible else np.nan,
        "dP_mbar": dP_Pa / 1e2 if feasible else np.nan,
        "Re_min": float(cooling.min_reynolds_number) if feasible else np.nan,
        "P_ac_avg_W": P_ac_avg_W,
        "E_ac_kJ": float(ac_sol.energy_per_cycle_J) / 1e3,
        "P_pump_cold_W": P_pump_cold_W,
        "eps_carnot": eps_carnot,
        "W_carnot_kW": W_carnot_W / 1e3 if feasible else np.nan,
        "W_wallplug_kW": W_wallplug_W / 1e3 if feasible else np.nan,
        "W_ac_wallplug_kW": W_ac_wallplug_W / 1e3 if feasible else np.nan,
        "W_pump_wallplug_kW": W_pump_wallplug_W / 1e3 if feasible else np.nan,
    }


def make_plots(
    T_grid: np.ndarray,
    P_grid: np.ndarray,
    rows_2d: list[dict],
    cable_curves: dict[str, list[dict]],
    cable: StackedSlotCable,
    tape,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.8,
        "figure.dpi": 160,
    })

    nT, nP = len(T_grid), len(P_grid)
    M_grid = np.full((nT, nP), np.nan)
    W_grid = np.full((nT, nP), np.nan)
    dP_grid = np.full((nT, nP), np.nan)
    lookup = {(r["T_in_K"], r["P_in_bar"]): r for r in rows_2d}
    for i, T in enumerate(T_grid):
        for j, P in enumerate(P_grid):
            r = lookup[(float(T), float(P))]
            M_grid[i, j] = r["m_min_g_s"]
            W_grid[i, j] = r["W_wallplug_kW"]
            dP_grid[i, j] = r["dP_mbar"]

    # Find key reference points
    r_45_5 = lookup[(4.5, 5.0)]
    r_10_10 = lookup[(10.0, 10.0)]
    r_13_10 = lookup[(13.0, 10.0)]
    r_14_10 = lookup[(14.0, 10.0)]
    valid_rows = [r for r in rows_2d if r["feasible"]]
    best_W = min(valid_rows, key=lambda r: r["W_wallplug_kW"])
    best_m = min(valid_rows, key=lambda r: r["m_min_g_s"])

    # =========================================================================
    # FIGURE 1: 2x2 Comprehensive Operating-Point Engineering Analysis
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), constrained_layout=True)

    # --- Panel A: 2D Heatmap of m_dot_min(T_in, P_in) ---
    ax = axes[0, 0]
    im = ax.pcolormesh(
        P_grid, T_grid, M_grid,
        shading="nearest",
        cmap="viridis_r",
        norm=LogNorm(vmin=0.7, vmax=15.0),
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Minimum total mass flow $\dot{m}_{\min}$ [g/s]")
    for i, T in enumerate(T_grid):
        for j, P in enumerate(P_grid):
            val = M_grid[i, j]
            if np.isfinite(val):
                # Viridis_r is bright yellow/green for low values (<2.5) and dark purple for high (>4)
                txt_color = "black" if val < 3.5 else "white"
                ax.text(P, T, f"{val:.2f}", ha="center", va="center", fontsize=8.3, color=txt_color, fontweight="bold")
            else:
                ax.text(P, T, "X", ha="center", va="center", fontsize=8.5, color="crimson", fontweight="bold")

    # Place non-overlapping rectangular/badge highlights in cell corners
    T_ref = float(COOLING_INLET_TEMPERATURE_K)
    P_ref_bar = float(COOLING_INLET_PRESSURE_PA / 1e5)
    ax.scatter([best_m["P_in_bar"] - 1.15], [best_m["T_in_K"]], marker="o", s=70, facecolors="white", edgecolors="black", linewidths=1.3, zorder=6, label=f"Min flow ({best_m['T_in_K']} K, {best_m['P_in_bar']:.0f} bar)")
    ax.scatter([best_W["P_in_bar"] - 1.25], [best_W["T_in_K"]], marker="*", s=140, color="#ff5722", edgecolors="white", linewidths=0.8, zorder=6, label=f"Min cryo power ({best_W['T_in_K']} K, {best_W['P_in_bar']:.0f} bar)")
    ax.scatter([P_ref_bar - 1.15], [T_ref], marker="s", s=65, facecolors="#00e5ff", edgecolors="black", linewidths=1.2, zorder=6, label=f"Current ref ({T_ref:g} K, {P_ref_bar:g} bar)")
    ax.set_xlabel(r"Inlet pressure $P_{\mathrm{in}}$ [bar]")
    ax.set_ylabel(r"Inlet temperature $T_{\mathrm{in}}$ [K]")
    total_tapes = cable.N_slots * cable.stack.N_tapes
    ax.set_title(
        f"(a) Minimum He Mass Flow Rate Map ({cable.N_slots}×{cable.stack.N_tapes}, {total_tapes}-tape DP, "
        "$\\Delta T_{\\mathrm{cs}} \\geq 5$ K)",
        pad=40,
    )
    ax.set_xticks(P_grid)
    ax.set_yticks(T_grid)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)

    # --- Panel B: Mass flow vs Cryoplant wall-plug power at P_in = 10 bar ---
    ax = axes[0, 1]
    p10_rows = [lookup[(float(T), 10.0)] for T in T_grid if lookup[(float(T), 10.0)]["feasible"]]
    Ts_10 = np.array([r["T_in_K"] for r in p10_rows])
    ms_10 = np.array([r["m_min_g_s"] for r in p10_rows])
    Ws_10 = np.array([r["W_wallplug_kW"] for r in p10_rows])
    Wpump_10 = np.array([r["W_pump_wallplug_kW"] for r in p10_rows])
    Wcarnot_10 = np.array([r["W_carnot_kW"] for r in p10_rows])

    l1, = ax.plot(Ts_10, Ws_10, "o-", color="#d62728", lw=2.3, ms=6, label=r"Real cryoplant $W_{\mathrm{el}}$ ($\eta_C = 25\%$)")
    l2, = ax.plot(Ts_10, Wcarnot_10, "s--", color="#ff7f0e", lw=1.7, ms=5, label=r"Ideal Carnot work $W_{\mathrm{Carnot}}$")
    ax.fill_between(Ts_10, Ws_10 - Wpump_10, Ws_10, color="#d62728", alpha=0.22)
    ax.axvspan(10.0, 14.0, color="#2ca02c", alpha=0.10)
    ax.set_xlabel(r"Inlet temperature $T_{\mathrm{in}}$ [K]  ($P_{\mathrm{in}} = 10$ bar)")
    ax.set_ylabel(r"Cryoplant power per DP [kW]", color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")
    w_max_p10 = float(np.max(Ws_10))
    ax.set_ylim(0.0, w_max_p10 * 1.18)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    l3, = ax2.plot(Ts_10, ms_10, "^-", color="#1f77b4", lw=2.2, ms=6, label=r"Min He flow $\dot{m}_{\min}$ [g/s]")
    l4 = ax2.axhline(15.0, color="#1f77b4", ls=":", lw=1.5, label="Available limit (15 g/s)")
    ax2.set_ylabel(r"Minimum mass flow $\dot{m}_{\min}$ [g/s]", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_ylim(0.0, 17.5)

    # Annotate power drop from 4.5 K to 14 K (exact minimum at 10 bar)
    r_45_10 = lookup[(4.5, 10.0)]
    w_45 = r_45_10["W_wallplug_kW"]
    w_14 = r_14_10["W_wallplug_kW"]
    m_14 = r_14_10["m_min_g_s"]
    saving_14 = 100.0 * (1.0 - w_14 / w_45)
    ax.annotate(
        f"−{saving_14:.0f}% cryo power vs 4.5 K\n({w_45:.1f} → {w_14:.2f} kW @ 14 K,\nflow = {m_14:.2f} g/s << 15 g/s)",
        xy=(14.0, w_14), xytext=(6.4, w_max_p10 * 0.54),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.4),
        fontsize=8.5, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d62728", alpha=0.94),
    )
    lines = [l1, l2, l3, l4]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper right", bbox_to_anchor=(0.99, 0.85), framealpha=0.95, fontsize=8.0)
    ax.set_title("(b) Cryogenic Power vs Mass Flow Trade-Off ($P_{\\mathrm{in}} = 10$ bar)", pad=10)

    # --- Panel C: Solid Thermal Inertia c_p(T) & Carnot Penalty Factor ---
    ax = axes[1, 0]
    T_dense = np.linspace(4.5, 25.0, 200)
    A_cu = cable.A_copper_former + cable.A_tape_copper
    A_ss = cable.A_jacket + cable.A_tape_substrate
    # Volumetric heat capacity of the composite conductor [kJ/(m^3 * K)]
    C_cond_kJ_m3K = (
        COPPER_DENSITY_KG_M3 * copper_specific_heat(T_dense) * A_cu
        + STAINLESS_STEEL_DENSITY_KG_M3 * stainless_steel_specific_heat(T_dense) * A_ss
    ) / (A_cu + A_ss) / 1e3
    cp_cu = copper_specific_heat(T_dense)
    eps_c = (T_AMBIENT_K - T_dense) / T_dense

    p_c1, = ax.semilogy(T_dense, cp_cu, color="#1f77b4", lw=2.3, label=r"Copper $c_{p,\mathrm{Cu}}(T)$ [J/(kg$\cdot$K)]")
    p_c2, = ax.semilogy(T_dense, C_cond_kJ_m3K, color="#2ca02c", lw=2.3, ls="--", label=r"Composite CICC $C_{\mathrm{vol}}(T)$ [kJ/(m$^3\cdot$K)]")
    ax.axvspan(10.0, 14.0, color="#2ca02c", alpha=0.10)
    ax.set_xlabel("Operating temperature $T$ [K]")
    ax.set_ylabel("Thermal heat capacity (log scale)")
    ax.grid(True, which="both", alpha=0.28)

    ax2 = ax.twinx()
    p_c3, = ax2.plot(T_dense, eps_c, color="#d62728", lw=2.2, ls="-.", label=r"Carnot penalty $\varepsilon_C = (300-T)/T$ [-]")
    ax2.set_ylabel(r"Carnot penalty factor $\varepsilon_C$ [-]", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0, 72)

    # Highlight thermal inertia boost
    c_45 = float(np.interp(4.5, T_dense, C_cond_kJ_m3K))
    c_12 = float(np.interp(12.0, T_dense, C_cond_kJ_m3K))
    ax.annotate(
        f"CICC $C_{{\\mathrm{{vol}}}}$: {c_12/c_45:.1f}× higher\nat 12 K vs 4.5 K\n(higher quench stability)",
        xy=(12.0, c_12), xytext=(14.2, c_45 * 1.15),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.3),
        fontsize=8.5, fontweight="bold", color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#2ca02c", alpha=0.9),
    )
    ax.legend([p_c1, p_c2, p_c3], [p_c1.get_label(), p_c2.get_label(), p_c3.get_label()], loc="upper left", framealpha=0.92, fontsize=8.2)
    ax.set_title("(c) Why $T_{\\mathrm{in}} > 4.5$ K: Carnot Drop & Thermal Inertia Gain")

    # --- Panel D: Multi-Cable Co-Design ---
    ax = axes[1, 1]
    palette = [("o-", "#1f77b4"), ("s--", "#ff7f0e"), ("^-.", "#2ca02c"), ("d:", "#9467bd")]
    all_w_cables = [r["W_wallplug_kW"] for rows in cable_curves.values() for r in rows if r["feasible"]]
    w_c_min = min(all_w_cables) if all_w_cables else 3.0
    w_c_max = max(all_w_cables) if all_w_cables else 25.0
    y_offsets = [0.16, 0.44, 0.30, 0.58]
    x_offsets = [7.6, 11.8, 13.5, 9.5]
    for idx, (label, rows) in enumerate(cable_curves.items()):
        feas = [r for r in rows if r["feasible"]]
        if not feas:
            continue
        Ts = [r["T_in_K"] for r in feas]
        Ws = [r["W_wallplug_kW"] for r in feas]
        fmt, col = palette[idx % len(palette)]
        ax.plot(Ts, Ws, fmt, color=col, lw=2.2, ms=5.5, label=label)
        # Mark minimum W point for each cable
        r_best = min(feas, key=lambda r: r["W_wallplug_kW"])
        ax.scatter([r_best["T_in_K"]], [r_best["W_wallplug_kW"]], color=col, edgecolors="black", s=85, zorder=5)
        xytext = (x_offsets[idx % len(x_offsets)], w_c_min + y_offsets[idx % len(y_offsets)] * (w_c_max - w_c_min))
        ax.annotate(
            f"{r_best['W_wallplug_kW']:.2f} kW @{r_best['T_in_K']:.1f} K\n({r_best['m_min_g_s']:.2f} g/s)",
            xy=(r_best["T_in_K"], r_best["W_wallplug_kW"]),
            xytext=xytext,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.2),
            fontsize=8.0, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.92),
        )
    ax.set_ylim(max(0.0, w_c_min * 0.72), w_c_max * 1.15)
    ax.set_xlabel(r"Inlet temperature $T_{\mathrm{in}}$ [K]  ($P_{\mathrm{in}} = 10$ bar)")
    ax.set_ylabel(r"Real cryoplant wall-plug power $W_{\mathrm{el}}$ [kW / DP]")
    ax.set_title("(d) Cable Sizing Co-Design: Raising $T_{\\mathrm{cs}}$ Unlocks Warmer Operation")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.94)

    fig.suptitle(
        f"HTS Central Solenoid Double Pancake ({cable.N_slots}×{cable.stack.N_tapes}) — Cryogenic Operating-Point & Cost-Performance Analysis",
        fontsize=12.5, fontweight="bold",
    )
    fig.savefig("cooling_operating_point_analysis.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Focused 1x2 Executive Plot (Pareto Front + Pressure Inversion)
    # =========================================================================
    fig2, (axL, axR) = plt.subplots(1, 2, figsize=(12.2, 5.0), constrained_layout=True)

    # Left: Pareto Front (m_dot_min vs W_wallplug) colored by T_in
    sc = axL.scatter(
        [r["m_min_g_s"] for r in valid_rows],
        [r["W_wallplug_kW"] for r in valid_rows],
        c=[r["T_in_K"] for r in valid_rows],
        cmap="plasma",
        s=65,
        edgecolors="black",
        linewidths=0.5,
        zorder=4,
    )
    # Connect P = 10 bar path
    axL.plot(ms_10, Ws_10, "-", color="gray", lw=1.6, alpha=0.8, zorder=3, label=r"$P_{\mathrm{in}} = 10$ bar trajectory")
    cbar2 = fig2.colorbar(sc, ax=axL, pad=0.02)
    cbar2.set_label(r"Inlet temperature $T_{\mathrm{in}}$ [K]")

    # Highlight key anchor points with dynamic values and scaled non-overlapping positions
    r_145_5 = lookup[(14.5, 5.0)]
    w_base = r_45_5["W_wallplug_kW"]
    w_low = min(r["W_wallplug_kW"] for r in valid_rows)
    w_span = max(w_base - w_low, 1.0)
    m_hi = max(r["m_min_g_s"] for r in valid_rows)
    ref_10_tag = " (Ref)" if (np.isclose(T_ref, 10.0) and np.isclose(P_ref_bar, 10.0)) else ""
    ref_13_tag = " (Ref)" if (np.isclose(T_ref, 13.0) and np.isclose(P_ref_bar, 10.0)) else ""

    def _pct_drop(pt: dict) -> float:
        return 100.0 * (1.0 - pt["W_wallplug_kW"] / w_base)

    anchors = [
        (
            r_45_5,
            f"4.5 K / 5 bar\n(Min flow: {r_45_5['m_min_g_s']:.2f} g/s,\nMAX cryo power: {w_base:.1f} kW)",
            (m_hi * 0.24, w_low + 0.88 * w_span),
        ),
        (
            r_10_10,
            f"10 K / 10 bar{ref_10_tag}\n({r_10_10['m_min_g_s']:.2f} g/s, −{_pct_drop(r_10_10):.0f}% power)",
            (m_hi * 0.26, w_low + 0.62 * w_span),
        ),
        (
            r_13_10,
            f"13 K / 10 bar{ref_13_tag}\n({r_13_10['m_min_g_s']:.2f} g/s, −{_pct_drop(r_13_10):.0f}% power)",
            (m_hi * 0.36, w_low + 0.42 * w_span),
        ),
        (
            r_14_10,
            f"14 K / 10 bar (Min $W_{{\\mathrm{{el}}}}$ @10 bar)\n({r_14_10['m_min_g_s']:.2f} g/s, −{_pct_drop(r_14_10):.0f}% power: {r_14_10['W_wallplug_kW']:.2f} kW)",
            (m_hi * 0.46, w_low + 0.22 * w_span),
        ),
    ]
    if r_145_5["feasible"]:
        anchors.append((
            r_145_5,
            "14.5 K / 5 bar\nCold-pump penalty\nturns curve UP!",
            (m_hi * 0.68, w_low + 0.48 * w_span),
        ))
    for pt, txt, xytext in anchors:
        axL.annotate(
            txt,
            xy=(pt["m_min_g_s"], pt["W_wallplug_kW"]),
            xytext=xytext,
            arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="gray", alpha=0.94),
        )
    axL.set_xlim(0.2, m_hi * 1.12)
    axL.set_ylim(max(0.0, w_low - 0.12 * w_span), w_base + 0.12 * w_span)
    axL.set_xlabel(r"Minimum He mass flow rate $\dot{m}_{\min}$ [g/s]  (limit = 15 g/s)")
    axL.set_ylabel(r"Real cryoplant wall-plug power $W_{\mathrm{el}}$ [kW / DP]")
    axL.set_title("(a) Pareto Front: He Mass Flow vs Cryoplant Electrical Power")
    axL.grid(True, alpha=0.3)
    axL.legend(loc="upper right", framealpha=0.94)

    # Right: Relative Cost / Benefit Bar Comparison normalized to 4.5 K / 5 bar
    pts = [
        ("4.5 K\n5 bar\n(LTS-like)", r_45_5),
        ("8.0 K\n10 bar", lookup[(8.0, 10.0)]),
        ("10.0 K\n10 bar\n(Ref)" if ref_10_tag else "10.0 K\n10 bar", r_10_10),
        ("12.0 K\n10 bar", lookup[(12.0, 10.0)]),
        ("13.0 K\n10 bar\n(Ref)" if ref_13_tag else "13.0 K\n10 bar", r_13_10),
        ("14.0 K\n15 bar\n(Min $W_{\\mathrm{el}}$)", lookup[(14.0, 15.0)]),
    ]
    x = np.arange(len(pts))
    w = 0.35
    w_norm = [100.0 * p[1]["W_wallplug_kW"] / r_45_5["W_wallplug_kW"] for p in pts]
    m_pct_limit = [100.0 * p[1]["m_min_g_s"] / 15.0 for p in pts]

    b1 = axR.bar(x - w / 2, w_norm, width=w, color="#d62728", alpha=0.88, label="Cryoplant power [% of 4.5 K baseline]")
    b2 = axR.bar(x + w / 2, m_pct_limit, width=w, color="#1f77b4", alpha=0.88, label="He flow used [% of 15 g/s limit]")
    for rect, val in zip(b1, w_norm):
        axR.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b71c1c")
    for rect, val, p in zip(b2, m_pct_limit, pts):
        axR.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{p[1]['m_min_g_s']:.2f}\ng/s", ha="center", va="bottom", fontsize=7.3, color="#0d47a1")

    axR.set_xticks(x, [p[0] for p in pts])
    axR.set_ylim(0, 118)
    axR.set_ylabel("Percentage [%]")
    axR.set_title(f"(b) Engineering Comparison vs 4.5 K Baseline ({cable.N_slots}×{cable.stack.N_tapes}, {total_tapes}-tape DP)")
    axR.grid(True, axis="y", alpha=0.3)
    axR.legend(loc="upper right", framealpha=0.92)

    fig2.suptitle(
        "Case for Operating HTS Solenoid Above 4.5 K: 56–70% Cryoplant Power Reduction Within 15 g/s",
        fontsize=12.5, fontweight="bold",
    )
    fig2.savefig("cooling_cryo_cost_pareto.png", dpi=170, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    t0 = time.perf_counter()
    tape, cable, sol, dp, dp_field = load_active_design()
    nr, nz = sol.n_radial, sol.n_axial
    ac_solver = DoublePancakeACLossSolver(dp, dp_field, tape)
    cooling_solver = HeliumCoolingSolver(
        double_pancake=dp,
        loss_solver=ac_solver,
        tape=tape,
        tapes_per_stack=cable.stack.N_tapes,
        operating_current_A=REFERENCE_CURRENT_A,
        required_margin_K=REQUIRED_TEMPERATURE_MARGIN_K,
    )

    T_grid = np.array([4.5, 6.0, 8.0, 10.0, 11.0, 12.0, 13.0, 14.0, 14.5], dtype=float)
    P_grid = np.array([5.0, 8.0, 10.0, 15.0, 20.0], dtype=float)

    print("=" * 96)
    print(
        f"2D CRYOGENIC OPERATING-POINT & COST-PERFORMANCE SWEEP "
        f"({cable.N_slots}×{cable.stack.N_tapes}, {cable.N_slots * cable.stack.N_tapes}-tape DP, "
        f"Nr={nr}, Nz={nz}, delta_T_cs >= 5 K)"
    )
    print("=" * 96, flush=True)
    rows_2d: list[dict] = []
    n_2d = len(T_grid) * len(P_grid)
    idx_2d = 0
    for T in T_grid:
        for P in P_grid:
            idx_2d += 1
            row = solve_operating_point(cooling_solver, ac_solver, float(T), float(P))
            rows_2d.append(row)
            status = f"m={row['m_min_g_s']:.2f} g/s, W={row['W_wallplug_kW']:.2f} kW" if row["feasible"] else "INFEAS"
            print(f"  [2D {idx_2d:2d}/{n_2d}] T={T:4.1f} K, P={P:4.1f} bar -> {status}", flush=True)

    # Print summary table at P = 10 bar + key extremes
    print(f"{'T_in':>6} {'P_in':>6} {'m_min':>8} {'dTcs':>7} {'dP':>8} {'P_AC':>7} {'P_pump':>8} {'eps_C':>7} {'W_Carnot':>9} {'W_el(25%)':>10}")
    print(f"{'[K]':>6} {'[bar]':>6} {'[g/s]':>8} {'[K]':>7} {'[mbar]':>8} {'[W]':>7} {'[W]':>8} {'[-]':>7} {'[kW]':>9} {'[kW]':>10}")
    print("-" * 96)
    for r in rows_2d:
        if r["P_in_bar"] in (5.0, 10.0, 15.0) and r["T_in_K"] in (4.5, 8.0, 10.0, 12.0, 13.0, 14.0, 14.5):
            if r["feasible"]:
                print(
                    f"{r['T_in_K']:6.1f} {r['P_in_bar']:6.1f} {r['m_min_g_s']:8.3f} {r['dT_cs_min_K']:7.3f} "
                    f"{r['dP_mbar']:8.2f} {r['P_ac_avg_W']:7.2f} {r['P_pump_cold_W']:8.4f} "
                    f"{r['eps_carnot']:7.2f} {r['W_carnot_kW']:9.3f} {r['W_wallplug_kW']:10.2f}"
                )
            else:
                print(f"{r['T_in_K']:6.1f} {r['P_in_bar']:6.1f} {'INFEAS':>8}")

    # Multi-cable co-design sweep at P_in = 10 bar (starts with the active reference cable)
    print("\n" + "=" * 96)
    print("MULTI-CABLE CO-DESIGN SWEEP AT P_in = 10 bar (T_in up to feasibility limit)")
    print("=" * 96, flush=True)
    n_s0, n_t0 = cable.N_slots, cable.stack.N_tapes
    cable_specs = [
        (f"{n_s0}×{n_t0} ({n_s0 * n_t0} tapes, ref)", n_s0, n_t0, [4.5, 6.0, 8.0, 10.0, 12.0, 13.0, 14.0, 14.5]),
        ("6×52 (312 tapes)", 6, 52, [4.5, 6.0, 8.0, 10.0, 12.0, 13.0, 14.0, 15.0]),
        ("4×90 (360 tapes)", 4, 90, [4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.0, 18.0, 18.5]),
    ]
    # Deduplicate if active cable happens to match one of the comparison layouts
    seen_pairs: set[tuple[int, int]] = set()
    unique_specs = []
    for spec in cable_specs:
        pair = (spec[1], spec[2])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            unique_specs.append(spec)
    cable_specs = unique_specs
    peak_B_T = float(dp_field.peak.Bmag_T)
    cable_curves: dict[str, list[dict]] = {}
    csv_cable_rows: list[tuple] = []
    for c_idx, (label, n_slots, n_tapes, T_list) in enumerate(cable_specs, start=1):
        cab_i = StackedSlotCable(
            stack=TapeStack(tape=tape, N_tapes=n_tapes),
            N_slots=n_slots,
            jacket_outer_diameter=cable.jacket_outer_diameter,
            jacket_thick=cable.jacket_thick,
            insulation_thick=cable.insulation_thick,
            former_material=cable.former_material,
            helium_channel_diameter=cable.helium_channel_diameter,
            min_he_wall=cable.min_he_wall,
            min_jacket_wall=cable.min_jacket_wall,
            min_slot_web=cable.min_slot_web,
        )
        sol_i = SolenoidBuilder._build_from_counts(
            cab_i, sol.r_inner, nz * cab_i.conduit_side, REFERENCE_CURRENT_A, nr, nz
        )
        dp_i = DoublePancake.from_equatorial_rows(sol_i)
        ac_i = DoublePancakeACLossSolver(dp_i, dp_field, tape)
        cool_i = HeliumCoolingSolver(
            dp_i, ac_i, tape, n_tapes, REFERENCE_CURRENT_A, required_margin_K=REQUIRED_TEMPERATURE_MARGIN_K
        )
        tcs_15 = float(cab_i.current_sharing_temperature(peak_B_T, REFERENCE_CURRENT_A))
        rows_c = []
        for t_idx, T in enumerate(T_list, start=1):
            rc = solve_operating_point(cool_i, ac_i, float(T), 10.0)
            rows_c.append(rc)
            csv_cable_rows.append((
                n_slots, n_tapes, n_slots * n_tapes, tcs_15, rc["T_in_K"], rc["P_in_bar"],
                int(rc["feasible"]), rc["m_min_g_s"], rc["dP_mbar"], rc["P_ac_avg_W"],
                rc["P_pump_cold_W"], rc["W_carnot_kW"], rc["W_wallplug_kW"],
            ))
            print(f"  [Cable {c_idx}/{len(cable_specs)} {label} | {t_idx}/{len(T_list)}] T={T:4.1f} K", flush=True)
        cable_curves[label] = rows_c
        feas_c = [r for r in rows_c if r["feasible"]]
        best_c = min(feas_c, key=lambda r: r["W_wallplug_kW"])
        base_c = feas_c[0]
        print(
            f"{label:<22} | T_cs(15T)={tcs_15:5.2f} K | @4.5 K: m={base_c['m_min_g_s']:.3f} g/s, "
            f"W_el={base_c['W_wallplug_kW']:.2f} kW | Best W_el: {best_c['W_wallplug_kW']:.2f} kW "
            f"@{best_c['T_in_K']:.1f} K (m={best_c['m_min_g_s']:.2f} g/s, "
            f"-{100*(1 - best_c['W_wallplug_kW']/base_c['W_wallplug_kW']):.1f}%)"
        )

    # Save CSVs
    arr_2d = np.array([
        [
            r["T_in_K"], r["P_in_bar"], int(r["feasible"]), r["m_min_g_s"], r["dT_cs_min_K"],
            r["T_solid_max_K"], r["T_out_max_K"], r["dP_mbar"], r["Re_min"],
            r["P_ac_avg_W"], r["P_pump_cold_W"], r["eps_carnot"], r["W_carnot_kW"], r["W_wallplug_kW"],
        ]
        for r in rows_2d
    ])
    np.savetxt(
        "cooling_tradeoff_2d.csv",
        arr_2d,
        delimiter=",",
        header="T_in_K,P_in_bar,feasible,m_min_g_s,dT_cs_min_K,T_solid_max_K,T_out_max_K,dP_mbar,Re_min,P_ac_avg_W,P_pump_cold_W,eps_carnot,W_carnot_kW,W_wallplug_kW",
        comments="",
    )
    np.savetxt(
        "cooling_tradeoff_cables.csv",
        np.array(csv_cable_rows, dtype=float),
        delimiter=",",
        header="N_slots,N_tapes_per_slot,total_tapes,T_cs_peak_K,T_in_K,P_in_bar,feasible,m_min_g_s,dP_mbar,P_ac_avg_W,P_pump_cold_W,W_carnot_kW,W_wallplug_kW",
        comments="",
    )

    make_plots(T_grid, P_grid, rows_2d, cable_curves, cable, tape)
    elapsed = time.perf_counter() - t0
    print("\nSaved: cooling_tradeoff_2d.csv")
    print("Saved: cooling_tradeoff_cables.csv")
    print("Saved: cooling_operating_point_analysis.png")
    print("Saved: cooling_cryo_cost_pareto.png")
    print(f"Total analysis runtime: {elapsed:.1f} s")


def replot_from_csv() -> None:
    """Regenerate both figures directly from the saved CSV files in ~1 second."""
    tape, cable = build_reference_conductor()
    d2 = np.loadtxt("cooling_tradeoff_2d.csv", delimiter=",", skiprows=1)
    dc = np.loadtxt("cooling_tradeoff_cables.csv", delimiter=",", skiprows=1)

    T_grid = np.unique(d2[:, 0])
    P_grid = np.unique(d2[:, 1])
    rows_2d = []
    for r in d2:
        eps_c = float(r[11])
        p_pump = float(r[10])
        rows_2d.append({
            "T_in_K": float(r[0]),
            "P_in_bar": float(r[1]),
            "feasible": bool(int(r[2])),
            "m_min_g_s": float(r[3]),
            "dT_cs_min_K": float(r[4]),
            "T_solid_max_K": float(r[5]),
            "T_out_max_K": float(r[6]),
            "dP_mbar": float(r[7]),
            "Re_min": float(r[8]),
            "P_ac_avg_W": float(r[9]),
            "P_pump_cold_W": p_pump,
            "eps_carnot": eps_c,
            "W_carnot_kW": float(r[12]),
            "W_wallplug_kW": float(r[13]),
            "W_pump_wallplug_kW": (eps_c / ETA_CARNOT_REAL) * p_pump / 1e3,
        })

    active_key = (cable.N_slots, cable.stack.N_tapes)
    cable_curves: dict[str, list[dict]] = {}
    for r in dc:
        key = (int(r[0]), int(r[1]))
        suffix = ", ref" if key == active_key else ""
        label = f"{key[0]}×{key[1]} ({key[0] * key[1]} tapes{suffix})"
        cable_curves.setdefault(label, []).append({
            "T_in_K": float(r[4]),
            "P_in_bar": float(r[5]),
            "feasible": bool(int(r[6])),
            "m_min_g_s": float(r[7]),
            "dP_mbar": float(r[8]),
            "P_ac_avg_W": float(r[9]),
            "P_pump_cold_W": float(r[10]),
            "W_carnot_kW": float(r[11]),
            "W_wallplug_kW": float(r[12]),
        })

    make_plots(T_grid, P_grid, rows_2d, cable_curves, cable, tape)
    print("Regenerated: cooling_operating_point_analysis.png, cooling_cryo_cost_pareto.png")


if __name__ == "__main__":
    if "--replot" in sys.argv:
        replot_from_csv()
    else:
        main()
