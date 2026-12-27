"""Verification suite for the 1D transient supercritical-helium cooling solver.

Runs four checks:
  1. Residual errors against closed-form analytical solutions (1D steady-state
     linear profile + Darcy-Weisbach dP, and transient exponential heating).
  2. Full double-pancake 1D energy balance, hot-spot diagnostics, and minimum
     mass-flow sizing across multiple (T_in, P_in) operating points.
  3. Temporal (dt) and spatial (cells per turn) mesh sensitivity studies.
  4. Compliance with all project constraints (HTS_Design.txt) + cable sweep.
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from data.conductors import StackedSlotCable, TapeStack
from data.materials import COPPER_DENSITY_KG_M3
from data.reference_design import (
    COOLING_INLET_PRESSURE_PA,
    COOLING_INLET_TEMPERATURE_K,
    COOLING_MAX_MASS_FLOW_KG_PER_S,
    CURRENT_RAMP_RATE_A_PER_S,
    REFERENCE_CURRENT_A,
    REQUIRED_TEMPERATURE_MARGIN_K,
    build_reference_conductor,
)
from geometry.double_pancake import DoublePancake
from geometry.solenoid_builder import SolenoidBuilder
from solvers.ac_loss import DoublePancakeACLossSolution, DoublePancakeACLossSolver
from solvers.conductor_field import ConductorFieldSample, ConductorFieldSolution
from solvers.cooling import HELIUM_CRITICAL_PRESSURE_PA, HeliumCoolingSolver
from utils.design_state import load_active_design
from utils.verification_report import record_verification_section, tee_to_file


def check_1_analytical_residuals(
    dp: DoublePancake,
    dp_field: ConductorFieldSolution,
    tape,
    cable: StackedSlotCable,
) -> dict:
    print("=" * 86)
    print("CHECK 1: ERRORI RESIDUI VS SOLUZIONI ANALITICHE ESATTE (1D)")
    print("=" * 86)

    ac_solver = DoublePancakeACLossSolver(dp, dp_field, tape)
    cool_solver = HeliumCoolingSolver(
        double_pancake=dp,
        loss_solver=ac_solver,
        tape=tape,
        tapes_per_stack=cable.stack.N_tapes,
        operating_current_A=REFERENCE_CURRENT_A,
    )

    # Build a synthetic constant-heat AC loss record with constant q' = 5.0 W/m over 1200 s
    q_const = 5.0  # W/m
    T_in = 10.0
    P_in = 10.0e5
    mdot_tot = 4.0e-3  # 2.0 g/s per branch
    mdot_b = 0.5 * mdot_tot
    dt = 0.5
    t_grid = np.arange(0.0, 1200.0 + 1e-9, dt)

    ordered_turns = dp.turn_indices
    turn_radii = np.array([dp.solenoid.layers[i].r_center for i in ordered_turns], dtype=float)
    turn_lengths = 2.0 * np.pi * turn_radii
    turn_power = (q_const * turn_lengths)[:, None] * np.ones((1, t_grid.size), dtype=float)

    synthetic_ac = DoublePancakeACLossSolution(
        operating_current_A=REFERENCE_CURRENT_A,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
        temperature_K=T_in,
        cycle_period_s=float(t_grid[-1]),
        energy_per_cycle_J=float(q_const * np.sum(turn_lengths) * t_grid[-1]),
        average_power_W=float(q_const * np.sum(turn_lengths)),
        minimum_local_Ic_A=200.0,
        dt_s=dt,
        time_s=t_grid,
        current_A=np.zeros_like(t_grid),
        power_total_W=np.sum(turn_power, axis=0),
        turn_indices=ordered_turns,
        turn_radii_m=turn_radii,
        turn_lengths_m=turn_lengths,
        turn_power_W=turn_power,
        turn_energy_J=q_const * turn_lengths * t_grid[-1],
    )

    const_props = {
        "rho_he": 45.0,       # kg/m^3
        "cp_he": 5200.0,      # J/(kg*K)
        "mu_he": 2.5e-6,      # Pa*s
        "k_he": 0.025,        # W/(m*K)
        "h_conv": 1500.0,     # W/(m^2*K)
        "cp_solid": 1.0,      # J/(kg*K)
        "k_solid": 0.0,       # W/(m*K)
    }

    # 1A. Steady-state 1D linear profile + Darcy-Weisbach pressure drop
    sol_ss = cool_solver.simulate_transient(
        inlet_temperature_K=T_in,
        pressure_Pa=P_in,
        total_mass_flow_kg_per_s=mdot_tot,
        ac_loss=synthetic_ac,
        n_cells_per_turn=10,
        constant_properties=const_props,
        disable_axial_conduction=True,
    )

    Dh = cable.helium_channel_diameter
    P_wet = np.pi * Dh
    A_he = cable.A_he
    # Note: finite-volume upwind steady solution has exact cell-exit temperature T_he(s_exit) = T_in + q'*s_exit/(mdot_b*cp)
    # Using s_exit (cumulative cell length) eliminates the half-cell upwind offset for exact verification:
    ds_cell = np.diff(np.concatenate(([0.0], sol_ss.s_m * 0.0)))  # reconstruct from s_m via branch_length
    L_branch = sol_ss.branch_length_m
    # Reconstruct exact cell right boundaries:
    s_exits = np.zeros_like(sol_ss.s_m)
    prev_edge = 0.0
    for i, sc in enumerate(sol_ss.s_m):
        right_edge = 2.0 * sc - prev_edge
        s_exits[i] = right_edge
        prev_edge = right_edge

    T_he_exact = T_in + (q_const / (mdot_b * const_props["cp_he"])) * s_exits
    T_s_exact = T_he_exact + q_const / (const_props["h_conv"] * P_wet)
    err_The = float(np.max(np.abs(sol_ss.T_he_history_K[:, -1] - T_he_exact)))
    err_Ts = float(np.max(np.abs(sol_ss.T_solid_history_K[:, -1] - T_s_exact)))
    rel_The = 100.0 * err_The / (T_he_exact[-1] - T_in)
    rel_Ts = 100.0 * err_Ts / (T_s_exact[-1] - T_in)

    Re_exact = mdot_b * Dh / (const_props["mu_he"] * A_he)
    f_exact = (0.790 * np.log(Re_exact) - 1.64) ** (-2.0)
    dP_exact = f_exact * (L_branch / Dh) * (mdot_b ** 2) / (2.0 * const_props["rho_he"] * (A_he ** 2))
    err_dP_pct = 100.0 * abs(sol_ss.max_pressure_drop_Pa - dP_exact) / dP_exact

    print("1A. Stazionario 1D uniforme (q'=5 W/m, L=%.2f m, m_b=2 g/s, prop. costanti):" % L_branch)
    print(f"    T_He(L) : num={sol_ss.T_he_history_K[-1, -1]:.6f} K | exact={T_he_exact[-1]:.6f} K | max err={err_The:.3e} K ({rel_The:.3e}%)")
    print(f"    T_sol(L): num={sol_ss.T_solid_history_K[-1, -1]:.6f} K | exact={T_s_exact[-1]:.6f} K | max err={err_Ts:.3e} K ({rel_Ts:.3e}%)")
    print(f"    dP_tot  : num={sol_ss.max_pressure_drop_Pa/1e2:.6f} mbar | exact={dP_exact/1e2:.6f} mbar | err={err_dP_pct:.3e}%")
    print(f"    Bilancio energetico discreto (stazionario): rel_err={sol_ss.discrete_energy_balance_rel_error:.3e}")
    assert rel_The < 1e-4 and rel_Ts < 1e-4 and err_dP_pct < 1e-10 and sol_ss.discrete_energy_balance_rel_error < 1e-12

    # 1B. Transient exponential relaxation (high flow -> T_He ~ T_in, large solid cp -> tau ~ 10 s)
    t_tr = np.arange(0.0, 40.0 + 1e-9, 0.05)
    turn_power_tr = (q_const * turn_lengths)[:, None] * np.ones((1, t_tr.size), dtype=float)
    syn_tr = DoublePancakeACLossSolution(
        operating_current_A=REFERENCE_CURRENT_A,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
        temperature_K=T_in,
        cycle_period_s=float(t_tr[-1]),
        energy_per_cycle_J=float(q_const * np.sum(turn_lengths) * t_tr[-1]),
        average_power_W=float(q_const * np.sum(turn_lengths)),
        minimum_local_Ic_A=200.0,
        dt_s=0.05,
        time_s=t_tr,
        current_A=np.zeros_like(t_tr),
        power_total_W=np.sum(turn_power_tr, axis=0),
        turn_indices=ordered_turns,
        turn_radii_m=turn_radii,
        turn_lengths_m=turn_lengths,
        turn_power_W=turn_power_tr,
        turn_energy_J=q_const * turn_lengths * t_tr[-1],
    )
    const_tr = {
        "rho_he": 45.0,
        "cp_he": 5200.0,
        "mu_he": 2.5e-6,
        "k_he": 0.025,
        "h_conv": 100.0,       # W/(m^2*K) -> clear thermal time constant
        "cp_solid": 10.0,      # J/(kg*K)
        "k_solid": 0.0,
    }
    sol_tr = cool_solver.simulate_transient(
        inlet_temperature_K=T_in,
        pressure_Pa=P_in,
        total_mass_flow_kg_per_s=10.0,  # huge flow so cell 0 stays at T_in
        ac_loss=syn_tr,
        n_cells_per_turn=4,
        constant_properties=const_tr,
        disable_axial_conduction=True,
    )
    A_cu = cool_solver._copper_area_m2()
    tau = (COPPER_DENSITY_KG_M3 * const_tr["cp_solid"] * A_cu) / (const_tr["h_conv"] * P_wet)
    dT_inf = q_const / (const_tr["h_conv"] * P_wet)
    T_s0_exact = T_in + dT_inf * (1.0 - np.exp(-t_tr / tau))
    err_tr = float(np.max(np.abs(sol_tr.T_solid_history_K[0, :] - T_s0_exact)))
    rel_tr = 100.0 * err_tr / dT_inf
    print(f"1B. Transitorio esponenziale solido (tau={tau:.3f} s, dt=0.05 s):")
    print(f"    dT_inf={dT_inf:.4f} K | max |T_s(t) - T_exact(t)| = {err_tr:.3e} K ({rel_tr:.3f}% di dT_inf)")
    assert rel_tr < 0.5
    print("CHECK 1: PASS\n")
    return {
        "steady_T_err_pct": float(max(rel_The, rel_Ts)),
        "steady_dP_err_pct": float(err_dP_pct),
        "transient_err_pct": float(rel_tr),
        "check_1_ok": True,
    }


def check_2_energy_balance_and_sizing(
    dp: DoublePancake,
    dp_field: ConductorFieldSolution,
    tape,
    cable: StackedSlotCable,
) -> tuple[HeliumCoolingSolver, DoublePancakeACLossSolution, object]:
    print("=" * 86)
    print("CHECK 2: BILANCIO ENERGETICO 1D & RICERCA PORTATA MINIMA (m_dot_min)")
    print("=" * 86)

    ac_solver = DoublePancakeACLossSolver(dp, dp_field, tape)
    cool_solver = HeliumCoolingSolver(
        double_pancake=dp,
        loss_solver=ac_solver,
        tape=tape,
        tapes_per_stack=cable.stack.N_tapes,
        operating_current_A=REFERENCE_CURRENT_A,
        required_margin_K=REQUIRED_TEMPERATURE_MARGIN_K,
    )

    # Evaluate representative operating points within [4.5-50 K] and [5-20 bar]
    print(
        f"Confronto punti operativi (cavo {cable.N_slots}x{cable.stack.N_tapes} = "
        f"{cable.N_slots * cable.stack.N_tapes} tape, "
        f"T_cs({dp_field.peak.Bmag_T:.2f}T, 50kA) = "
        f"{cable.current_sharing_temperature(dp_field.peak.Bmag_T, REFERENCE_CURRENT_A):.2f} K):"
    )
    print(
        f"{'T_in [K]':>8} {'P_in [bar]':>10} {'m_min [g/s]':>12} {'dTcs_min [K]':>13} "
        f"{'Ts_max [K]':>11} {'Tout_max [K]':>13} {'dP [mbar]':>10} {'Re_min':>9} {'Status':>8}"
    )

    ref_T_in = float(COOLING_INLET_TEMPERATURE_K)
    ref_P_in_bar = float(COOLING_INLET_PRESSURE_PA / 1e5)
    ref_cooling = None
    ref_ac = None
    sweep_points = [(4.5, 6.0), (10.0, 10.0), (13.0, 10.0), (14.0, 10.0), (14.5, 10.0)]
    if not any(np.isclose(t, ref_T_in) and np.isclose(p, ref_P_in_bar) for t, p in sweep_points):
        sweep_points.append((ref_T_in, ref_P_in_bar))
        sweep_points.sort()
    for T_in, P_in_bar in sweep_points:
        cool_sol, ac_sol = cool_solver.compute(
            inlet_temperature_K=T_in,
            pressure_Pa=P_in_bar * 1e5,
            maximum_mass_flow_kg_per_s=COOLING_MAX_MASS_FLOW_KG_PER_S,
            ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
            dt_s=0.5,
            n_cells_per_turn=8,
        )
        m_str = f"{cool_sol.minimum_mass_flow_kg_per_s*1e3:12.3f}" if np.isfinite(cool_sol.minimum_mass_flow_kg_per_s) else f"{'INFEAS':>12}"
        status = "PASS" if cool_sol.passes_available_flow_limit else "FAIL"
        print(
            f"{T_in:8.1f} {P_in_bar:10.1f} {m_str} {cool_sol.minimum_temperature_margin_K:13.3f} "
            f"{cool_sol.max_solid_temperature_K:11.2f} {cool_sol.max_outlet_temperature_K:13.2f} "
            f"{cool_sol.max_pressure_drop_Pa/1e2:10.2f} {cool_sol.min_reynolds_number:9.0f} {status:>8}"
        )
        if np.isclose(T_in, ref_T_in) and np.isclose(P_in_bar, ref_P_in_bar):
            ref_cooling = cool_sol
            ref_ac = ac_sol

    assert ref_cooling is not None and ref_ac is not None
    # Detailed report at nominal operating point (and comparison at 10 K, 10 bar, m_dot = 3.5 g/s)
    c_10k = cool_solver.simulate_transient(
        inlet_temperature_K=10.0,
        pressure_Pa=10.0e5,
        total_mass_flow_kg_per_s=3.5e-3,
        ac_loss=ref_ac,
        n_cells_per_turn=8,
    )

    for label, c in [
        (f"Punto operativo nominale (T_in={ref_T_in:.1f} K, P_in={ref_P_in_bar:g} bar, m_dot=m_min)", ref_cooling),
        ("Punto con margine ampio (T_in=10.0 K, P_in=10 bar, m_dot=3.5 g/s)", c_10k),
    ]:
        print(f"\n--- {label} ---")
        print(f"  Portata totale / per ramo      : {c.operating_mass_flow_kg_per_s*1e3:.3f} / {c.branch_mass_flow_kg_per_s*1e3:.3f} g/s")
        print(f"  Minimo margine dT_cs           : {c.minimum_temperature_margin_K:.3f} K (> 5 K: {c.meets_margin_requirement})")
        print(
            f"    -> posizione / istante       : s={c.minimum_margin_position_m:.2f} m (su {c.branch_length_m:.2f} m), "
            f"t={c.minimum_margin_time_s:.1f} s, B={c.minimum_margin_field_T:.2f} T, "
            f"T_sol={c.minimum_margin_T_solid_K:.2f} K, T_cs={c.minimum_margin_T_cs_K:.2f} K"
        )
        print(
            f"  Hot spot termico T_solid,max   : {c.max_solid_temperature_K:.2f} K a s={c.max_solid_temp_position_m:.2f} m, "
            f"t={c.max_solid_temp_time_s:.1f} s (T_He,max={c.max_helium_temperature_K:.2f} K, "
            f"T_SS,max={c.max_jacket_temperature_K:.2f} K)"
        )
        print(f"  T_out max / finale (t=515 s)   : {c.max_outlet_temperature_K:.2f} K / {c.final_outlet_temperature_K:.2f} K")
        print(
            f"  Caduta di pressione max dP     : {c.max_pressure_drop_Pa/1e2:.2f} mbar "
            f"(P_out,min = {c.min_outlet_pressure_Pa/1e5:.3f} bar > 2.275 bar)"
        )
        print(
            f"  Reynolds / h_conv range        : Re = [{c.min_reynolds_number:.0f}, {c.max_reynolds_number:.0f}], "
            f"h = [{c.min_convection_h_W_m2K:.0f}, {c.max_convection_h_W_m2K:.0f}] W/(m^2*K)"
        )
        print(f"  Iterazioni accoppiamento EM-TH : {c.em_thermal_iterations}")
        print("  Bilancio energetico 1D (totale DP = 2 rami simmetrici, 0-515 s):")
        print(f"    E_AC immessa                 : {c.energy_ac_in_J/1e3:8.4f} kJ (vs AC solver {ref_ac.energy_per_cycle_J/1e3:.4f} kJ)")
        print(f"    E_adv discreta (elio)        : {c.energy_advected_discrete_J/1e3:8.4f} kJ")
        print(f"    E_adv entalpica (CoolProp)   : {c.energy_advected_enthalpy_J/1e3:8.4f} kJ")
        print(f"    dE_accumulata elio           : {c.energy_stored_he_J/1e3:8.4f} kJ")
        print(f"    dE_accumulata Cu + HTS       : {c.energy_stored_solid_J/1e3:8.4f} kJ")
        print(f"    dE_accumulata jacket SS      : {c.energy_stored_ss_J/1e3:8.4f} kJ")
        print(f"    Residuo bilancio discreto    : {c.discrete_energy_balance_rel_error*100:.3e}%")
        print(f"    Residuo bilancio entalpico   : {c.enthalpy_energy_balance_rel_error*100:.3f}%")
        assert c.discrete_energy_balance_rel_error < 1e-12
        assert c.enthalpy_energy_balance_rel_error < 0.02

    print("CHECK 2: PASS\n")
    return cool_solver, ref_ac, ref_cooling


def check_3_sensitivity(
    cool_solver: HeliumCoolingSolver,
    ac_solver: DoublePancakeACLossSolver,
    ref_cooling,
) -> None:
    print("=" * 86)
    print("CHECK 3: SENSIBILITA A GRIGLIA TEMPORALE (dt) E SPAZIALE (celle/spira)")
    print("=" * 86)

    T_in = float(ref_cooling.inlet_temperature_K)
    P_in = float(ref_cooling.pressure_Pa)
    m_fixed = ref_cooling.operating_mass_flow_kg_per_s

    # 3A. Temporal sensitivity at fixed spatial mesh (8 cells/turn = 80 cells/branch)
    dts = (2.0, 1.0, 0.5, 0.25, 0.125)
    t_runs = []
    for dt in dts:
        ac_dt = ac_solver.compute(
            operating_current_A=REFERENCE_CURRENT_A,
            ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
            temperature_K=15.0,
            dt_s=dt,
            spatial_mode="per_turn",
        )
        c_dt = cool_solver.simulate_transient(
            inlet_temperature_K=T_in,
            pressure_Pa=P_in,
            total_mass_flow_kg_per_s=m_fixed,
            ac_loss=ac_dt,
            n_cells_per_turn=8,
        )
        t_runs.append(c_dt)

    ref_t = t_runs[-1]
    print(f"3A. Sensibilita temporale dt (T_in={T_in:.1f} K, P_in={P_in/1e5:g} bar, m_dot={m_fixed*1e3:.3f} g/s, 8 celle/spira):")
    print(f"{'dt [s]':>7} {'N_t':>6} {'dTcs_min [K]':>13} {'Ts_max [K]':>11} {'Tout_max [K]':>13} {'dP [mbar]':>10} {'err dTcs [%]':>13}")
    for c in t_runs:
        rel_m = 100.0 * (c.minimum_temperature_margin_K - ref_t.minimum_temperature_margin_K) / ref_t.minimum_temperature_margin_K
        print(
            f"{c.dt_s:7.3f} {c.time_s.size:6d} {c.minimum_temperature_margin_K:13.4f} "
            f"{c.max_solid_temperature_K:11.4f} {c.max_outlet_temperature_K:13.4f} "
            f"{c.max_pressure_drop_Pa/1e2:10.3f} {rel_m:+13.4f}"
        )
    diff_dt_05 = abs(t_runs[2].minimum_temperature_margin_K - ref_t.minimum_temperature_margin_K) / ref_t.minimum_temperature_margin_K * 100.0
    print(f"Variazione |dTcs(0.5 s) - dTcs(0.125 s)| = {diff_dt_05:.4f}% (< 1.0% -> convergenza confermata)")
    assert diff_dt_05 < 1.0

    # 3B. Spatial sensitivity at fixed dt = 0.5 s
    ac_05 = ac_solver.compute(
        operating_current_A=REFERENCE_CURRENT_A,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
        temperature_K=15.0,
        dt_s=0.5,
        spatial_mode="per_turn",
    )
    cpts = (2, 4, 8, 16)
    s_runs = []
    for cpt in cpts:
        c_sp = cool_solver.simulate_transient(
            inlet_temperature_K=T_in,
            pressure_Pa=P_in,
            total_mass_flow_kg_per_s=m_fixed,
            ac_loss=ac_05,
            n_cells_per_turn=cpt,
        )
        s_runs.append(c_sp)

    ref_s = s_runs[-1]
    print(f"\n3B. Sensibilita spaziale celle/spira (dt=0.5 s, T_in={T_in:.1f} K, P_in={P_in/1e5:g} bar, m_dot={m_fixed*1e3:.3f} g/s):")
    print(f"{'celle/sp':>9} {'N_x':>5} {'ds [m]':>8} {'dTcs_min [K]':>13} {'Ts_max [K]':>11} {'Tout_max [K]':>13} {'err dTcs [%]':>13}")
    for c in s_runs:
        rel_s = 100.0 * (c.minimum_temperature_margin_K - ref_s.minimum_temperature_margin_K) / ref_s.minimum_temperature_margin_K
        print(
            f"{c.n_cells_per_turn:9d} {c.s_m.size:5d} {c.branch_length_m/c.s_m.size:8.3f} "
            f"{c.minimum_temperature_margin_K:13.4f} {c.max_solid_temperature_K:11.4f} "
            f"{c.max_outlet_temperature_K:13.4f} {rel_s:+13.4f}"
        )
    diff_sp_8 = abs(s_runs[2].minimum_temperature_margin_K - ref_s.minimum_temperature_margin_K) / ref_s.minimum_temperature_margin_K * 100.0
    print(f"Variazione |dTcs(8 c/sp) - dTcs(16 c/sp)| = {diff_sp_8:.4f}% (< 1.0% -> convergenza confermata)")
    assert diff_sp_8 < 1.0
    print("CHECK 3: PASS\n")
    return {
        "dt_conv_pct": float(diff_dt_05),
        "spatial_conv_pct": float(diff_sp_8),
        "check_3_ok": True,
    }


def check_4_constraints_and_cables(
    dp: DoublePancake,
    dp_field: ConductorFieldSolution,
    tape,
    cable: StackedSlotCable,
    ref_cooling,
) -> None:
    print("=" * 86)
    print("CHECK 4: RISPETTO DEI VINCOLI DI PROGETTO (HTS_Design.txt) & TEST PARAMETRICO CAVO")
    print("=" * 86)

    # 4A. Constraint compliance checklist on reference cooling point
    all_finite = (
        bool(np.all(np.isfinite(ref_cooling.T_he_history_K)))
        and bool(np.all(np.isfinite(ref_cooling.T_solid_history_K)))
        and bool(np.all(np.isfinite(ref_cooling.P_history_Pa)))
    )
    t_above_inlet = (
        float(np.min(ref_cooling.T_he_history_K)) >= ref_cooling.inlet_temperature_K - 1e-9
        and float(np.min(ref_cooling.T_solid_history_K)) >= ref_cooling.inlet_temperature_K - 1e-9
    )

    checks = [
        ("T_in in [4.5, 50] K", 4.5 <= ref_cooling.inlet_temperature_K <= 50.0, f"{ref_cooling.inlet_temperature_K:.1f} K"),
        ("P_in in [5, 20] bar", 5.0 <= ref_cooling.pressure_Pa / 1e5 <= 20.0, f"{ref_cooling.pressure_Pa/1e5:.1f} bar"),
        ("m_dot_min <= 15 g/s", ref_cooling.minimum_mass_flow_kg_per_s <= 15.0e-3, f"{ref_cooling.minimum_mass_flow_kg_per_s*1e3:.3f} g/s"),
        ("dT_cs,min > 5.0 K", ref_cooling.minimum_temperature_margin_K >= 5.0, f"{ref_cooling.minimum_temperature_margin_K:.3f} K"),
        ("P_out,min > P_crit (2.275 bar)", ref_cooling.min_outlet_pressure_Pa > HELIUM_CRITICAL_PRESSURE_PA, f"{ref_cooling.min_outlet_pressure_Pa/1e5:.3f} bar"),
        ("Regime turbolento Re >= 3000", ref_cooling.turbulent_regime_ok, f"Re_min = {ref_cooling.min_reynolds_number:.0f}"),
        ("Stati finiti & T >= T_in", all_finite and t_above_inlet, f"T_min = {float(np.min(ref_cooling.T_he_history_K)):.2f} K"),
    ]
    print(f"{'Vincolo':<34} {'Valore':<24} {'Esito':>6}")
    for name, ok, val in checks:
        print(f"{name:<34} {val:<24} {'PASS' if ok else 'FAIL':>6}")
        assert ok, f"Constraint failed: {name} ({val})"

    # 4B. Parametric cable comparison at the reference operating point
    T_ref = float(ref_cooling.inlet_temperature_K)
    P_ref = float(ref_cooling.pressure_Pa)
    print(
        f"\n4B. Test parametrico configurazione cavo "
        f"(T_in={T_ref:.1f} K, P_in={P_ref/1e5:g} bar, dt=0.5 s, 8 celle/spira):"
    )
    print(f"{'Layout cavo':<18} {'Tape':>5} {'T_cs(15T) [K]':>14} {'m_min [g/s]':>12} {'dTcs_min [K]':>13} {'Ts_max [K]':>11} {'dP [mbar]':>10}")
    for n_slots, n_tapes in [(4, 76), (6, 52), (4, 90)]:
        test_cab = StackedSlotCable(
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
        test_sol = SolenoidBuilder._build_from_counts(
            test_cab,
            dp.solenoid.r_inner,
            dp.solenoid.n_axial * test_cab.conduit_side,
            REFERENCE_CURRENT_A,
            dp.solenoid.n_radial,
            dp.solenoid.n_axial,
        )
        test_dp = DoublePancake.from_equatorial_rows(test_sol)
        test_ac_solver = DoublePancakeACLossSolver(test_dp, dp_field, tape)
        test_cool, _ = HeliumCoolingSolver(
            double_pancake=test_dp,
            loss_solver=test_ac_solver,
            tape=tape,
            tapes_per_stack=n_tapes,
            operating_current_A=REFERENCE_CURRENT_A,
            required_margin_K=REQUIRED_TEMPERATURE_MARGIN_K,
        ).compute(
            inlet_temperature_K=T_ref,
            pressure_Pa=P_ref,
            maximum_mass_flow_kg_per_s=COOLING_MAX_MASS_FLOW_KG_PER_S,
            ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
            dt_s=0.5,
            n_cells_per_turn=8,
        )
        t_cs_15 = test_cab.current_sharing_temperature(15.0, REFERENCE_CURRENT_A)
        print(
            f"{f'{n_slots} slot x {n_tapes} tape':<18} {n_slots*n_tapes:5d} {t_cs_15:14.2f} "
            f"{test_cool.minimum_mass_flow_kg_per_s*1e3:12.3f} {test_cool.minimum_temperature_margin_K:13.3f} "
            f"{test_cool.max_solid_temperature_K:11.2f} {test_cool.max_pressure_drop_Pa/1e2:10.2f}"
        )
        assert test_cool.passes_available_flow_limit

    print("CHECK 4: PASS")
    print("=" * 86)


def main() -> None:
    with tee_to_file("verification_cooling.txt"):
        tape, cable, sol, dp, dp_field = load_active_design()

        m1 = check_1_analytical_residuals(dp, dp_field, tape, cable)
        cool_solver, _, ref_cooling = check_2_energy_balance_and_sizing(dp, dp_field, tape, cable)
        m3 = check_3_sensitivity(cool_solver, DoublePancakeACLossSolver(dp, dp_field, tape), ref_cooling)
        check_4_constraints_and_cables(dp, dp_field, tape, cable, ref_cooling)

    record_verification_section(
        "cooling",
        {
            **m1,
            "discrete_energy_err_pct": float(ref_cooling.discrete_energy_balance_rel_error * 100.0),
            "enthalpy_energy_err_pct": float(ref_cooling.enthalpy_energy_balance_rel_error * 100.0),
            "check_2_ok": True,
            **m3,
            "T_ref_K": float(ref_cooling.inlet_temperature_K),
            "m_min_ref_g_s": float(ref_cooling.minimum_mass_flow_kg_per_s * 1e3),
            "check_4_ok": True,
        },
    )


if __name__ == "__main__":
    main()
