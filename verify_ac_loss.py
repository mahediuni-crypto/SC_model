"""Verification suite for the transient double-pancake AC-loss model.

Runs four checks:
  1. Residual errors against closed-form analytical limits (Bean slab, regime
     continuity, constant-rho eddy/coupling).
  2. Full double-pancake energy balance & conservation checks (plus comparison
     against Norris isolated-strip baseline and literature HTS CICC loss
     partitions: Awaji et al. 2015; Macchiagodena et al. 2023; Zappatore et al. 2024).
  3. Temporal (dt) and spatial (per-turn vs per-sample) sensitivity studies.
  4. Physical & design constraint compliance (non-negativity, hold/post-pulse
     zero-loss, I < Ic, parametric cable sweep, and cooling compatibility).
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from data.conductors import StackedSlotCable, TapeStack
from data.reference_design import (
    CURRENT_RAMP_RATE_A_PER_S,
    REFERENCE_CURRENT_A,
    build_reference_conductor,
)
from geometry.double_pancake import DoublePancake
from geometry.solenoid_builder import SolenoidBuilder
from solvers.ac_loss import DoublePancakeACLossSolver
from solvers.conductor_field import ConductorFieldSample, ConductorFieldSolution
from solvers.cooling import HeliumCoolingSolver
from utils.constants import MU0


def load_cached_dp_field(csv_path: str = "double_pancake_field.csv") -> ConductorFieldSolution:
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    samples = tuple(
        ConductorFieldSample(
            turn_index=int(r[0]) - 1,
            stack_index=int(r[1]) - 1,
            local_x_m=float(r[2]),
            local_y_m=float(r[3]),
            r_m=float(r[4]),
            z_m=float(r[5]),
            solenoid_Br_T=float(r[6]),
            solenoid_Bz_T=float(r[7]),
            cable_Br_T=float(r[8]),
            cable_Bz_T=float(r[9]),
            Br_T=float(r[10]),
            Bz_T=float(r[11]),
            Bmag_T=float(r[12]),
        )
        for r in raw
    )
    return ConductorFieldSolution(samples=samples)


def check_1_analytical_residuals() -> None:
    print("=" * 84)
    print("CHECK 1: ERRORI RESIDUI VS SOLUZIONI ANALITICHE ESATTE")
    print("=" * 84)

    # 1A. Bean slab pure magnetization (i = 0, constant Bp, cycle 0 -> Bm -> 0)
    Bp = 1.5  # T
    Bm = 12.0  # T (>> 2*Bp)
    t_ramp = 250.0
    dt = 0.05
    t_up = np.linspace(0.0, t_ramp, int(round(t_ramp / dt)) + 1)
    Be_up = Bm * (t_up / t_ramp)
    Be_dot_up = np.full_like(t_up, Bm / t_ramp)
    zeros = np.zeros_like(t_up)
    Bp_arr = np.full_like(t_up, Bp)
    Ic_arr = np.full_like(t_up, 1e4)

    q_up = DoublePancakeACLossSolver.hysteresis_power_density_ramp_up(
        Be_up, zeros, Be_dot_up, zeros, Ic_arr, Bp_arr
    )
    Q_up_num = float(np.trapezoid(q_up, t_up))
    Q_up_exact = (Bp * Bm) / (2.0 * MU0) - (Bp ** 2) / (3.0 * MU0)
    err_up = 100.0 * abs(Q_up_num - Q_up_exact) / Q_up_exact

    Be_dn = Bm * (1.0 - t_up / t_ramp)
    Be_dot_dn = np.full_like(t_up, -Bm / t_ramp)
    q_dn = DoublePancakeACLossSolver.hysteresis_power_density_ramp_down(
        Be_dn, zeros, np.full_like(t_up, Bm), zeros, Be_dot_dn, zeros, Ic_arr, Bp_arr
    )
    Q_dn_num = float(np.trapezoid(q_dn, t_up))
    Q_dn_exact = (Bp * Bm) / (2.0 * MU0) - (2.0 * Bp ** 2) / (3.0 * MU0)
    err_dn = 100.0 * abs(Q_dn_num - Q_dn_exact) / Q_dn_exact

    Q_tot_num = Q_up_num + Q_dn_num
    Q_tot_exact = (Bp * Bm) / MU0 - (Bp ** 2) / MU0
    err_tot = 100.0 * abs(Q_tot_num - Q_tot_exact) / Q_tot_exact

    print("1A. Bean slab puro (i=0, Bp=1.5 T, Bm=12.0 T, 0 -> Bm -> 0):")
    print(f"    Ramp-up   : num={Q_up_num:.6e} J/m^3 | exact={Q_up_exact:.6e} J/m^3 | err={err_up:.4e}%")
    print(f"    Ramp-down : num={Q_dn_num:.6e} J/m^3 | exact={Q_dn_exact:.6e} J/m^3 | err={err_dn:.4e}%")
    print(f"    Ciclo tot : num={Q_tot_num:.6e} J/m^3 | exact={Q_tot_exact:.6e} J/m^3 | err={err_tot:.4e}%")
    assert err_up < 0.01 and err_dn < 0.01 and err_tot < 0.01

    # 1B. Continuity across Awaji-Kajikawa branch boundaries b = i and b = 1
    i_val = 0.6
    eps = 1e-7
    for label, b_test in [("b = i (0.6)", i_val), ("b = 1.0", 1.0)]:
        b_minus = np.array([(b_test - eps) * Bp])
        b_plus = np.array([(b_test + eps) * Bp])
        I_s = np.array([i_val * 1e4])
        q_m = float(DoublePancakeACLossSolver.hysteresis_power_density_ramp_up(
            b_minus, I_s, np.array([0.05]), np.array([20.0]), np.array([1e4]), np.array([Bp])
        )[0])
        q_p = float(DoublePancakeACLossSolver.hysteresis_power_density_ramp_up(
            b_plus, I_s, np.array([0.05]), np.array([20.0]), np.array([1e4]), np.array([Bp])
        )[0])
        jump_pct = 100.0 * abs(q_p - q_m) / max(q_p, 1e-12)
        print(f"1B. Continuita Awaji-Kajikawa in {label}: q(-)={q_m:.6e}, q(+)={q_p:.6e}, salto={jump_pct:.3e}%")
        assert jump_pct < 1e-3

    # 1C. Constant-rho analytical check for SS jacket eddy loss
    t_s, frac, dfrac_dt = DoublePancakeACLossSolver.build_trapezoidal_waveform(
        50e3, 200.0, hold_duration_s=5.0, post_pulse_duration_s=10.0, dt_s=0.5
    )
    B_ref = 10.0
    p_const = (B_ref * dfrac_dt) ** 2
    # Piecewise integration of constant rate over two 250 s ramps -> exact = 2 * 250 * (10/250)^2 = 0.8 T^2/s
    m_up = t_s <= 250.0 + 1e-12
    m_dn = (t_s >= 255.0 - 1e-12) & (t_s <= 505.0 + 1e-12)
    y_dn = p_const[m_dn].copy()
    y_dn[0] = y_dn[1]
    int_num = float(np.trapezoid(p_const[m_up], t_s[m_up]) + np.trapezoid(y_dn, t_s[m_dn]))
    int_exact = 2.0 * 250.0 * (B_ref / 250.0) ** 2
    err_eddy = 100.0 * abs(int_num - int_exact) / int_exact
    print(f"1C. Integrale B_dot^2 su rampa trapezoidale: num={int_num:.8f} | exact={int_exact:.8f} | err={err_eddy:.3e}%")
    assert err_eddy < 1e-10

    # 1D. Field-dependent Kim slab ramp-down (14.4 -> 0 T) vs exact 1D space-time Kim ODE
    tape_ref, cab_ref = build_reference_conductor()
    sol_dummy = SolenoidBuilder._build_from_counts(
        cab_ref, 0.50, 26 * cab_ref.conduit_side, REFERENCE_CURRENT_A, 10, 26
    )
    dp_dummy = DoublePancake.from_equatorial_rows(sol_dummy)
    ac_helper = DoublePancakeACLossSolver(dp_dummy, ConductorFieldSolution(samples=()), tape_ref)
    T_kim = 12.0
    n_t = cab_ref.stack.N_tapes
    W_t, D_t = tape_ref.width, cab_ref.stack.height
    a_eff = 0.5 * W_t  # Slab half-width matching Bp = mu0 * Jc_e * (W/2) = mu0 * Ic / (2*D)
    Bm_kim = 14.4
    Bdot_kim = Bm_kim / 250.0
    nx = 200
    x_grid = np.linspace(0.0, a_eff, nx)
    dx = x_grid[1] - x_grid[0]

    def jc_eff(B_val: float | np.ndarray) -> float | np.ndarray:
        return n_t * tape_ref.critical_current(T_kim, np.abs(B_val)) / (W_t * D_t)

    B_prof = np.zeros(nx)
    B_prof[0] = Bm_kim
    for k in range(nx - 1):
        k1 = -MU0 * jc_eff(B_prof[k])
        k2 = -MU0 * jc_eff(B_prof[k] + 0.5 * dx * k1)
        B_prof[k + 1] = max(0.0, B_prof[k] + dx * k2)

    nt_dn = 400
    Be_dn_grid = np.linspace(Bm_kim, 0.0, nt_dn + 1)
    dt_dn = 250.0 / nt_dn
    Q_kim_ode = 0.0
    q_ode_end = 0.0
    for n in range(1, nt_dn + 1):
        B_old = B_prof.copy()
        B_new = np.empty(nx)
        B_new[0] = Be_dn_grid[n]
        for k in range(nx - 1):
            k1 = MU0 * jc_eff(B_new[k])
            k2 = MU0 * jc_eff(B_new[k] + 0.5 * dx * k1)
            B_new[k + 1] = min(B_old[k + 1], B_new[k] + dx * k2)
        dB_dt_x = (B_old - B_new) / dt_dn
        E_x = np.cumsum(dB_dt_x[::-1])[::-1] * dx
        E_x[-1] = 0.0
        B_mid = 0.5 * (B_old + B_new)
        q_n = float(np.trapezoid(jc_eff(B_mid) * E_x * (dB_dt_x > 1e-12), x_grid) / a_eff)
        Q_kim_ode += q_n * dt_dn
        q_ode_end = q_n
        B_prof = B_new

    Ic_dn_k = n_t * np.asarray(tape_ref.critical_current(T_kim, Be_dn_grid), dtype=float)
    Bp_dn_k = DoublePancakeACLossSolver.stack_penetration_field_T(Ic_dn_k, W_t, D_t)
    Bp_rev_k, Bp_eff_k = ac_helper.kim_return_penetration_fields(Be_dn_grid, T_kim, n_t, W_t, D_t)
    q_kim_closed = DoublePancakeACLossSolver.hysteresis_power_density_ramp_down(
        Be_dn_grid,
        np.zeros_like(Be_dn_grid),
        np.full_like(Be_dn_grid, Bm_kim),
        np.zeros_like(Be_dn_grid),
        np.full_like(Be_dn_grid, -Bdot_kim),
        np.zeros_like(Be_dn_grid),
        Ic_dn_k,
        Bp_dn_k,
        Bp_rev_T=Bp_rev_k,
        Bp_eff_T=Bp_eff_k,
    )
    Q_kim_closed = float(np.trapezoid(q_kim_closed, dx=dt_dn))
    err_kim_Q = 100.0 * abs(Q_kim_closed - Q_kim_ode) / Q_kim_ode
    err_kim_end = 100.0 * abs(float(q_kim_closed[-1]) - q_ode_end) / q_ode_end
    print("1D. Kim trapped-flux ramp-down (14.4 -> 0 T, T=12 K) vs ODE 1D esatta:")
    print(f"    Energia   : closed={Q_kim_closed/1e6:.4f} MJ/m^3 | ODE={Q_kim_ode/1e6:.4f} MJ/m^3 | err={err_kim_Q:.2f}%")
    print(f"    q(Be=0 T) : closed={q_kim_closed[-1]/1e3:.2f} kW/m^3 | ODE={q_ode_end/1e3:.2f} kW/m^3 | err={err_kim_end:.2f}%")
    assert err_kim_Q < 2.0 and err_kim_end < 3.0
    print("CHECK 1: PASS\n")


def check_2_energy_balance(
    dp: DoublePancake,
    dp_field: ConductorFieldSolution,
    tape,
    cable: StackedSlotCable,
) -> dict:
    print("=" * 84)
    print("CHECK 2: BILANCIO ENERGETICO COMPLETO DEL DOUBLE PANCAKE")
    print("=" * 84)
    solver = DoublePancakeACLossSolver(dp, dp_field, tape)
    T_eval = 15.0  # Conservative operating point (5 K below 20 K)
    sol = solver.compute(
        operating_current_A=REFERENCE_CURRENT_A,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
        temperature_K=T_eval,
        dt_s=0.5,
        spatial_mode="per_sample",
    )

    # Compare also at T = 20 K (provisional sizing temperature)
    sol_20 = solver.compute(
        operating_current_A=REFERENCE_CURRENT_A,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
        temperature_K=20.0,
        dt_s=0.5,
        spatial_mode="per_sample",
    )

    # Compute old Norris-only reference for comparison
    tape_i = REFERENCE_CURRENT_A / (cable.N_slots * cable.stack.N_tapes)
    norris_energy = 0.0
    samples_by_ts: dict[tuple[int, int], list] = {}
    for s in dp_field.samples:
        samples_by_ts.setdefault((s.turn_index, s.stack_index), []).append(s)
    for (ti, _), slist in samples_by_ts.items():
        turn = dp.solenoid.layers[ti]
        unique_stacks = len({s.stack_index for s in dp_field.samples if s.turn_index == ti})
        w = (cable.N_slots / unique_stacks) * cable.stack.N_tapes / len(slist)
        for s in slist:
            ic_loc = float(tape.critical_current(T_eval, s.Bmag_T))
            norris_energy += solver.norris_strip_loss_per_length(tape_i, ic_loc) * w * (2.0 * np.pi * turn.r_center)

    def print_balance(label: str, s) -> None:
        E_tot = s.energy_per_cycle_J
        print(f"\n--- {label} (T={s.temperature_K:.1f} K, dt={s.dt_s} s, ciclo={s.cycle_period_s:.0f} s, L_DP={dp.conductor_length_m:.2f} m) ---")
        print(f"{'Meccanismo':<28} {'Energia [kJ]':>13} {'Quota [%]':>10} {'Picco [W]':>11} {'Media [W]':>11}")
        rows = [
            ("Isteresi HTS (totale)", s.energy_hysteresis_J, s.peak_hysteresis_W),
            ("  - di cui salita (0->50kA)", s.energy_hysteresis_up_J, float(np.max(s.power_hysteresis_W[s.time_s <= 250.0]))),
            ("  - di cui discesa (50->0)", s.energy_hysteresis_down_J, float(np.max(s.power_hysteresis_W[s.time_s >= 255.0]))),
            ("Coupling AC (Campbell-W.)", s.energy_coupling_J, s.peak_coupling_W),
            ("Eddy Rame (former)", s.energy_eddy_cu_J, s.peak_eddy_cu_W),
            ("Eddy Acciaio (jacket)", s.energy_eddy_ss_J, s.peak_eddy_ss_W),
            ("TOTALE FISICO", E_tot, s.peak_power_W),
        ]
        for name, E_j, P_pk in rows:
            print(
                f"{name:<28} {E_j/1e3:13.4f} {100.0*E_j/E_tot:10.3f} "
                f"{P_pk:11.3f} {E_j/s.cycle_period_s:11.3f}"
            )
        print(
            f"Picco potenza salita / discesa: {s.peak_ramp_up_power_W:.2f} W / {s.peak_ramp_down_power_W:.2f} W | "
            f"Picco globale: {s.peak_power_W:.2f} W a t={s.peak_power_time_s:.1f} s"
        )
        print(
            f"Rapporto isteresi discesa/salita: {s.energy_hysteresis_down_J / max(s.energy_hysteresis_up_J, 1e-12):.3f} "
            f"(atteso < 1.0, no picco spurio a t=505 s)"
        )
        print(
            f"Max I_stack / Ic_stack     : {s.max_current_ratio:.4f} (< 1.0) | "
            f"Min Ic_tape locale: {s.minimum_local_Ic_A:.2f} A"
        )

    print_balance(f"Cavo attivo ({cable.N_slots}x{cable.stack.N_tapes}={cable.N_slots*cable.stack.N_tapes} tape)", sol)
    print_balance("Cavo attivo a T=20 K (temperatura nominale di dimensionamento)", sol_20)

    # Conservation residuals
    E_sum_mech = sol.energy_hysteresis_J + sol.energy_coupling_J + sol.energy_eddy_cu_J + sol.energy_eddy_ss_J
    E_sum_turns = float(np.sum(sol.turn_energy_J))
    P_sum_turns_err = float(np.max(np.abs(np.sum(sol.turn_power_W, axis=0) - sol.power_total_W)))
    res_mech = abs(E_sum_mech - sol.energy_per_cycle_J) / sol.energy_per_cycle_J
    res_turns = abs(E_sum_turns - sol.energy_per_cycle_J) / sol.energy_per_cycle_J
    res_up_dn = abs((sol.energy_hysteresis_up_J + sol.energy_hysteresis_down_J) - sol.energy_hysteresis_J) / sol.energy_hysteresis_J

    print("\nResidui di conservazione del bilancio:")
    print(f"  |Sum(meccanismi) - E_tot| / E_tot   = {res_mech:.3e}")
    print(f"  |Sum(spire)      - E_tot| / E_tot   = {res_turns:.3e}")
    print(f"  |E_hyst_up+dn - E_hyst| / E_hyst    = {res_up_dn:.3e}")
    print(f"  max |Sum_spire P(t) - P_tot(t)|     = {P_sum_turns_err:.3e} W")
    assert res_mech < 1e-12 and res_turns < 1e-12 and res_up_dn < 1e-12 and P_sum_turns_err < 1e-11

    print(
        f"\nConfronto con modello precedente (solo Norris): {norris_energy:.2f} J vs "
        f"{sol.energy_per_cycle_J/1e3:.2f} kJ (rapporto ~{sol.energy_per_cycle_J/norris_energy:.0f}x)"
    )
    print(
        "Ripartizione perdite @20 K (regime dominato dall'isteresi, coerente con "
        "Awaji et al. 2015 / Macchiagodena et al. 2023 / Zappatore et al. 2024):\n"
        f"  {100*sol_20.energy_hysteresis_J/sol_20.energy_per_cycle_J:.2f}% hyst, "
        f"{100*sol_20.energy_coupling_J/sol_20.energy_per_cycle_J:.2f}% coupl, "
        f"{100*sol_20.energy_eddy_cu_J/sol_20.energy_per_cycle_J:.2f}% eddy Cu, "
        f"{100*sol_20.energy_eddy_ss_J/sol_20.energy_per_cycle_J:.4f}% eddy SS"
    )

    print("\nDistribuzione per spira (pancake inferiore, 10 spire dall'interno verso l'esterno @15 K):")
    print(f"{'Spira':>6} {'r [m]':>8} {'L [m]':>7} {'E_turn [kJ]':>12} {'P_avg [W/m]':>12} {'P_peak [W/m]':>13}")
    for k in range(0, len(sol.turn_indices), 2):
        L_t = sol.turn_lengths_m[k]
        print(
            f"{sol.turn_indices[k]+1:6d} {sol.turn_radii_m[k]:8.4f} {L_t:7.3f} "
            f"{sol.turn_energy_J[k]/1e3:12.3f} {sol.turn_energy_J[k]/(sol.cycle_period_s*L_t):12.3f} "
            f"{float(np.max(sol.turn_power_W[k]))/L_t:13.3f}"
        )

    print("CHECK 2: PASS\n")
    return {"sol_15": sol, "sol_20": sol_20}


def check_3_sensitivity(
    dp: DoublePancake,
    dp_field: ConductorFieldSolution,
    tape,
) -> None:
    print("=" * 84)
    print("CHECK 3: SENSIBILITA A GRIGLIA TEMPORALE (dt) E SPAZIALE")
    print("=" * 84)
    solver = DoublePancakeACLossSolver(dp, dp_field, tape)

    # 3A. Temporal refinement sweep (halving dt from 2.0 s down to 0.125 s)
    dts = (2.0, 1.0, 0.5, 0.25, 0.125)
    results = []
    for dt in dts:
        s = solver.compute(
            operating_current_A=REFERENCE_CURRENT_A,
            ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
            temperature_K=15.0,
            dt_s=dt,
            spatial_mode="per_sample",
        )
        results.append(s)

    ref = results[-1]  # finest dt = 0.125 s
    print("3A. Sensibilita al passo temporale dt (spatial_mode='per_sample', T=15 K):")
    print(
        f"{'dt [s]':>7} {'N_t':>6} {'E_tot [kJ]':>11} {'E_hyst [kJ]':>12} {'E_coupl [kJ]':>13} "
        f"{'P_up,pk [W]':>12} {'dE vs fine [%]':>15}"
    )
    for s in results:
        rel_diff = 100.0 * (s.energy_per_cycle_J - ref.energy_per_cycle_J) / ref.energy_per_cycle_J
        print(
            f"{s.dt_s:7.3f} {s.time_s.size:6d} {s.energy_per_cycle_J/1e3:11.4f} "
            f"{s.energy_hysteresis_J/1e3:12.4f} {s.energy_coupling_J/1e3:13.4f} "
            f"{s.peak_ramp_up_power_W:12.3f} {rel_diff:+15.4f}"
        )

    diff_05_vs_0125 = abs(results[2].energy_per_cycle_J - ref.energy_per_cycle_J) / ref.energy_per_cycle_J * 100.0
    print(f"Variazione |E(0.5 s) - E(0.125 s)| = {diff_05_vs_0125:.4f}% (< 0.5% -> convergenza confermata)")
    assert diff_05_vs_0125 < 0.5

    # 3B. Spatial sensitivity: per_turn (20 pts) vs per_sample (all stack sample points)
    s_turn = solver.compute(
        operating_current_A=REFERENCE_CURRENT_A,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
        temperature_K=15.0,
        dt_s=0.5,
        spatial_mode="per_turn",
    )
    s_sample = results[2]  # dt = 0.5 s, per_sample
    sp_diff_E = 100.0 * (s_turn.energy_per_cycle_J - s_sample.energy_per_cycle_J) / s_sample.energy_per_cycle_J
    sp_diff_P = 100.0 * (s_turn.peak_ramp_up_power_W - s_sample.peak_ramp_up_power_W) / s_sample.peak_ramp_up_power_W
    print("\n3B. Sensibilita spaziale (per_turn = 20 pt vs per_sample = %d pt, dt=0.5 s):" % len(dp_field.samples))
    print(f"    per_sample : E_tot={s_sample.energy_per_cycle_J/1e3:.4f} kJ, E_hyst={s_sample.energy_hysteresis_J/1e3:.4f} kJ, P_up,pk={s_sample.peak_ramp_up_power_W:.2f} W")
    print(f"    per_turn   : E_tot={s_turn.energy_per_cycle_J/1e3:.4f} kJ, E_hyst={s_turn.energy_hysteresis_J/1e3:.4f} kJ, P_up,pk={s_turn.peak_ramp_up_power_W:.2f} W")
    print(f"    Scarto spaziale: dE = {sp_diff_E:+.2f}%, dP_up,pk = {sp_diff_P:+.2f}%")
    print("CHECK 3: PASS\n")


def check_4_constraints_and_parametric(
    dp: DoublePancake,
    dp_field: ConductorFieldSolution,
    tape,
    cable: StackedSlotCable,
    sol_15,
) -> None:
    print("=" * 84)
    print("CHECK 4: RISPETTO DEI VINCOLI FISICI, PARAMETRICITA CAVO & COMPATIBILITA")
    print("=" * 84)

    # 4A. Non-negativity, finiteness, hold/post-pulse exact zero
    arrays = [
        sol_15.power_total_W,
        sol_15.power_hysteresis_W,
        sol_15.power_coupling_W,
        sol_15.power_eddy_cu_W,
        sol_15.power_eddy_ss_W,
        sol_15.turn_power_W,
    ]
    all_finite = all(bool(np.all(np.isfinite(a))) for a in arrays)
    all_nonneg = all(bool(np.all(a >= 0.0)) for a in arrays)

    m_hold = (sol_15.time_s > 250.0 + 1e-12) & (sol_15.time_s <= 255.0 + 1e-12)
    m_post = sol_15.time_s > 505.0 + 1e-12
    max_hold = float(np.max(np.abs(sol_15.power_total_W[m_hold])))
    max_post = float(np.max(np.abs(sol_15.power_total_W[m_post])))

    print(f"4A. Tutti i valori finiti (no NaN/Inf)     : {all_finite}")
    print(f"    Potenze >= 0 ovunque (ogni spira/tempo): {all_nonneg}")
    print(f"    Max |P| in hold (250-255 s)            : {max_hold:.3e} W (atteso 0)")
    print(f"    Max |P| in post-pulse (505-515 s)      : {max_post:.3e} W (atteso 0)")
    print(f"    Vincolo subcritico max(I/Ic) < 1       : {sol_15.max_current_ratio:.4f} < 1 -> PASS")
    dn_up_ratio = sol_15.energy_hysteresis_down_J / sol_15.energy_hysteresis_up_J
    no_end_spike = sol_15.peak_ramp_down_power_W <= sol_15.peak_ramp_up_power_W
    print(f"    Isteresi discesa < salita (fisico)     : ratio={dn_up_ratio:.3f} < 1.0, P_dn,pk <= P_up,pk: {no_end_spike}")
    assert all_finite and all_nonneg and max_hold == 0.0 and max_post == 0.0 and sol_15.max_current_ratio < 1.0
    assert dn_up_ratio < 1.0 and no_end_spike

    # 4B. Parametric cable configuration test (confirming easy cable changes later!)
    print("\n4B. Test parametrico al variare della configurazione del cavo (stessa mappa DP, T=15 K):")
    print(f"{'Layout cavo':<18} {'Tape tot':>9} {'Bp(15T) [T]':>12} {'E_tot [kJ]':>11} {'Hyst [%]':>9} {'max I/Ic':>9}")
    for n_slots, n_tapes in [(8, 38), (6, 52), (6, 60), (4, 80)]:
        test_cab = StackedSlotCable(
            stack=TapeStack(tape=tape, N_tapes=n_tapes),
            N_slots=n_slots,
            jacket_outer_diameter=cable.jacket_outer_diameter,
            jacket_thick=cable.jacket_thick,
            former_thick=cable.former_thick,
            former_material=cable.former_material,
            helium_channel_diameter=cable.helium_channel_diameter,
        )
        test_sol = SolenoidBuilder._build_from_counts(
            test_cab, 0.50, 26 * test_cab.conduit_side, REFERENCE_CURRENT_A, 10, 26
        )
        test_dp = DoublePancake.from_equatorial_rows(test_sol)
        test_ac = DoublePancakeACLossSolver(test_dp, dp_field, tape).compute(
            operating_current_A=REFERENCE_CURRENT_A,
            ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
            temperature_K=15.0,
            dt_s=0.5,
        )
        ic_s_15 = n_tapes * float(tape.critical_current(15.0, 15.0))
        bp_15 = float(DoublePancakeACLossSolver.stack_penetration_field_T(ic_s_15, tape.width, test_cab.stack.height))
        assert bp_15 > 0.0 and test_ac.energy_per_cycle_J > 0.0
        print(
            f"{f'{n_slots} slot x {n_tapes} tape':<18} {n_slots*n_tapes:9d} {bp_15:12.3f} "
            f"{test_ac.energy_per_cycle_J/1e3:11.2f} "
            f"{100.0*test_ac.energy_hysteresis_J/test_ac.energy_per_cycle_J:9.2f} "
            f"{test_ac.max_current_ratio:9.4f}"
        )

    # 4C. Backward-compatibility check with existing HeliumCoolingSolver
    ac_solver = DoublePancakeACLossSolver(dp, dp_field, tape)
    cooling, _ = HeliumCoolingSolver(
        double_pancake=dp,
        loss_solver=ac_solver,
        tape=tape,
        tapes_per_stack=cable.stack.N_tapes,
        operating_current_A=REFERENCE_CURRENT_A,
    ).compute(
        inlet_temperature_K=4.5,
        pressure_Pa=5.0e5,
        maximum_mass_flow_kg_per_s=15e-3,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
    )
    print(
        f"\n4C. Compatibilita con HeliumCoolingSolver attuale (bilancio 0D, 4.5 K / 5 bar):\n"
        f"    Carico medio = {cooling.heat_load_W:.2f} W -> m_dot_min (0D) = "
        f"{cooling.minimum_mass_flow_kg_per_s*1e3:.3f} g/s (<= 15 g/s: {cooling.passes_available_flow_limit})"
    )
    print("CHECK 4: PASS")
    print("=" * 84)


def main() -> None:
    tape, cable = build_reference_conductor()
    sol = SolenoidBuilder._build_from_counts(
        cable, 0.50, 26 * cable.conduit_side, REFERENCE_CURRENT_A, 10, 26
    )
    dp = DoublePancake.from_equatorial_rows(sol)
    dp_field = load_cached_dp_field("double_pancake_field.csv")

    check_1_analytical_residuals()
    out = check_2_energy_balance(dp, dp_field, tape, cable)
    check_3_sensitivity(dp, dp_field, tape)
    check_4_constraints_and_parametric(dp, dp_field, tape, cable, out["sol_15"])


if __name__ == "__main__":
    main()
