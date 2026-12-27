"""Main entrypoint for the superconducting solenoid model."""

import warnings
import numpy as np
import sys
import os
import time
sys.path.insert(0, os.path.dirname(__file__))

from data.reference_design import (
    AC_LOSS_DT_S,
    COOLING_CELLS_PER_TURN,
    COOLING_INLET_PRESSURE_PA,
    COOLING_INLET_TEMPERATURE_K,
    COOLING_MAX_MASS_FLOW_KG_PER_S,
    CURRENT_RAMP_RATE_A_PER_S,
    PULSE_HOLD_DURATION_S,
    PULSE_POST_DURATION_S,
    REFERENCE_CURRENT_A,
    REFERENCE_PEAK_FIELD_T,
    REFERENCE_TEMPERATURE_K,
    REQUIRED_TEMPERATURE_MARGIN_K,
    SOLENOID_INNER_RADIUS_M,
    SOLENOID_MAX_HEIGHT_M,
    build_reference_conductor,
)
from geometry.solenoid_builder import SolenoidBuilder
from geometry.double_pancake import DoublePancake
from solvers.magnetic_field import BFieldSolver
from solvers.cable_cross_section import CableCrossSectionFieldSolver
from solvers.inductance import InductanceSolver
from solvers.ac_loss import DoublePancakeACLossSolver
from solvers.conductor_field import ConductorFieldSolver
from solvers.cooling import HELIUM_CRITICAL_PRESSURE_PA, HeliumCoolingSolver
from utils.design_state import save_design_state
from utils.report_tables import export_report_tables
from visualization.geometry_plots import plot_geometry_overview
from visualization.field_plots import plot_bfield, plot_double_pancake_field
from visualization.ac_loss_plots import plot_ac_loss

warnings.filterwarnings("ignore")


def main():
    total_start = time.perf_counter()

    stage_start = time.perf_counter()
    tape, cable = build_reference_conductor()
    cable_sizing_time = time.perf_counter() - stage_start

    # Build geometry
    stage_start = time.perf_counter()
    design = SolenoidBuilder.solve_to_target_field(
        cable=cable,
        r_inner=SOLENOID_INNER_RADIUS_M,
        height=SOLENOID_MAX_HEIGHT_M,
        B_target=REFERENCE_PEAK_FIELD_T,
        current=REFERENCE_CURRENT_A,
        tol=1e-3,
        metric="peak_conductor",
        fixed_current=True,
        min_radial_layers=3,
        max_radial_layers=18,
        min_axial_layers=24,
    )
    geometry_sizing_time = time.perf_counter() - stage_start
    sol = design.solenoid

    cable_ic = cable.critical_current(REFERENCE_TEMPERATURE_K, design.achieved_field)
    current_margin = cable_ic / design.current - 1.0
    if cable_ic < design.current:
        raise RuntimeError(
            "Selected cable critical current is below the 50 kA operating current "
            "at the achieved peak field and provisional sizing temperature."
        )
    stage_start = time.perf_counter()
    cable_field_rows = CableCrossSectionFieldSolver(cable).compute(design.current)
    cable_field_time = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    conductor_field = ConductorFieldSolver(sol).compute()
    conductor_field_time = time.perf_counter() - stage_start
    coupled_peak = conductor_field.peak
    coupled_field_pass = coupled_peak.Bmag_T <= design.target_field
    double_pancake = DoublePancake.from_equatorial_rows(sol)
    stage_start = time.perf_counter()
    double_pancake_field = ConductorFieldSolver(sol).compute(double_pancake.turn_indices)
    double_pancake_field_time = time.perf_counter() - stage_start
    double_pancake_peak = double_pancake_field.peak
    cable_tcs_peak = cable.current_sharing_temperature(coupled_peak.Bmag_T, design.current)
    print("\n" + "=" * 72)
    print("REPORT-READY DESIGN SUMMARY")
    print("=" * 72)
    print(f"Tape width/thickness       : {tape.width * 1e3:.1f} / {tape.thickness * 1e3:.3f} mm")
    print(f"Hermes Ic(77 K, self-field): {tape.hermes_ic77_sf:.1f} A per 4 mm tape")
    print(f"CICC slots                 : {cable.N_slots}")
    print(f"Tapes per slot             : {cable.stack.N_tapes}")
    print(f"Total HTS tapes            : {cable.N_slots * cable.stack.N_tapes}")
    print(f"CICC jacket outer diameter: {cable.jacket_outer_diameter * 1e3:.1f} mm")
    print(f"Turn insulation thickness : {cable.insulation_thick * 1e3:.1f} mm/side "
          f"({2.0 * cable.insulation_thick * 1e3:.1f} mm turn-to-turn, pitch {cable.conduit_side * 1e3:.1f} mm)")
    print(f"Helium channel diameter    : {cable.helium_channel_diameter * 1e3:.1f} mm")
    print(f"Design current             : {design.current / 1e3:.3f} kA")
    print(f"Cable Ic at {REFERENCE_TEMPERATURE_K:g} K, Bpeak: {cable_ic / 1e3:.3f} kA")
    print(f"Cable T_cs at Bpeak, I_op  : {cable_tcs_peak:.2f} K")
    print(f"Calculated Ic headroom     : {current_margin * 100:.2f} % (not a specified requirement)")
    print(f"Radial winding layers      : {design.radial_layers}")
    print(f"Axial winding layers       : {design.axial_layers}")
    print(f"Total turns                : {design.turns}")
    print(f"Solenoid height            : {sol.height:.4f} m")
    print(f"Inner/outer radius         : {sol.r_inner:.4f} / {sol.r_outer:.4f} m")
    print(f"Ampere-turns               : {design.current * design.turns / 1e6:.3f} MA-turns")
    print(f"Coupled field at sizing point: {design.achieved_field:.6f} T")
    print(f"Coupled conductor peak    : {coupled_peak.Bmag_T:.6f} T")
    print(f"Coupled peak location     : turn {coupled_peak.turn_index + 1}, "
          f"stack {coupled_peak.stack_index + 1}, "
          f"r={coupled_peak.r_m:.6f} m, z={coupled_peak.z_m:.6f} m")
    print(f"Conductor field limit     : {design.target_field:.6f} T")
    print(f"Coupled field limit check : {'PASS' if coupled_field_pass else 'EXCEEDS LIMIT'}")
    print(f"Equatorial double pancake: {double_pancake.turns_per_pancake} turns per pancake, "
          f"{double_pancake.turn_count} turns total; turn insulation {cable.insulation_thick * 1e3:.1f} mm/side "
          f"(winding pitch {cable.conduit_side * 1e3:.1f} mm)")
    print(f"Double-pancake axial rows : {double_pancake.pancake_z_positions_m[0]:.6f}, "
          f"{double_pancake.pancake_z_positions_m[1]:.6f} m")
    print(f"Double-pancake cable length: {double_pancake.conductor_length_m:.3f} m")
    print(f"Double-pancake field range: "
          f"{min(sample.Bmag_T for sample in double_pancake_field.samples):.6f} to "
          f"{max(sample.Bmag_T for sample in double_pancake_field.samples):.6f} T")
    print(f"Double-pancake field peak : turn {double_pancake_peak.turn_index + 1}, "
          f"stack {double_pancake_peak.stack_index + 1}, "
          f"r={double_pancake_peak.r_m:.6f} m, z={double_pancake_peak.z_m:.6f} m")
    print("=" * 72)

    print("Hermes cable current-capacity checks:")
    for temperature, field in ((20.0, 15.0), (30.0, 8.0), (50.0, 8.0)):
        cable_ic_at_point = cable.critical_current(temperature, field)
        margin = cable_ic_at_point / design.current - 1.0
        print(f"  T={temperature:.1f} K, B={field:.1f} T: Ic={cable_ic_at_point / 1e3:.3f} kA, "
              f"current margin={margin * 100:.1f}%")

    print("2D cable cross-section field by radial HTS stack:")
    print("  stack  angle_deg  center_T  inner_edge_T  radial_T  tangential_T  angle_to_face_deg")
    for row in cable_field_rows:
        print(f"  {row.stack_index:>5} {row.angle_deg:>10.1f} {row.center_field_T:>10.4f} "
              f"{row.inner_edge_field_T:>13.4f} {row.inner_edge_radial_T:>9.4f} "
              f"{row.inner_edge_tangential_T:>13.4f} {row.inner_edge_angle_deg:>17.2f}")

    # Transient double-pancake AC loss (hysteresis + coupling + Cu/SS eddy)
    # and coupled 1D transient supercritical-helium cooling sizing.
    stage_start = time.perf_counter()
    ac_loss_solver = DoublePancakeACLossSolver(double_pancake, double_pancake_field, tape)
    cooling_solver = HeliumCoolingSolver(
        double_pancake=double_pancake,
        loss_solver=ac_loss_solver,
        tape=tape,
        tapes_per_stack=cable.stack.N_tapes,
        operating_current_A=design.current,
        required_margin_K=REQUIRED_TEMPERATURE_MARGIN_K,
    )
    cooling, ac_loss = cooling_solver.compute(
        inlet_temperature_K=COOLING_INLET_TEMPERATURE_K,
        pressure_Pa=COOLING_INLET_PRESSURE_PA,
        maximum_mass_flow_kg_per_s=COOLING_MAX_MASS_FLOW_KG_PER_S,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
        hold_duration_s=PULSE_HOLD_DURATION_S,
        post_pulse_duration_s=PULSE_POST_DURATION_S,
        dt_s=AC_LOSS_DT_S,
        n_cells_per_turn=COOLING_CELLS_PER_TURN,
    )
    ac_loss_cooling_time = time.perf_counter() - stage_start

    t_ramp_s = design.current / CURRENT_RAMP_RATE_A_PER_S
    e_tot = max(ac_loss.energy_per_cycle_J, 1e-12)
    print("\n" + "=" * 72)
    print("DOUBLE-PANCAKE TRANSIENT AC LOSS SUMMARY")
    print("=" * 72)
    print(f"  loss model             : {ac_loss.loss_model}")
    print(f"  operating current      : {ac_loss.operating_current_A / 1e3:.3f} kA")
    print(f"  ramp rate              : {ac_loss.ramp_rate_A_per_s / 1e3:.3f} kA/s")
    print(
        f"  pulse cycle            : {t_ramp_s:.0f} s ramp-up + {ac_loss.hold_duration_s:.0f} s hold + "
        f"{t_ramp_s:.0f} s ramp-down + {ac_loss.post_pulse_duration_s:.0f} s post-pulse "
        f"({ac_loss.cycle_period_s:.1f} s total, dt={ac_loss.dt_s:g} s)"
    )
    print(f"  evaluation temperature : {ac_loss.temperature_K:.2f} K (spatial mode: {ac_loss.spatial_mode})")
    print(f"  HTS hysteresis energy  : {ac_loss.energy_hysteresis_J / 1e3:.4f} kJ "
          f"({100.0 * ac_loss.energy_hysteresis_J / e_tot:.2f}%) "
          f"[up: {ac_loss.energy_hysteresis_up_J / 1e3:.4f} kJ, "
          f"down: {ac_loss.energy_hysteresis_down_J / 1e3:.4f} kJ]")
    print(f"  inter-tape coupling    : {ac_loss.energy_coupling_J / 1e3:.4f} kJ "
          f"({100.0 * ac_loss.energy_coupling_J / e_tot:.2f}%)")
    print(f"  copper former eddy     : {ac_loss.energy_eddy_cu_J / 1e3:.4f} kJ "
          f"({100.0 * ac_loss.energy_eddy_cu_J / e_tot:.2f}%)")
    print(f"  SS jacket eddy         : {ac_loss.energy_eddy_ss_J / 1e3:.4f} kJ "
          f"({100.0 * ac_loss.energy_eddy_ss_J / e_tot:.4f}%)")
    print(f"  total AC loss / cycle  : {ac_loss.energy_per_cycle_J / 1e3:.4f} kJ "
          f"(average power: {ac_loss.average_power_W:.2f} W)")
    print(f"  peak power (up / down) : {ac_loss.peak_ramp_up_power_W:.2f} W / {ac_loss.peak_ramp_down_power_W:.2f} W | "
          f"global peak: {ac_loss.peak_power_W:.2f} W at t={ac_loss.peak_power_time_s:.1f} s")
    print(f"  subcritical check      : max I_stack/Ic_stack = {ac_loss.max_current_ratio:.4f} (< 1.0), "
          f"min local tape Ic = {ac_loss.minimum_local_Ic_A:.2f} A")

    cooling_pass = (
        cooling.passes_available_flow_limit
        and cooling.meets_margin_requirement
        and cooling.supercritical_pressure_ok
        and cooling.turbulent_regime_ok
    )
    min_flow_str = (
        f"{cooling.minimum_mass_flow_kg_per_s * 1e3:.3f} g/s total "
        f"({cooling.branch_mass_flow_kg_per_s * 1e3:.3f} g/s per branch)"
        if np.isfinite(cooling.minimum_mass_flow_kg_per_s)
        else "INFEASIBLE within 15 g/s"
    )
    print("\n" + "=" * 72)
    print("DOUBLE-PANCAKE 1D TRANSIENT HELIUM COOLING SUMMARY")
    print("=" * 72)
    print(f"  hydraulic layout       : symmetric 2-branch DP ({cooling.branch_length_m:.2f} m/branch, "
          f"{cooling.n_cells_per_turn} cells/turn, dt={cooling.dt_s:g} s)")
    print(f"  inlet state            : {cooling.inlet_temperature_K:.2f} K / "
          f"{cooling.pressure_Pa / 1e5:.2f} bar")
    print(f"  peak-field T_cs        : {cooling.hermes_supported_temperature_limit_K:.2f} K "
          f"(required margin >= {cooling.required_margin_K:.1f} K)")
    print(f"  minimum feasible flow  : {min_flow_str} "
          f"(limit <= {cooling.maximum_mass_flow_kg_per_s * 1e3:.1f} g/s)")
    print(f"  min delta_T_cs         : {cooling.minimum_temperature_margin_K:.3f} K at "
          f"s={cooling.minimum_margin_position_m:.2f} m, t={cooling.minimum_margin_time_s:.1f} s "
          f"(B={cooling.minimum_margin_field_T:.2f} T, T_s={cooling.minimum_margin_T_solid_K:.2f} K, "
          f"T_cs={cooling.minimum_margin_T_cs_K:.2f} K)")
    print(f"  peak solid / SS / He   : T_solid,max = {cooling.max_solid_temperature_K:.2f} K "
          f"(s={cooling.max_solid_temp_position_m:.2f} m, t={cooling.max_solid_temp_time_s:.1f} s), "
          f"T_SS,max = {cooling.max_jacket_temperature_K:.2f} K, "
          f"T_He,max = {cooling.max_helium_temperature_K:.2f} K")
    print(f"  outlet He temperature  : max = {cooling.max_outlet_temperature_K:.2f} K, "
          f"final (t={cooling.time_s[-1]:.0f} s) = {cooling.final_outlet_temperature_K:.2f} K")
    print(f"  at max flow (15 g/s)   : max outlet = {cooling.outlet_temperature_at_max_flow_K:.2f} K, "
          f"min delta_T_cs = {cooling.conservative_temperature_margin_at_max_flow_K:.3f} K")
    print(f"  pressure drop          : dP_max = {cooling.max_pressure_drop_Pa / 1e2:.2f} mbar "
          f"(P_out,min = {cooling.min_outlet_pressure_Pa / 1e5:.3f} bar > "
          f"{HELIUM_CRITICAL_PRESSURE_PA / 1e5:.3f} bar)")
    print(f"  convection / regime    : Re = [{cooling.min_reynolds_number:.0f}, "
          f"{cooling.max_reynolds_number:.0f}], h = [{cooling.min_convection_h_W_m2K:.0f}, "
          f"{cooling.max_convection_h_W_m2K:.0f}] W/(m^2*K)")
    print(f"  1D energy balance      : E_in={cooling.energy_ac_in_J / 1e3:.3f} kJ "
          f"(EM-TH iters={cooling.em_thermal_iterations}), "
          f"discrete rel err={cooling.discrete_energy_balance_rel_error * 100:.2e}%, "
          f"CoolProp enthalpy rel err={cooling.enthalpy_energy_balance_rel_error * 100:.3f}%")
    print(f"  cooling design check   : {'PASS' if cooling_pass else 'FAIL'}")
    print("=" * 72)

    # Run inductance solver
    stage_start = time.perf_counter()
    inductance_solver = InductanceSolver(sol)
    inductance_sol = inductance_solver.compute()
    inductance_time = time.perf_counter() - stage_start
    print(f"Inductance matrix shape: {inductance_sol.matrix.shape}")
    print(f"Total series inductance: {inductance_sol.total_inductance:.6f} H")
    print(f"Positive definite: {inductance_sol.positive_definite}")
    print(f"Eigenvalues: min={inductance_sol.min_eigenvalue:.3e}, "
          f"max={inductance_sol.max_eigenvalue:.3e}")
    print(f"Double-pancake AC-loss & 1D cooling solve time: {ac_loss_cooling_time:.3f} s")

    # Save active design state so downstream scripts (cooling tradeoff & verification)
    # automatically stay synchronized with main.py without hardcoded Nr/Nz counts.
    save_design_state(sol, double_pancake, design, coupled_peak)
    print("Saved: design_state.json")

    # Save matrix
    np.savetxt("inductance_matrix.csv", inductance_sol.matrix, delimiter=",")
    print("Saved: inductance_matrix.csv")

    field_columns = np.array([
        [sample.turn_index + 1, sample.stack_index + 1, sample.local_x_m, sample.local_y_m,
         sample.r_m, sample.z_m, sample.solenoid_Br_T, sample.solenoid_Bz_T,
         sample.cable_Br_T, sample.cable_Bz_T, sample.Br_T, sample.Bz_T, sample.Bmag_T]
        for sample in double_pancake_field.samples
    ])
    np.savetxt(
        "double_pancake_field.csv",
        field_columns,
        delimiter=",",
        header="turn,stack,local_x_m,local_y_m,r_m,z_m,solenoid_Br_T,solenoid_Bz_T,cable_Br_T,cable_Bz_T,total_Br_T,total_Bz_T,total_Bmag_T",
        comments="",
    )
    print("Saved: double_pancake_field.csv")

    ac_loss_columns = np.column_stack([
        ac_loss.time_s,
        ac_loss.current_A,
        ac_loss.power_total_W,
        ac_loss.power_hysteresis_W,
        ac_loss.power_coupling_W,
        ac_loss.power_eddy_cu_W,
        ac_loss.power_eddy_ss_W,
    ])
    np.savetxt(
        "double_pancake_ac_loss.csv",
        ac_loss_columns,
        delimiter=",",
        header="time_s,current_A,power_total_W,power_hysteresis_W,power_coupling_W,power_eddy_cu_W,power_eddy_ss_W",
        comments="",
    )
    print("Saved: double_pancake_ac_loss.csv")

    cooling_time_columns = np.column_stack([
        cooling.time_s,
        cooling.T_he_history_K[-1, :],
        np.max(cooling.T_he_history_K, axis=0),
        np.max(cooling.T_solid_history_K, axis=0),
        np.max(cooling.T_ss_history_K, axis=0),
        cooling.P_history_Pa[-1, :],
        cooling.pressure_Pa - cooling.P_history_Pa[-1, :],
    ])
    np.savetxt(
        "double_pancake_cooling_time.csv",
        cooling_time_columns,
        delimiter=",",
        header="time_s,T_he_outlet_K,T_he_max_K,T_solid_max_K,T_ss_max_K,P_outlet_Pa,dP_Pa",
        comments="",
    )
    print("Saved: double_pancake_cooling_time.csv")

    min_margin_t_idx = int(np.argmin(np.abs(cooling.time_s - cooling.minimum_margin_time_s)))
    cooling_profile_columns = np.column_stack([
        cooling.s_m,
        cooling.T_he_history_K[:, min_margin_t_idx],
        cooling.T_solid_history_K[:, min_margin_t_idx],
        cooling.T_ss_history_K[:, min_margin_t_idx],
        cooling.T_cs_at_min_margin_K,
        cooling.margin_at_min_margin_K,
        cooling.P_history_Pa[:, min_margin_t_idx],
    ])
    np.savetxt(
        "double_pancake_cooling_profile.csv",
        cooling_profile_columns,
        delimiter=",",
        header="s_m,T_he_at_min_margin_K,T_solid_at_min_margin_K,T_ss_at_min_margin_K,T_cs_at_min_margin_K,margin_at_min_margin_K,P_at_min_margin_Pa",
        comments="",
    )
    print("Saved: double_pancake_cooling_profile.csv")

    # Preview matrix
    preview_size = min(8, inductance_sol.matrix.shape[0])
    print(f"Showing top-left {preview_size}×{preview_size} block:")
    with np.printoptions(precision=3, suppress=False,
                         formatter={'float_kind':'{:.3e}'.format}, threshold=1000):
        print(inductance_sol.matrix[:preview_size, :preview_size])

    # Export report-ready LaTeX + CSV summary tables
    stage_start = time.perf_counter()
    export_report_tables(
        tape=tape,
        cable=cable,
        solenoid=sol,
        design=design,
        coupled_peak=coupled_peak,
        double_pancake=double_pancake,
        inductance_sol=inductance_sol,
        ac_loss=ac_loss,
        cooling=cooling,
        reference_temperature_K=REFERENCE_TEMPERATURE_K,
    )
    report_tables_time = time.perf_counter() - stage_start

    # Plot geometry & AC loss
    stage_start = time.perf_counter()
    plot_geometry_overview(sol, cable, double_pancake=double_pancake)
    geometry_plot_time = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    plot_ac_loss(ac_loss, double_pancake)
    ac_loss_plot_time = time.perf_counter() - stage_start

    # Run magnetic field solver
    stage_start = time.perf_counter()
    bfield_solver = BFieldSolver(sol)
    bfield_sol = bfield_solver.compute(
        r_max=sol.r_outer * 2.0,
        z_max=sol.height * 0.75,
        nr=60,
        nz=80,
    )
    usable_Bmag = np.nan_to_num(bfield_sol.Bmag, nan=-np.inf)
    field_map_time = time.perf_counter() - stage_start
    print(f"Max sampled solenoid-map field (background only): {usable_Bmag.max():.3f} T")
    print(f"Peak coupled conductor field: {coupled_peak.Bmag_T:.6f} T")
    print(f"Coupled peak sample coordinates: r={coupled_peak.r_m:.6f} m, z={coupled_peak.z_m:.6f} m")

    # Plot field
    stage_start = time.perf_counter()
    plot_bfield(bfield_sol, sol, conductor_field, target_field_T=design.target_field)
    field_plot_time = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    plot_double_pancake_field(double_pancake_field, double_pancake)
    double_pancake_plot_time = time.perf_counter() - stage_start

    total_time = time.perf_counter() - total_start
    runtime_lines = [
        "=" * 72,
        "RUNTIME SUMMARY",
        "=" * 72,
        f"Active design                : {cable.N_slots} slots x {cable.stack.N_tapes} tapes "
        f"({cable.N_slots * cable.stack.N_tapes} tapes), Nr={sol.n_radial}, Nz={sol.n_axial} "
        f"({sol.total_turns} turns), Bpeak={coupled_peak.Bmag_T:.3f} T",
        f"CICC sizing                  : {cable_sizing_time:.3f} s",
        f"Fixed-current geometry sizing: {geometry_sizing_time:.3f} s",
        f"2D cable cross-section field : {cable_field_time:.3f} s",
        f"Coupled conductor field      : {conductor_field_time:.3f} s",
        f"Double-pancake field         : {double_pancake_field_time:.3f} s",
        f"Double-pancake AC & cooling  : {ac_loss_cooling_time:.3f} s",
        f"Inductance matrix            : {inductance_time:.3f} s",
        f"Report tables (LaTeX + CSV)  : {report_tables_time:.3f} s",
        f"Geometry plot                : {geometry_plot_time:.3f} s",
        f"AC-loss plot                 : {ac_loss_plot_time:.3f} s",
        f"Magnetic-field map           : {field_map_time:.3f} s",
        f"Field plot                   : {field_plot_time:.3f} s",
        f"Double-pancake field plot    : {double_pancake_plot_time:.3f} s",
        f"TOTAL RUNTIME                : {total_time:.3f} s ({total_time / 60:.2f} min)",
        "=" * 72,
    ]
    runtime_text = "\n".join(runtime_lines)
    print("\n" + runtime_text)
    with open("runtime_report.txt", "w", encoding="utf-8") as fh:
        fh.write(runtime_text + "\n")
    print("Saved: runtime_report.txt")


if __name__ == "__main__":
    main()