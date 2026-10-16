"""Main entrypoint for the superconducting solenoid model."""

import warnings
import numpy as np
import sys
import os
import time
sys.path.insert(0, os.path.dirname(__file__))

from data.reference_design import (
    CURRENT_RAMP_RATE_A_PER_S,
    REFERENCE_CURRENT_A,
    REFERENCE_PEAK_FIELD_T,
    REFERENCE_TEMPERATURE_K,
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
from solvers.cooling import HeliumCoolingSolver
from visualization.geometry_plots import plot_geometry_overview
from visualization.field_plots import plot_bfield, plot_double_pancake_field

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
    print("\n" + "=" * 72)
    print("REPORT-READY DESIGN SUMMARY")
    print("=" * 72)
    print(f"Tape width/thickness       : {tape.width * 1e3:.1f} / {tape.thickness * 1e3:.2f} mm")
    print(f"Hermes Ic(77 K, self-field): {tape.hermes_ic77_sf:.1f} A per 4 mm tape")
    print(f"CICC slots                 : {cable.N_slots}")
    print(f"Tapes per slot             : {cable.stack.N_tapes}")
    print(f"Total HTS tapes            : {cable.N_slots * cable.stack.N_tapes}")
    print(f"CICC jacket outer diameter: {cable.jacket_outer_diameter * 1e3:.1f} mm")
    print(f"Helium channel diameter    : {cable.helium_channel_diameter * 1e3:.1f} mm")
    print(f"Design current             : {design.current / 1e3:.3f} kA")
    print(f"Cable Ic at {REFERENCE_TEMPERATURE_K:g} K, Bpeak: {cable_ic / 1e3:.3f} kA")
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
          f"{double_pancake.turn_count} turns total; no added insulation gap")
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

    # Loss and cooling estimates use only Norris transport-current hysteresis.
    stage_start = time.perf_counter()
    ac_loss_solver = DoublePancakeACLossSolver(double_pancake, double_pancake_field, tape)
    cooling, ac_loss = HeliumCoolingSolver(
        double_pancake=double_pancake,
        loss_solver=ac_loss_solver,
        tape=tape,
        tapes_per_stack=cable.stack.N_tapes,
        operating_current_A=design.current,
    ).compute(
        inlet_temperature_K=4.5,
        pressure_Pa=5.0e5,
        maximum_mass_flow_kg_per_s=15e-3,
        ramp_rate_A_per_s=CURRENT_RAMP_RATE_A_PER_S,
    )
    ac_loss_time = time.perf_counter() - stage_start
    print("\nDouble-pancake AC-loss estimate:")
    print(f"  model                  : {ac_loss.loss_model}")
    print(f"  operating current      : {ac_loss.operating_current_A / 1e3:.3f} kA")
    print(f"  ramp rate              : {ac_loss.ramp_rate_A_per_s / 1e3:.3f} kA/s")
    print(f"  conductor temperature  : {ac_loss.temperature_K:.3f} K (5 K below Hermes-supported limit)")
    print(f"  assumed cycle          : 0 -> 50 kA -> 0, no dwell ({ac_loss.cycle_period_s:.1f} s)")
    print(f"  hysteresis energy/cycle: {ac_loss.energy_per_cycle_J:.6e} J")
    print(f"  average modeled heat   : {ac_loss.average_power_W:.6e} W")
    print(f"  minimum local tape Ic  : {ac_loss.minimum_local_Ic_A:.3f} A")
    print("  excluded losses        : applied-field magnetization, metal eddy, coupling, joints")
    print("\nIdeal helium cooling lower bound:")
    print(f"  inlet / pressure       : {cooling.inlet_temperature_K:.2f} K / {cooling.pressure_Pa / 1e5:.1f} bar")
    print(f"  Hermes-supported limit : {cooling.hermes_supported_temperature_limit_K:.2f} K")
    print(f"  target helium outlet   : {cooling.target_outlet_temperature_K:.2f} K")
    print(f"  minimum flow estimate  : {cooling.minimum_mass_flow_kg_per_s * 1e3:.6e} g/s")
    print(f"  available maximum flow : {cooling.maximum_mass_flow_kg_per_s * 1e3:.2f} g/s")
    print(f"  outlet at max flow     : {cooling.outlet_temperature_at_max_flow_K:.6f} K")
    print(f"  conservative margin    : {cooling.conservative_temperature_margin_at_max_flow_K:.3f} K")
    print(f"  ideal flow below 15 g/s : {'yes' if cooling.passes_available_flow_limit else 'no'} "
          "(not a thermal guarantee)")
    print("  cooling status         : NOT VERIFIED; omitted losses/resistance can raise required flow")
    print("  hydraulic model         : one lumped DP control volume; inter-CICC manifold routing not modeled")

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
    print(f"Double-pancake loss/cooling solve time: {ac_loss_time:.3f} s")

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

    # Preview matrix
    preview_size = min(8, inductance_sol.matrix.shape[0])
    print(f"Showing top-left {preview_size}×{preview_size} block:")
    with np.printoptions(precision=3, suppress=False,
                         formatter={'float_kind':'{:.3e}'.format}, threshold=1000):
        print(inductance_sol.matrix[:preview_size, :preview_size])

    # Plot geometry
    stage_start = time.perf_counter()
    plot_geometry_overview(sol, cable)
    geometry_plot_time = time.perf_counter() - stage_start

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
    plot_bfield(bfield_sol, sol, conductor_field)
    field_plot_time = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    plot_double_pancake_field(double_pancake_field, double_pancake)
    double_pancake_plot_time = time.perf_counter() - stage_start

    total_time = time.perf_counter() - total_start
    print("\n" + "=" * 72)
    print("RUNTIME SUMMARY")
    print("=" * 72)
    print(f"CICC sizing                  : {cable_sizing_time:.3f} s")
    print(f"2D cable cross-section field : {cable_field_time:.3f} s")
    print(f"Coupled conductor field     : {conductor_field_time:.3f} s")
    print(f"Double-pancake field        : {double_pancake_field_time:.3f} s")
    print(f"Double-pancake field plot   : {double_pancake_plot_time:.3f} s")
    print(f"Fixed-current geometry sizing: {geometry_sizing_time:.3f} s")
    print(f"Inductance matrix            : {inductance_time:.3f} s")
    print(f"Geometry plot                : {geometry_plot_time:.3f} s")
    print(f"Magnetic-field map           : {field_map_time:.3f} s")
    print(f"Field plot                   : {field_plot_time:.3f} s")
    print(f"TOTAL RUNTIME                : {total_time:.3f} s ({total_time / 60:.2f} min)")
    print("=" * 72)


if __name__ == "__main__":
    main()