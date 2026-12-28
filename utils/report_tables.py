"""Report-ready LaTeX (booktabs) and CSV table exporters for geometry, EM, AC loss, and cooling."""

from __future__ import annotations

import csv
import os
import numpy as np

from data.coils import Solenoid
from data.conductors import StackedSlotCable
from data.materials import HTSTape
from data.solutions import InductanceSolution
from geometry.double_pancake import DoublePancake
from geometry.solenoid_builder import TargetFieldSolution
from solvers.ac_loss import DoublePancakeACLossSolution
from solvers.conductor_field import ConductorFieldSample
from solvers.cooling import CoolingSolution


def _write_csv(path: str, headers: list[str], rows: list[list[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        writer.writerows(rows)


def export_report_tables(
    tape: HTSTape,
    cable: StackedSlotCable,
    solenoid: Solenoid,
    design: TargetFieldSolution,
    coupled_peak: ConductorFieldSample,
    double_pancake: DoublePancake,
    inductance_sol: InductanceSolution,
    ac_loss: DoublePancakeACLossSolution,
    cooling: CoolingSolution,
    reference_temperature_K: float,
    tex_path: str = "report_tables.tex",
    geometry_csv_path: str = "geometry_summary.csv",
    ac_loss_csv_path: str = "ac_loss_summary.csv",
    individual_tables_dir: str = os.path.join("REPORT", "tables"),
) -> None:
    """Export geometry, electromagnetic, AC-loss, and cooling tables to LaTeX and CSV."""
    # Conductor areas [mm^2]
    a_tot = cable.A_conduit * 1e6
    a_ins = cable.A_insulation * 1e6
    a_ins_tot = cable.A_insulated * 1e6
    a_ss = cable.A_jacket * 1e6
    a_cu_former = cable.A_copper_former * 1e6
    a_stacks = cable.A_stacks_gross * 1e6
    a_rebco = cable.A_sc_total * 1e6
    a_tape_cu = cable.A_tape_copper * 1e6
    a_tape_sub = cable.A_tape_substrate * 1e6
    a_he = cable.A_he * 1e6
    a_internal = a_tot - a_ss
    he_area_frac_pct = 100.0 * a_he / a_internal

    # Electromagnetic derived quantities
    cable_ic_kA = cable.critical_current(reference_temperature_K, coupled_peak.Bmag_T) / 1e3
    ic_margin_pct = (cable_ic_kA / (design.current / 1e3) - 1.0) * 100.0
    t_cs_peak_K = float(cable.current_sharing_temperature(coupled_peak.Bmag_T, design.current))
    stored_energy_MJ = 0.5 * inductance_sol.total_inductance * (design.current ** 2) / 1e6

    # AC loss derived quantities
    t_ramp_s = ac_loss.operating_current_A / ac_loss.ramp_rate_A_per_s
    e_tot_J = max(ac_loss.energy_per_cycle_J, 1e-12)
    T_cyc = max(ac_loss.cycle_period_s, 1e-12)

    ac_rows = [
        (
            "HTS hysteresis (ramp-up)",
            ac_loss.energy_hysteresis_up_J / 1e3,
            100.0 * ac_loss.energy_hysteresis_up_J / e_tot_J,
            ac_loss.energy_hysteresis_up_J / T_cyc,
            None,
        ),
        (
            "HTS hysteresis (ramp-down)",
            ac_loss.energy_hysteresis_down_J / 1e3,
            100.0 * ac_loss.energy_hysteresis_down_J / e_tot_J,
            ac_loss.energy_hysteresis_down_J / T_cyc,
            None,
        ),
        (
            "HTS hysteresis (total)",
            ac_loss.energy_hysteresis_J / 1e3,
            100.0 * ac_loss.energy_hysteresis_J / e_tot_J,
            ac_loss.energy_hysteresis_J / T_cyc,
            ac_loss.peak_hysteresis_W,
        ),
        (
            "Inter-tape coupling",
            ac_loss.energy_coupling_J / 1e3,
            100.0 * ac_loss.energy_coupling_J / e_tot_J,
            ac_loss.energy_coupling_J / T_cyc,
            ac_loss.peak_coupling_W,
        ),
        (
            "Copper former eddy",
            ac_loss.energy_eddy_cu_J / 1e3,
            100.0 * ac_loss.energy_eddy_cu_J / e_tot_J,
            ac_loss.energy_eddy_cu_J / T_cyc,
            ac_loss.peak_eddy_cu_W,
        ),
        (
            "SS jacket eddy",
            ac_loss.energy_eddy_ss_J / 1e3,
            100.0 * ac_loss.energy_eddy_ss_J / e_tot_J,
            ac_loss.energy_eddy_ss_J / T_cyc,
            ac_loss.peak_eddy_ss_W,
        ),
        (
            "Total AC loss",
            ac_loss.energy_per_cycle_J / 1e3,
            100.0,
            ac_loss.average_power_W,
            ac_loss.peak_power_W,
        ),
    ]

    # ------------------------------------------------------------------
    # CSV 1: geometry_summary.csv
    # ------------------------------------------------------------------
    geom_csv_rows = [
        ["Conductor", "Tape width", f"{tape.width * 1e3:.2f}", "mm"],
        ["Conductor", "Tape total thickness", f"{tape.thickness * 1e3:.3f}", "mm"],
        ["Conductor", "REBCO layer thickness", f"{tape.t_rebco * 1e6:.2f}", "um"],
        ["Conductor", "Tape Ic (77 K, self-field)", f"{tape.hermes_ic77_sf:.1f}", "A"],
        ["Conductor", "Number of CICC slots", f"{cable.N_slots}", "-"],
        ["Conductor", "Tapes per slot", f"{cable.stack.N_tapes}", "-"],
        ["Conductor", "Total HTS tapes", f"{cable.N_slots * cable.stack.N_tapes}", "-"],
        ["Conductor", "Stack dimensions (w x h)", f"{cable.stack.width*1e3:.2f} x {cable.stack.height*1e3:.2f}", "mm"],
        ["Conductor", "SS jacket outer diameter", f"{cable.jacket_outer_diameter * 1e3:.2f}", "mm"],
        ["Conductor", "SS jacket thickness", f"{cable.jacket_thick * 1e3:.2f}", "mm"],
        ["Conductor", "Turn insulation thickness (per side)", f"{cable.insulation_thick * 1e3:.2f}", "mm (glass-polyimide + VPI)"],
        ["Conductor", "Insulated winding pitch", f"{cable.conduit_side * 1e3:.2f}", "mm"],
        ["Conductor", "Helium channel diameter", f"{cable.helium_channel_diameter * 1e3:.2f}", "mm"],
        ["Area", "Bare CICC cross-section", f"{a_tot:.2f}", "mm^2 (100.0% of bare CICC)"],
        ["Area", "Stainless-steel jacket", f"{a_ss:.2f}", f"mm^2 ({100.0*a_ss/a_tot:.1f}%)"],
        ["Area", "Copper former (net)", f"{a_cu_former:.2f}", f"mm^2 ({100.0*a_cu_former/a_tot:.1f}%)"],
        ["Area", "HTS stacks (gross)", f"{a_stacks:.2f}", f"mm^2 ({100.0*a_stacks/a_tot:.1f}%)"],
        ["Area", "  - REBCO superconductor", f"{a_rebco:.2f}", f"mm^2 ({100.0*a_rebco/a_tot:.2f}%)"],
        ["Area", "  - Tape copper stabilizer", f"{a_tape_cu:.2f}", f"mm^2 ({100.0*a_tape_cu/a_tot:.2f}%)"],
        ["Area", "  - Tape Hastelloy substrate", f"{a_tape_sub:.2f}", f"mm^2 ({100.0*a_tape_sub/a_tot:.2f}%)"],
        ["Area", "Central helium channel", f"{a_he:.2f}", f"mm^2 ({100.0*a_he/a_tot:.1f}%)"],
        ["Area", "Turn electrical insulation", f"{a_ins:.2f}", f"mm^2 ({100.0*a_ins/a_ins_tot:.1f}% of insulated)"],
        ["Area", "Total insulated conductor cross-section", f"{a_ins_tot:.2f}", "mm^2 (100.0% of insulated)"],
        ["Area", "Central He-channel area fraction (A_He / A_int)", f"{he_area_frac_pct:.2f}", "%"],
        ["Winding", "Radial layers (Nr)", f"{solenoid.n_radial}", "-"],
        ["Winding", "Axial layers (Nz)", f"{solenoid.n_axial}", "-"],
        ["Winding", "Total turns (Nr x Nz)", f"{solenoid.total_turns}", "-"],
        ["Winding", "Inner bore radius (r_in)", f"{solenoid.r_inner:.4f}", "m"],
        ["Winding", "Outer winding radius (r_out)", f"{solenoid.r_outer:.4f}", "m"],
        ["Winding", "Radial build (dr)", f"{solenoid.r_outer - solenoid.r_inner:.4f}", "m"],
        ["Winding", "Winding height (H)", f"{solenoid.height:.4f}", "m"],
        ["Winding", "Double-pancake cable length", f"{double_pancake.conductor_length_m:.3f}", "m"],
        ["EM", "Operating current (I_op)", f"{design.current / 1e3:.2f}", "kA"],
        ["EM", "Total Ampere-turns (NI)", f"{solenoid.NI / 1e6:.3f}", "MA-turns"],
        ["EM", "Coupled peak conductor field (B_peak)", f"{coupled_peak.Bmag_T:.4f}", "T"],
        ["EM", f"Cable Ic at {reference_temperature_K:g} K, B_peak", f"{cable_ic_kA:.3f}", "kA"],
        ["EM", "Cable T_cs at B_peak, I_op", f"{t_cs_peak_K:.2f}", "K"],
        ["EM", "Total series inductance (L_tot)", f"{inductance_sol.total_inductance * 1e3:.3f}", "mH"],
        ["EM", "Stored magnetic energy (0.5 L I^2)", f"{stored_energy_MJ:.3f}", "MJ"],
    ]
    _write_csv(geometry_csv_path, ["Category", "Parameter", "Value", "Unit"], geom_csv_rows)

    # ------------------------------------------------------------------
    # CSV 2: ac_loss_summary.csv
    # ------------------------------------------------------------------
    ac_csv_rows = [
        [
            name,
            f"{e_kJ:.4f}",
            f"{share:.2f}",
            f"{p_avg:.3f}",
            "" if p_peak is None else f"{p_peak:.3f}",
        ]
        for name, e_kJ, share, p_avg, p_peak in ac_rows
    ]
    _write_csv(
        ac_loss_csv_path,
        ["Mechanism", "Energy_per_cycle_kJ", "Share_pct", "Average_power_W", "Peak_power_W"],
        ac_csv_rows,
    )

    # ------------------------------------------------------------------
    # LaTeX tables (booktabs): report_tables.tex
    # ------------------------------------------------------------------
    min_flow_tex = (
        f"{cooling.minimum_mass_flow_kg_per_s * 1e3:.3f} ({cooling.branch_mass_flow_kg_per_s * 1e3:.3f} per branch)"
        if np.isfinite(cooling.minimum_mass_flow_kg_per_s)
        else "Infeasible ($>15$~g/s)"
    )
    cooling_pass = (
        cooling.passes_available_flow_limit
        and cooling.meets_margin_requirement
        and cooling.supercritical_pressure_ok
        and cooling.turbulent_regime_ok
    )

    header_comment = [
        "% Auto-generated by main.py via utils/report_tables.py",
        "% Requires \\usepackage{booktabs} in the LaTeX preamble.",
        "",
    ]

    tab_geom = [
        "% ==========================================================================",
        "% TABLE 1: CICC Conductor Geometry and Cross-Sectional Areas",
        "% ==========================================================================",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption[Reference VIPER-like CICC geometry and area breakdown]{Reference VIPER-like CICC conductor geometry and cross-sectional area breakdown.}",
        "\\label{tab:conductor_geometry}",
        "\\small",
        "\\begin{tabular}{@{}lrr@{}}",
        "\\toprule",
        "Parameter & Value & Unit / Share \\\\",
        "\\midrule",
        f"REBCO tape width $\\times$ thickness & ${tape.width*1e3:.1f} \\times {tape.thickness*1e3:.3f}$ & mm \\\\",
        f"REBCO superconducting layer thickness & {tape.t_rebco*1e6:.2f} & $\\mu$m \\\\",
        f"Tape $I_c$ (77~K, self-field) & {tape.hermes_ic77_sf:.1f} & A \\\\",
        f"Number of radial slots ($N_{{\\text{{slots}}}}$) & {cable.N_slots} & -- \\\\",
        f"Tapes per slot ($N_{{\\text{{tapes}}}}$) & {cable.stack.N_tapes} & -- \\\\",
        f"Total HTS tapes per CICC & {cable.N_slots * cable.stack.N_tapes} & -- \\\\",
        f"Stack cross-section ($w \\times h$) & ${cable.stack.width*1e3:.1f} \\times {cable.stack.height*1e3:.2f}$ & mm \\\\",
        f"Stainless-steel jacket OD / thickness & {cable.jacket_outer_diameter*1e3:.1f} / {cable.jacket_thick*1e3:.1f} & mm \\\\",
        f"Turn insulation (glass--polyimide + VPI) & {cable.insulation_thick*1e3:.1f} ({2.0*cable.insulation_thick*1e3:.1f} turn-to-turn) & mm \\\\",
        f"Insulated conductor OD / winding pitch & {cable.conduit_side*1e3:.1f} & mm \\\\",
        f"Central helium channel diameter & {cable.helium_channel_diameter*1e3:.1f} & mm \\\\",
        "\\midrule",
        f"Bare CICC cross-sectional area & {a_tot:.2f} & mm$^2$ (100.0\\%) \\\\",
        f"Stainless-steel jacket area & {a_ss:.2f} & mm$^2$ ({100.0*a_ss/a_tot:.1f}\\%) \\\\",
        f"Copper former net area & {a_cu_former:.2f} & mm$^2$ ({100.0*a_cu_former/a_tot:.1f}\\%) \\\\",
        f"HTS tape stacks gross area & {a_stacks:.2f} & mm$^2$ ({100.0*a_stacks/a_tot:.1f}\\%) \\\\",
        f"\\quad of which REBCO superconductor & {a_rebco:.2f} & mm$^2$ ({100.0*a_rebco/a_tot:.2f}\\%) \\\\",
        f"Central helium channel area & {a_he:.2f} & mm$^2$ ({100.0*a_he/a_tot:.1f}\\%) \\\\",
        f"Turn electrical insulation area & {a_ins:.2f} & mm$^2$ ({100.0*a_ins/a_ins_tot:.1f}\\% ins.) \\\\",
        f"Total insulated conductor area & {a_ins_tot:.2f} & mm$^2$ \\\\",
        f"Central He-channel area fraction ($A_{{\\text{{He}}}} / A_{{\\text{{int}}}}$) & {he_area_frac_pct:.2f} & \\% \\\\",
        f"Radial/tangential stack clearance check & {'PASS' if cable.stack_clearance_ok else 'FAIL'} & -- \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]

    tab_sol = [
        "% ==========================================================================",
        "% TABLE 2: Solenoid Winding and Electromagnetic Summary",
        "% ==========================================================================",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption[Solenoid winding layout and electromagnetic performance]"
        "{Solenoid winding layout and electromagnetic performance at $I_{\\text{op}} = "
        f"{design.current/1e3:.0f}$~kA.}}",
        "\\label{tab:solenoid_summary}",
        "\\small",
        "\\begin{tabular}{@{}lrr@{}}",
        "\\toprule",
        "Parameter & Value & Unit \\\\",
        "\\midrule",
        f"Radial winding layers ($N_r$) & {solenoid.n_radial} & -- \\\\",
        f"Axial pancake layers ($N_z$) & {solenoid.n_axial} & -- \\\\",
        f"Total turns ($N_r \\times N_z$) & {solenoid.total_turns} & -- \\\\",
        f"Inner clear-bore radius ($r_{{\\text{{in}}}}$) & {solenoid.r_inner:.4f} & m \\\\",
        f"Outer winding radius ($r_{{\\text{{out}}}}$) & {solenoid.r_outer:.4f} & m \\\\",
        f"Radial winding thickness ($\\Delta r$) & {solenoid.r_outer - solenoid.r_inner:.4f} & m \\\\",
        f"Total winding height ($H$) & {solenoid.height:.4f} & m \\\\",
        f"Equatorial double-pancake cable length & {double_pancake.conductor_length_m:.2f} & m \\\\",
        "\\midrule",
        f"Operating current ($I_{{\\text{{op}}}}$) & {design.current/1e3:.2f} & kA \\\\",
        f"Total Ampere-turns ($NI$) & {solenoid.NI/1e6:.3f} & MA$\\cdot$turns \\\\",
        f"Coupled peak conductor field ($B_{{\\text{{peak}}}}$) & {coupled_peak.Bmag_T:.3f} & T \\\\",
        f"Conductor field limit & {design.target_field:.2f} & T \\\\",
        f"Cable $I_c$ at {reference_temperature_K:g}~K, $B_{{\\text{{peak}}}}$ & {cable_ic_kA:.2f} & kA (+{ic_margin_pct:.1f}\\%) \\\\",
        f"Current-sharing temperature $T_{{cs}}(B_{{\\text{{peak}}}}, I_{{\\text{{op}}}})$ & {t_cs_peak_K:.2f} & K \\\\",
        f"Total series inductance ($L_{{\\text{{tot}}}}$) & {inductance_sol.total_inductance*1e3:.3f} & mH \\\\",
        f"Stored magnetic energy ($\\frac{{1}}{{2}} L I^2$) & {stored_energy_MJ:.3f} & MJ \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]

    tab_ac = [
        "% ==========================================================================",
        "% TABLE 3: Double-Pancake Transient AC Loss Breakdown",
        "% ==========================================================================",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption[Double-pancake transient AC-loss breakdown]"
        "{Equatorial double-pancake transient AC-loss breakdown over the trapezoidal pulse "
        f"({t_ramp_s:.0f}~s ramp-up, {ac_loss.hold_duration_s:.0f}~s hold, {t_ramp_s:.0f}~s ramp-down, "
        f"{ac_loss.post_pulse_duration_s:.0f}~s post-pulse; $T_{{\\text{{cycle}}}} = {ac_loss.cycle_period_s:.0f}$~s, "
        f"$\\mathrm{{d}}I/\\mathrm{{d}}t = \\pm {ac_loss.ramp_rate_A_per_s/1e3:.2f}$~kA/s).}}",
        "\\label{tab:ac_loss_summary}",
        "\\small",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Loss mechanism & Energy [kJ] & Share [\\%] & Avg. power [W] & Peak power [W] \\\\",
        "\\midrule",
    ]

    def _fmt_small(val: float, default_fmt: str = ".2f", small_fmt: str = ".4f") -> str:
        if 0.0 < abs(val) < 0.01:
            return f"{val:{small_fmt}}"
        return f"{val:{default_fmt}}"

    for idx, (name, e_kJ, share, p_avg, p_peak) in enumerate(ac_rows):
        peak_str = "--" if p_peak is None else _fmt_small(p_peak, ".2f", ".4f")
        share_str = _fmt_small(share, ".2f", ".4f")
        avg_str = _fmt_small(p_avg, ".2f", ".4f")
        if idx == len(ac_rows) - 1:
            tab_ac.append("\\midrule")
            tab_ac.append(
                f"\\textbf{{{name}}} & \\textbf{{{e_kJ:.4f}}} & \\textbf{{{share_str}}} & "
                f"\\textbf{{{avg_str}}} & \\textbf{{{peak_str}}} \\\\"
            )
        else:
            prefix = "\\quad " if "(ramp-" in name else ""
            tab_ac.append(
                f"{prefix}{name} & {e_kJ:.4f} & {share_str} & {avg_str} & {peak_str} \\\\"
            )

    tab_ac.extend([
        "\\midrule",
        f"Peak power (up / down) & \\multicolumn{{4}}{{r}}{{{ac_loss.peak_ramp_up_power_W:.2f}~W / {ac_loss.peak_ramp_down_power_W:.2f}~W (global peak at $t = {ac_loss.peak_power_time_s:.1f}$~s)}} \\\\",
        f"Subcritical check ($\\max I_{{\\text{{stack}}}}/I_{{c,\\text{{stack}}}}$) & \\multicolumn{{4}}{{r}}{{{ac_loss.max_current_ratio:.4f} ($< 1.0$), $\\min I_{{c,\\text{{tape}}}} = {ac_loss.minimum_local_Ic_A:.2f}$~A}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])

    tab_cool = [
        "% ==========================================================================",
        "% TABLE 4: 1D Transient Supercritical-Helium Cooling Summary",
        "% ==========================================================================",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption[1D transient supercritical-helium cooling summary]"
        "{Coupled 1D transient supercritical-helium cooling summary for the equatorial double pancake "
        f"(two symmetric branches of {cooling.branch_length_m:.2f}~m each).}}",
        "\\label{tab:cooling_summary}",
        "\\small",
        "\\begin{tabular}{@{}lrr@{}}",
        "\\toprule",
        "Parameter & Value & Unit \\\\",
        "\\midrule",
        f"Helium inlet temperature / pressure & {cooling.inlet_temperature_K:.2f} / {cooling.pressure_Pa/1e5:.2f} & K / bar \\\\",
        f"Minimum feasible mass flow ($\\Delta T_{{cs}} \\ge {cooling.required_margin_K:.1f}$~K) & {min_flow_tex} & g/s \\\\",
        f"Minimum temperature margin ($\\Delta T_{{cs,\\min}}$) & {cooling.minimum_temperature_margin_K:.3f} & K \\\\",
        f"Location / time of $\\Delta T_{{cs,\\min}}$ & $s = {cooling.minimum_margin_position_m:.2f}$~m, $t = {cooling.minimum_margin_time_s:.1f}$~s & -- \\\\",
        f"Peak solid / SS jacket / helium temperature & {cooling.max_solid_temperature_K:.2f} / {cooling.max_jacket_temperature_K:.2f} / {cooling.max_helium_temperature_K:.2f} & K \\\\",
        f"Maximum pressure drop ($\\Delta P_{{\\max}}$) & {cooling.max_pressure_drop_Pa/1e2:.2f} & mbar \\\\",
        f"Reynolds number range & {cooling.min_reynolds_number:.0f}--{cooling.max_reynolds_number:.0f} & -- \\\\",
        f"Convection coefficient $h$ range & {cooling.min_convection_h_W_m2K:.0f}--{cooling.max_convection_h_W_m2K:.0f} & W/(m$^2\\cdot$K) \\\\",
        f"1D CoolProp enthalpy balance rel. error & {cooling.enthalpy_energy_balance_rel_error*100:.3f} & \\% \\\\",
        f"Cooling design compliance check & {'PASS' if cooling_pass else 'FAIL'} & -- \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]

    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(header_comment + tab_geom + tab_sol + tab_ac + tab_cool))

    if individual_tables_dir:
        os.makedirs(individual_tables_dir, exist_ok=True)
        for fname, block in (
            ("tab_conductor_geometry.tex", tab_geom),
            ("tab_solenoid_summary.tex", tab_sol),
            ("tab_ac_loss_summary.tex", tab_ac),
            ("tab_cooling_summary.tex", tab_cool),
        ):
            with open(os.path.join(individual_tables_dir, fname), "w", encoding="utf-8") as fh:
                fh.write("\n".join(header_comment + block))

    print(f"Saved: {tex_path}")
    if individual_tables_dir:
        print(f"Saved individual LaTeX tables in: {individual_tables_dir}")
    print(f"Saved: {geometry_csv_path}")
    print(f"Saved: {ac_loss_csv_path}")
