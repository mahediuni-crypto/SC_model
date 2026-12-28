"""Geometry verification utility for the VIPER-like stacked-slot CICC model.

Uses the exact cross-sectional area properties and corner-aware clearance checks
defined on `StackedSlotCable` (consistent with `main.py` and `report_tables.tex`),
and saves the full verification report to `verification_geometry.txt` plus the
shared LaTeX verification table `verification_table.tex`.
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from data.conductors import StackedSlotCable
from data.reference_design import build_reference_conductor
from utils.verification_report import record_verification_section, tee_to_file

# Literature reference range for VIPER-type solid-copper-former CICC cables
# with a single central supercritical-helium cooling channel (VPI soldered
# stacks have 0% interstitial void, unlike 30-40% in braided Nb3Sn ITER CICC):
#   - Hartwig et al. 2020 (VIPER Overview, OD 27.7 mm, ~7 mm He): ~8.7%
#   - Paolo reference report (Table 2, 16 mm former bore, 4 mm He): 6.25%
VIPER_HE_FRACTION_MIN_PCT = 5.0
VIPER_HE_FRACTION_MAX_PCT = 20.0


def build_reference_cable() -> StackedSlotCable:
    """Build the same current-sized cable used by the main design model."""
    _, cable = build_reference_conductor()
    return cable


def mm2(area_m2: float) -> float:
    return area_m2 * 1e6


def check_overlap(cable: StackedSlotCable) -> dict[str, float | bool]:
    """Verify corner-aware stack clearances and print exact copper wall margins."""
    margins = cable.clearance_margins()
    print("Corner-aware copper-wall clearances:")
    print(
        f"  Annulus midpoint (slot_radius) : {margins['slot_radius_m'] * 1e3:.3f} mm"
    )
    print(
        f"  He channel wall                : {margins['he_wall_m'] * 1e3:.3f} mm "
        f"(min {cable.min_he_wall * 1e3:.2f} mm)"
    )
    print(
        f"  Jacket outer-corner wall       : {margins['jacket_corner_wall_m'] * 1e3:.3f} mm "
        f"(min {cable.min_jacket_wall * 1e3:.2f} mm)"
    )
    print(
        f"  Inter-slot copper web          : {margins['slot_web_m'] * 1e3:.3f} mm "
        f"(min {cable.min_slot_web * 1e3:.2f} mm)"
    )
    assert margins["ok"], (
        "One or more radially oriented HTS stacks violate the copper-wall clearance "
        "against the helium channel, jacket inner bore, or neighboring slots."
    )
    print(f"Radial/tangential stack clearance ({cable.N_slots} slots): PASS")
    return margins


def component_areas(cable: StackedSlotCable) -> dict[str, float]:
    """Return exact component cross-sectional areas in m^2 (matching StackedSlotCable)."""
    return {
        "Total conductor area": cable.A_conduit,
        "Stainless-steel jacket": cable.A_jacket,
        "Copper former (net)": cable.A_copper_former,
        f"{cable.N_slots} HTS stacks (gross)": cable.A_stacks_gross,
        "Central helium channel": cable.A_he,
    }


def central_helium_area_fraction_pct(cable: StackedSlotCable) -> float:
    """Compute dynamic internal helium channel area fraction A_He / A_internal [%].

    In a VPI VIPER-like conductor with a solid slotted copper former and a
    single central cooling channel, all helium flows in the central bore:
        f_He = A_He / (A_conduit - A_jacket) = (D_He / D_jacket_inner)^2.
    """
    area_internal = cable.A_conduit - cable.A_jacket
    return float(100.0 * cable.A_he / area_internal)


def verify_self_consistency(cable: StackedSlotCable) -> float:
    """Assert that exact bare-CICC and insulated component areas close."""
    areas = component_areas(cable)
    area_total = areas["Total conductor area"]
    area_sum = (
        areas["Stainless-steel jacket"]
        + areas["Copper former (net)"]
        + areas[f"{cable.N_slots} HTS stacks (gross)"]
        + areas["Central helium channel"]
    )
    rel_err_bare = abs(area_sum - area_total) / area_total
    assert np.isclose(area_sum, area_total, rtol=1e-12, atol=1e-18), (
        f"Bare area balance failed: sum={mm2(area_sum):.6f} mm^2, total={mm2(area_total):.6f} mm^2"
    )
    ins_sum = area_total + cable.A_insulation
    rel_err_ins = abs(ins_sum - cable.A_insulated) / cable.A_insulated
    assert np.isclose(ins_sum, cable.A_insulated, rtol=1e-12, atol=1e-18), (
        f"Insulated area balance failed: sum={mm2(ins_sum):.6f} mm^2, total={mm2(cable.A_insulated):.6f} mm^2"
    )
    rel_err = max(rel_err_bare, rel_err_ins)
    print(
        f"Area closure self-consistency: PASS "
        f"(bare rel err = {rel_err_bare:.2e}, insulated rel err = {rel_err_ins:.2e})"
    )
    return float(rel_err)


def main() -> None:
    with tee_to_file("verification_geometry.txt"):
        cable = build_reference_cable()
        tape = cable.stack.tape

        print("=" * 84)
        print("GEOMETRY VERIFICATION REPORT (VIPER-LIKE STACKED-SLOT CICC)")
        print("=" * 84)
        print(f"  Slots                    : {cable.N_slots}")
        print(f"  Tapes per slot           : {cable.stack.N_tapes}")
        print(f"  Total HTS tapes          : {cable.N_slots * cable.stack.N_tapes}")
        print(f"  Tape width x eff. thick  : {tape.width * 1e3:.2f} x {tape.thickness * 1e6:.1f} um")
        print(f"  Tape REBCO thickness     : {tape.t_rebco * 1e6:.2f} um")
        print(f"  Stack dimensions (w x h) : {cable.stack.width * 1e3:.2f} x {cable.stack.height * 1e3:.2f} mm")
        print(f"  Jacket OD / thickness    : {cable.jacket_outer_diameter * 1e3:.2f} / {cable.jacket_thick * 1e3:.2f} mm")
        print(
            f"  Turn insulation / pitch  : {cable.insulation_thick * 1e3:.2f} mm/side "
            f"({2.0 * cable.insulation_thick * 1e3:.2f} mm turn-to-turn, pitch {cable.conduit_side * 1e3:.2f} mm)"
        )
        print(f"  Central He channel ID    : {cable.helium_channel_diameter * 1e3:.2f} mm")

        areas = component_areas(cable)
        a_tot = areas["Total conductor area"]
        print("\nComponent cross-sectional areas:")
        for name, area in areas.items():
            print(f"  {name:28s}: {mm2(area):9.3f} mm^2 ({100.0 * area / a_tot:5.2f}%)")
        print(
            f"  {'  - of which REBCO':28s}: {mm2(cable.A_sc_total):9.3f} mm^2 "
            f"({100.0 * cable.A_sc_total / a_tot:5.2f}%)"
        )
        print(
            f"  {'Turn electrical insulation':28s}: {mm2(cable.A_insulation):9.3f} mm^2 "
            f"({100.0 * cable.A_insulation / cable.A_insulated:5.2f}% of insulated)"
        )
        print(
            f"  {'Total insulated conductor':28s}: {mm2(cable.A_insulated):9.3f} mm^2 (100.00%)"
        )

        print()
        margins = check_overlap(cable)

        he_frac = central_helium_area_fraction_pct(cable)
        he_ok = VIPER_HE_FRACTION_MIN_PCT <= he_frac <= VIPER_HE_FRACTION_MAX_PCT
        print(
            f"\nVIPER central He-channel area fraction (A_He / A_internal): {he_frac:.3f}% "
            f"(literature range {VIPER_HE_FRACTION_MIN_PCT:.0f}-{VIPER_HE_FRACTION_MAX_PCT:.0f}% "
            f"for solid-former VPI VIPER; cf. Hartwig 2020 ~8.7%, Paolo 6.25%; "
            f"braided Nb3Sn CICC 30-40% does not apply)"
        )
        print(f"VIPER central He-channel fraction check: {'PASS' if he_ok else 'FAIL'}")

        rel_err = verify_self_consistency(cable)
        print("=" * 84)

    record_verification_section(
        "geometry",
        {
            "n_slots": int(cable.N_slots),
            "tapes_per_slot": int(cable.stack.N_tapes),
            "total_tapes": int(cable.N_slots * cable.stack.N_tapes),
            "insulation_thick_mm": float(cable.insulation_thick * 1e3),
            "winding_pitch_mm": float(cable.conduit_side * 1e3),
            "he_wall_mm": float(margins["he_wall_m"] * 1e3),
            "jacket_corner_wall_mm": float(margins["jacket_corner_wall_m"] * 1e3),
            "slot_web_mm": float(margins["slot_web_m"] * 1e3),
            "clearance_ok": bool(margins["ok"]),
            "area_closure_rel_err": rel_err,
            "area_closure_ok": True,
            "he_area_fraction_pct": he_frac,
            "he_fraction_ok": bool(he_ok),
        },
    )


if __name__ == "__main__":
    main()
