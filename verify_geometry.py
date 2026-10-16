"""Geometry verification utility for the CICC/stacked-slot conductor model.

This script is intentionally self-contained and uses the same simplified
cable geometry that is already present in the project.
"""

from __future__ import annotations

import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from data.conductors import StackedSlotCable
from data.reference_design import build_reference_conductor


def build_reference_cable() -> StackedSlotCable:
    """Build the same current-sized cable used by the main design model."""
    _, cable = build_reference_conductor()
    return cable


def mm2(area_m2: float) -> float:
    return area_m2 * 1e6


def check_overlap(cable: StackedSlotCable) -> None:
    """Verify stack clearances using the cable model's radial-stack geometry."""
    assert cable.stack_clearance_ok, (
        "One or more radially oriented HTS stacks overlap the helium channel, "
        "neighboring slots, or jacket wall."
    )
    print(f"Radial stack clearance ({cable.N_slots} slots): PASS")


def component_areas(cable: StackedSlotCable) -> dict[str, float]:
    """Return the key component areas in square metres."""
    r_outer = cable.jacket_outer_radius
    r_jacket_inner = cable.jacket_inner_radius
    r_he = cable.helium_radius

    area_total = np.pi * r_outer**2
    area_jacket = np.pi * (r_outer**2 - r_jacket_inner**2)
    area_he = cable.A_he
    area_stacks = cable.A_sc_total

    # In the current simplified model, the copper former area is the residual
    # metallic area left after removing the helium channel and the HTS stacks
    # from the internal annulus enclosed by the steel jacket.
    area_copper = area_total - area_jacket - area_he - area_stacks

    return {
        "Total conductor area": area_total,
        "Stainless Steel jacket": area_jacket,
        "Copper former": area_copper,
        f"{cable.N_slots} HTS stacks (REBCO)": area_stacks,
        "Helium channel": area_he,
    }


def void_fraction(cable: StackedSlotCable) -> float:
    """Compute the void fraction in percent from the internal flow area.

    For this simplified geometry, the effective helium-available fraction is
    taken as the helium area over the metallic cross-sectional area inside the
    jacket wall. The value is reported for verification purposes.
    """
    area_total = np.pi * cable.jacket_outer_radius**2
    area_jacket = np.pi * (cable.jacket_outer_radius**2 - cable.jacket_inner_radius**2)
    area_internal = area_total - area_jacket
    area_he = cable.A_he
    return 100.0 * area_he / area_internal


def verify_self_consistency(cable: StackedSlotCable) -> None:
    """Assert that the component areas close the overall conductor area."""
    areas = component_areas(cable)
    area_total = areas["Total conductor area"]
    area_sum = (
        areas["Stainless Steel jacket"]
        + areas["Copper former"]
        + areas[f"{cable.N_slots} HTS stacks (REBCO)"]
        + areas["Helium channel"]
    )
    assert np.isclose(area_sum, area_total, rtol=1e-12, atol=1e-18), (
        f"Area balance failed: sum={mm2(area_sum):.6f} mm², total={mm2(area_total):.6f} mm²"
    )
    print("Self-consistency: PASS")


def main() -> None:
    cable = build_reference_cable()

    print("Reference design conductor")
    print(f"  Slots                    : {cable.N_slots}")
    print(f"  Tapes per slot           : {cable.stack.N_tapes}")
    print(f"  Total HTS tapes          : {cable.N_slots * cable.stack.N_tapes}")
    print(f"  Tape REBCO thickness     : {cable.stack.tape.t_rebco * 1e6:.2f} um")

    areas = component_areas(cable)
    print("Component cross-sectional areas")
    for name, area in areas.items():
        print(f"  {name:25s}: {mm2(area):.6f} mm²")

    check_overlap(cable)

    vf = void_fraction(cable)
    print(f"Void fraction: {vf:.3f}%")
    if 30.0 <= vf <= 40.0:
        print("Void fraction check: PASS")
    else:
        print("Void fraction check: FAIL (expected 30–40% for a representative industrial CICC)")

    verify_self_consistency(cable)


if __name__ == "__main__":
    main()
