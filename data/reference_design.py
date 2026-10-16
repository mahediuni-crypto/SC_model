"""Shared reference-design inputs used by the main model and verification tools."""

from data.conductors import StackedSlotCable
from data.materials import HTSTape


REFERENCE_CURRENT_A = 50e3
REFERENCE_TEMPERATURE_K = 20.0  # Provisional sizing point pending thermal analysis.
REFERENCE_PEAK_FIELD_T = 15.0
REQUIRED_CURRENT_MARGIN = 0.0  # No additional Ic margin is specified in the project brief.
SOLENOID_INNER_RADIUS_M = 0.50
SOLENOID_MAX_HEIGHT_M = 1.50
CURRENT_RAMP_RATE_A_PER_S = 0.2e3


def build_reference_conductor() -> tuple[HTSTape, StackedSlotCable]:
    """Build the conductor selected by the project's reference sizing inputs."""
    tape = HTSTape(
        width=4e-3,
        thickness=0.1e-3,
        t_rebco=2.5e-6,
        t_copper=10e-6,
        t_substrate=40e-6,
        hermes_ic77_sf=120.0,
    )
    cable = StackedSlotCable.sized_for_current(
        tape=tape,
        target_current=REFERENCE_CURRENT_A,
        temperature=REFERENCE_TEMPERATURE_K,
        field=REFERENCE_PEAK_FIELD_T,
        margin=REQUIRED_CURRENT_MARGIN,
        slot_candidates=(4, 6, 8),
        jacket_outer_diameter=27.7e-3,
        jacket_thick=2.0e-3,
        former_thick=2e-3,
        former_material="Copper",
        helium_channel_diameter=7.0e-3,
    )
    return tape, cable