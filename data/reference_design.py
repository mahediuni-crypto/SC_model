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
# Turn electrical insulation per conductor side (glass-polyimide + epoxy VPI,
# 2.0 mm turn-to-turn and pancake-to-pancake, cf. ITER CS pulsed CICC practice).
TURN_INSULATION_THICK_M = 1.0e-3

# Operating pulse & supercritical-helium cooling defaults (Lab_Data/HTS_Design.txt)
REQUIRED_TEMPERATURE_MARGIN_K = 5.0
COOLING_INLET_TEMPERATURE_K = 13.0  # Sweet spot on Pareto knee within [4.5, 50] K
COOLING_INLET_PRESSURE_PA = 10.0e5  # Within [5, 20] bar
COOLING_MAX_MASS_FLOW_KG_PER_S = 15.0e-3  # 15 g/s maximum available flow
PULSE_HOLD_DURATION_S = 5.0
PULSE_POST_DURATION_S = 10.0
AC_LOSS_DT_S = 0.5
COOLING_CELLS_PER_TURN = 8


def build_reference_conductor() -> tuple[HTSTape, StackedSlotCable]:
    """Build the conductor selected by the project's reference sizing inputs."""
    # Effective tape pitch 65 um = 55.6 um bare Hermes tape (Data Book p. 29:
    # 5 Cu + 2 Ag + 2.5 YBCO + 0.1 buffer + 40 Hastelloy + 1 Ag + 5 Cu) + ~9.4 um VPI solder.
    tape = HTSTape(
        width=4e-3,
        thickness=65e-6,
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
        insulation_thick=TURN_INSULATION_THICK_M,
        former_material="Copper",
        helium_channel_diameter=7.0e-3,
        min_he_wall=1.0e-3,
        min_jacket_wall=1.0e-3,
        min_slot_web=0.5e-3,
    )
    return tape, cable