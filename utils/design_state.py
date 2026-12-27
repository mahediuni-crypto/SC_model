"""Shared design-state persistence so downstream scripts stay synced with main.py."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from data.coils import Solenoid
from data.reference_design import (
    REFERENCE_CURRENT_A,
    REFERENCE_PEAK_FIELD_T,
    SOLENOID_INNER_RADIUS_M,
    SOLENOID_MAX_HEIGHT_M,
    build_reference_conductor,
)
from geometry.double_pancake import DoublePancake
from geometry.solenoid_builder import SolenoidBuilder, TargetFieldSolution
from solvers.conductor_field import (
    ConductorFieldSample,
    ConductorFieldSolution,
    ConductorFieldSolver,
)

DEFAULT_STATE_PATH = "design_state.json"
DEFAULT_DP_FIELD_CSV = "double_pancake_field.csv"


def save_design_state(
    solenoid: Solenoid,
    double_pancake: DoublePancake,
    design: TargetFieldSolution,
    coupled_peak: ConductorFieldSample,
    path: str = DEFAULT_STATE_PATH,
) -> dict[str, Any]:
    """Write the active solenoid and cable sizing summary to JSON."""
    cable = solenoid.cable
    state: dict[str, Any] = {
        "radial_layers": int(solenoid.n_radial),
        "axial_layers": int(solenoid.n_axial),
        "total_turns": int(solenoid.total_turns),
        "r_inner_m": float(solenoid.r_inner),
        "r_outer_m": float(solenoid.r_outer),
        "height_m": float(solenoid.height),
        "current_A": float(design.current),
        "target_field_T": float(design.target_field),
        "achieved_sizing_field_T": float(design.achieved_field),
        "coupled_peak_field_T": float(coupled_peak.Bmag_T),
        "n_slots": int(cable.N_slots),
        "tapes_per_slot": int(cable.stack.N_tapes),
        "total_tapes": int(cable.N_slots * cable.stack.N_tapes),
        "jacket_outer_diameter_m": float(cable.jacket_outer_diameter),
        "jacket_thick_m": float(cable.jacket_thick),
        "insulation_thick_m": float(cable.insulation_thick),
        "winding_pitch_m": float(cable.conduit_side),
        "helium_channel_diameter_m": float(cable.helium_channel_diameter),
        "double_pancake_turn_indices": [int(i) for i in double_pancake.turn_indices],
        "double_pancake_length_m": float(double_pancake.conductor_length_m),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
    return state


def load_design_state(path: str = DEFAULT_STATE_PATH) -> dict[str, Any] | None:
    """Read design_state.json if available, else return None."""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_cached_dp_field(csv_path: str = DEFAULT_DP_FIELD_CSV) -> ConductorFieldSolution:
    """Load double-pancake coupled field samples from CSV."""
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if raw.ndim == 1:
        raw = raw[None, :]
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


def load_active_design(
    state_path: str = DEFAULT_STATE_PATH,
    csv_path: str = DEFAULT_DP_FIELD_CSV,
    recompute_if_stale: bool = False,
):
    """Build the active reference solenoid, double pancake, and DP field solution.

    Reads Nr, Nz, and cable metadata from `design_state.json` (written by
    `main.py`) instead of hardcoding counts. Validates that the cached
    `double_pancake_field.csv` matches the active conductor and winding layout.
    """
    tape, cable = build_reference_conductor()
    state = load_design_state(state_path)

    state_matches_cable = (
        state is not None
        and int(state.get("n_slots", -1)) == cable.N_slots
        and int(state.get("tapes_per_slot", -1)) == cable.stack.N_tapes
        and np.isclose(
            float(state.get("jacket_outer_diameter_m", -1.0)),
            cable.jacket_outer_diameter,
            rtol=1e-6,
            atol=1e-9,
        )
        and np.isclose(
            float(state.get("insulation_thick_m", -1.0)),
            cable.insulation_thick,
            rtol=1e-6,
            atol=1e-9,
        )
        and np.isclose(
            float(state.get("current_A", -1.0)),
            REFERENCE_CURRENT_A,
            rtol=1e-6,
            atol=1e-6,
        )
    )

    if state_matches_cable and state is not None:
        nr = int(state["radial_layers"])
        nz = int(state["axial_layers"])
        r_inner = float(state["r_inner_m"])
        current_A = float(state["current_A"])
        sol = SolenoidBuilder._build_from_counts(
            cable, r_inner, nz * cable.conduit_side, current_A, nr, nz
        )
    else:
        if state is not None and not recompute_if_stale:
            raise RuntimeError(
                f"{state_path} was generated for {state.get('n_slots')} slots × "
                f"{state.get('tapes_per_slot')} tapes (Nr={state.get('radial_layers')}, "
                f"Nz={state.get('axial_layers')}), which does not match the current "
                f"reference conductor ({cable.N_slots} slots × {cable.stack.N_tapes} tapes). "
                f"Run `python main.py` first to refresh {state_path} and {csv_path}."
            )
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
        sol = design.solenoid

    dp = DoublePancake.from_equatorial_rows(sol)

    dp_field: ConductorFieldSolution | None = None
    if os.path.exists(csv_path):
        candidate = load_cached_dp_field(csv_path)
        csv_turns = {s.turn_index for s in candidate.samples}
        csv_stacks = {s.stack_index for s in candidate.samples}
        if csv_turns == set(dp.turn_indices) and csv_stacks == set(range(cable.N_slots)):
            dp_field = candidate
        elif not recompute_if_stale:
            raise RuntimeError(
                f"{csv_path} does not match the active double pancake "
                f"(expected turns {sorted(dp.turn_indices)} with {cable.N_slots} stacks). "
                f"Run `python main.py` first to regenerate {csv_path}."
            )

    if dp_field is None:
        if not recompute_if_stale:
            raise FileNotFoundError(
                f"{csv_path} not found. Run `python main.py` first to generate it."
            )
        dp_field = ConductorFieldSolver(sol).compute(dp.turn_indices)

    return tape, cable, sol, dp, dp_field
