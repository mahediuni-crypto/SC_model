"""Conductor definitions for superconducting cables."""

from dataclasses import dataclass
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from materials import HTSTape


@dataclass
class TapeStack:
    """A block of HTS tapes stacked into a square/rectangular block."""
    tape: HTSTape
    N_tapes: int = 40
    gap: float = 0.0  # m, spacing between adjacent tapes

    @property
    def width(self) -> float:
        """Equal to the tape width."""
        return self.tape.width

    @property
    def height(self) -> float:
        """Total height."""
        return self.N_tapes * self.tape.thickness + (self.N_tapes - 1) * self.gap

    @property
    def block_side(self) -> float:
        """Longer side for packing purpose later."""
        return max(self.width, self.height)

    @property
    def A_stack(self) -> float:
        """Cross-sectional area of the stacked tapes."""
        return self.width * self.height

    def __repr__(self) -> str:
        return (f"TapeStack(N={self.N_tapes}, "
                f"{self.width*1e3:.1f}×{self.height*1e3:.1f} mm)")


@dataclass
class StackedSlotCable:
    """A stacked-slot conductor assembly with circular jacket, copper former, and central helium channel."""
    stack: TapeStack
    N_slots: int = 4  # Start at 4 for the classic VIPER architecture
    jacket_outer_diameter: float = 27.7e-3  # m, outer diameter of circular SS jacket
    jacket_thick: float = 2.0e-3  # m, SS jacket wall thickness
    insulation_thick: float = 1.0e-3  # m, turn electrical insulation thickness per side (glass-polyimide + VPI)
    former_material: str = "Copper"
    helium_channel_diameter: float = 7.0e-3  # m, diameter of central helium cooling channel
    min_he_wall: float = 1.0e-3  # m, minimum Cu wall between central He channel and inner stack face
    min_jacket_wall: float = 1.0e-3  # m, minimum Cu wall between outer stack corners and SS jacket bore
    min_slot_web: float = 0.5e-3  # m, minimum Cu web between adjacent HTS slots

    @property
    def jacket_outer_radius(self) -> float:
        """Outer radius of the circular SS jacket."""
        return self.jacket_outer_diameter / 2

    @property
    def insulated_outer_diameter(self) -> float:
        """Outer diameter including turn-to-turn electrical insulation on both sides."""
        return self.jacket_outer_diameter + 2.0 * self.insulation_thick

    @property
    def insulated_outer_radius(self) -> float:
        """Outer radius including turn electrical insulation."""
        return self.insulated_outer_diameter / 2

    @property
    def jacket_inner_radius(self) -> float:
        """Inner radius of the SS jacket."""
        return self.jacket_outer_radius - self.jacket_thick

    @property
    def former_outer_radius(self) -> float:
        """Outer radius of the copper former."""
        return self.jacket_inner_radius

    @property
    def former_inner_radius(self) -> float:
        """Inner radius of the copper former (same as helium radius)."""
        return self.helium_radius

    @property
    def helium_radius(self) -> float:
        """Radius of the central helium cooling channel."""
        return self.helium_channel_diameter / 2

    @property
    def stack_positions(self) -> list[tuple[float, float]]:
        """(x, y) positions of the HTS stacks in the former slots."""
        return [(x, y) for x, y, _ in self.stack_geometry]

    @property
    def stack_geometry(self) -> list[tuple[float, float, float]]:
        """Return stack centers and radial orientation angles in radians."""
        angles = np.arange(self.N_slots) * 2 * np.pi / self.N_slots
        r_stack = self.slot_radius
        geometry = []
        for theta in angles:
            x = r_stack * np.cos(theta)
            y = r_stack * np.sin(theta)
            geometry.append((x, y, theta))
        return geometry

    @property
    def slot_radius(self) -> float:
        """Radial center of the HTS stacks at the exact copper-former annulus midpoint."""
        return 0.5 * (self.helium_radius + self.jacket_inner_radius)

    def clearance_margins(self) -> dict[str, float | bool]:
        """Compute exact geometric clearances (m) using rectangle corners and symmetry bisectors."""
        r_c = self.slot_radius
        half_h = 0.5 * self.stack.height
        half_w = 0.5 * self.stack.width

        # Closest point to origin is the inner-face midpoint (r_in, 0).
        r_in = r_c - half_h
        he_wall_m = r_in - self.helium_radius

        # Farthest points from origin are the two outer corners (r_out, +/- half_w).
        r_out = r_c + half_h
        r_outer_corner = float(np.hypot(r_out, half_w))
        jacket_corner_wall_m = self.jacket_inner_radius - r_outer_corner

        # Minimum Euclidean distance between adjacent identical radial stacks equals
        # twice the distance from the inner corner (r_in, +half_w) to the wedge bisector.
        if self.N_slots >= 2:
            half_sector = np.pi / self.N_slots
            slot_web_m = float(2.0 * (r_in * np.sin(half_sector) - half_w * np.cos(half_sector)))
        else:
            slot_web_m = float("inf")

        tol = 1e-12
        ok = (
            r_in > 0.0
            and he_wall_m >= self.min_he_wall - tol
            and jacket_corner_wall_m >= self.min_jacket_wall - tol
            and slot_web_m >= self.min_slot_web - tol
        )
        return {
            "slot_radius_m": float(r_c),
            "r_in_m": float(r_in),
            "r_outer_corner_m": r_outer_corner,
            "he_wall_m": float(he_wall_m),
            "jacket_corner_wall_m": float(jacket_corner_wall_m),
            "slot_web_m": float(slot_web_m),
            "ok": bool(ok),
        }

    @property
    def stack_clearance_ok(self) -> bool:
        """Check exact corner-aware radial and tangential copper-wall clearances."""
        return bool(self.clearance_margins()["ok"])

    @property
    def conduit_side(self) -> float:
        """Effective conductor winding pitch for solenoid packing (jacket OD + 2 * turn insulation)."""
        return self.insulated_outer_diameter

    @property
    def A_conduit(self) -> float:
        """Cross-sectional area of the bare circular stainless-steel jacketed CICC."""
        return np.pi * self.jacket_outer_radius**2

    @property
    def A_insulation(self) -> float:
        """Cross-sectional area of the outer turn electrical insulation annulus."""
        return float(np.pi * (self.insulated_outer_radius**2 - self.jacket_outer_radius**2))

    @property
    def A_insulated(self) -> float:
        """Total cross-sectional area of the insulated circular conductor."""
        return float(np.pi * self.insulated_outer_radius**2)

    @property
    def A_sc_total(self) -> float:
        """Total superconducting area in the slotted assembly."""
        return self.N_slots * self.stack.N_tapes * self.stack.tape.A_sc

    @property
    def A_he(self) -> float:
        """Helium area in the central channel."""
        return np.pi * self.helium_radius**2

    @property
    def A_jacket(self) -> float:
        """Cross-sectional area of the circular stainless-steel jacket."""
        return float(np.pi * (self.jacket_outer_radius**2 - self.jacket_inner_radius**2))

    @property
    def A_stacks_gross(self) -> float:
        """Gross cross-sectional area occupied by all HTS tape stacks."""
        return float(self.N_slots * self.stack.A_stack)

    @property
    def A_copper_former(self) -> float:
        """Net cross-sectional area of the slotted copper former inside the jacket."""
        inner_annulus = np.pi * (self.jacket_inner_radius**2 - self.helium_radius**2)
        return float(max(inner_annulus - self.A_stacks_gross, 1e-6))

    @property
    def A_tape_copper(self) -> float:
        """Total copper stabilizer cross-sectional area inside the HTS tapes."""
        return float(self.N_slots * self.stack.N_tapes * self.stack.tape.width * self.stack.tape.t_copper)

    @property
    def A_tape_substrate(self) -> float:
        """Total substrate cross-sectional area inside the HTS tapes."""
        return float(self.N_slots * self.stack.N_tapes * self.stack.tape.width * self.stack.tape.t_substrate)

    @property
    def copper_jacket_perimeter(self) -> float:
        """Contact perimeter [m] between the copper former and stainless-steel jacket."""
        return float(2.0 * np.pi * self.jacket_inner_radius)

    def critical_current(self, temperature: float | np.ndarray, field: float | np.ndarray, model: str | None = None) -> float | np.ndarray:
        """Estimate total cable Ic from the tape critical-current model."""
        tape_ic = self.stack.tape.critical_current(temperature, field, model=model)
        return self.N_slots * self.stack.N_tapes * tape_ic

    def current_sharing_temperature(
        self,
        field: float | np.ndarray,
        current: float | np.ndarray,
    ) -> float | np.ndarray:
        """Return cable current-sharing temperature T_cs(B, I) assuming equal sharing."""
        total_tapes = self.N_slots * self.stack.N_tapes
        return self.stack.tape.current_sharing_temperature(field, np.asarray(current, dtype=float) / total_tapes)

    def temperature_margin(
        self,
        temperature: float | np.ndarray,
        field: float | np.ndarray,
        current: float | np.ndarray,
    ) -> float | np.ndarray:
        """Return cable temperature margin delta_T_cs = T_cs(B, I) - T in kelvin."""
        total_tapes = self.N_slots * self.stack.N_tapes
        return self.stack.tape.temperature_margin(temperature, field, np.asarray(current, dtype=float) / total_tapes)

    @classmethod
    def sized_for_current(
        cls,
        tape: HTSTape,
        target_current: float,
        temperature: float,
        field: float,
        margin: float = 0.0,
        slot_candidates: tuple[int, ...] = (4, 6, 8),
        **kwargs,
    ) -> "StackedSlotCable":
        """Select the smallest valid cable whose Ic meets the specified current margin."""
        if target_current <= 0.0:
            raise ValueError("target_current must be positive")
        if margin < 0.0:
            raise ValueError("margin must be non-negative")
        required_ic = target_current * (1.0 + margin)
        candidates = []
        for n_slots in slot_candidates:
            tapes_needed = int(np.ceil(required_ic / tape.critical_current(temperature, field) / n_slots))
            cable = cls(
                stack=TapeStack(tape=tape, N_tapes=tapes_needed),
                N_slots=n_slots,    
                **kwargs,
            )
            if cable.stack_clearance_ok and cable.critical_current(temperature, field) >= required_ic:
                candidates.append(cable)
        if not candidates:
            raise ValueError("No candidate slot layout fits the jacket and current requirement")
        return min(candidates, key=lambda candidate: (candidate.N_slots * candidate.stack.N_tapes, candidate.N_slots))

    def __repr__(self) -> str:
        return (f"StackedSlotCable({self.N_slots} stacks, "
                f"{self.stack.N_tapes} tapes/stack, "
                f"jacket OD={self.jacket_outer_diameter*1e3:.1f} mm, "
                f"ins={self.insulation_thick*1e3:.1f} mm/side)")
