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
    jacket_thick: float = 2.0e-3  # m, SS jacket thickness, pensez à changer ou à itérer
    former_thick: float = 2e-3  # m, copper former thickness
    former_material: str = "Copper"
    helium_channel_diameter: float = 7.0e-3  # m, diameter of central helium cooling channel
    void_fraction: float = 0.0

    @property
    def jacket_outer_radius(self) -> float:
        """Outer radius of the circular SS jacket."""
        return self.jacket_outer_diameter / 2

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
        """Approximate slot-center radius for the selected slot count."""
        return 8.5e-3 if self.N_slots <= 4 else 7.5e-3 #Verify if we can find a computable way to do it

    @property
    def stack_clearance_ok(self) -> bool:
        """Check radial and tangential clearance of the oriented stacks."""
        half_radial = 0.5 * self.stack.height
        half_tangential = 0.5 * self.stack.width
        for cx, cy, theta in self.stack_geometry:
            radial_center = np.hypot(cx, cy)
            if radial_center - half_radial < self.helium_radius - 1e-12:
                return False
            if radial_center + half_radial > self.jacket_inner_radius + 1e-12:
                return False
            if half_tangential > radial_center * np.sin(np.pi / self.N_slots) + 1e-12:
                return False
        return True

    @property
    def conduit_side(self) -> float:
        """Effective conductor side for solenoid packing (outer jacket diameter)."""
        return self.jacket_outer_diameter

    @property
    def A_conduit(self) -> float:
        """Cross-sectional area of the circular steel jacket."""
        return np.pi * self.jacket_outer_radius**2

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
                f"jacket OD={self.jacket_outer_diameter*1e3:.1f} mm)")
