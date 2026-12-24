"""Double-pancake selection from the equatorial rows of a solenoid winding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data.coils import Solenoid


@dataclass(frozen=True)
class  DoublePancake:
    """Two adjacent axial winding rows straddling a solenoid's equatorial plane."""

    solenoid: Solenoid
    turn_indices: tuple[int, ...]
    pancake_z_positions_m: tuple[float, float]

    @classmethod
    def from_equatorial_rows(cls, solenoid: Solenoid) -> "DoublePancake":
        if not solenoid.layers:
            raise ValueError("Cannot select a double pancake from an empty solenoid")

        z_positions = np.array(sorted({round(turn.z_center, 12) for turn in solenoid.layers}))
        if z_positions.size < 2:
            raise ValueError("The solenoid must have at least two axial winding rows")

        selected_z = sorted(z_positions, key=lambda value: (abs(value), value))[:2]
        selected_z = tuple(sorted(float(value) for value in selected_z))
        turn_indices = tuple(sorted(
            (
                index
                for index, turn in enumerate(solenoid.layers)
                if any(np.isclose(turn.z_center, z, rtol=0.0, atol=1e-10) for z in selected_z)
            ),
            key=lambda index: (
                solenoid.layers[index].z_center,
                solenoid.layers[index].r_center,
            ),
        ))
        if len(turn_indices) == 0:
            raise ValueError("No winding turns found in the selected equatorial rows")
        return cls(
            solenoid=solenoid,
            turn_indices=turn_indices,
            pancake_z_positions_m=selected_z,
        )

    @property
    def turns_per_pancake(self) -> int:
        return sum(
            np.isclose(self.solenoid.layers[index].z_center, z, rtol=0.0, atol=1e-10)
            for index in self.turn_indices
            for z in (self.pancake_z_positions_m[0],)
        )

    @property
    def turn_count(self) -> int:
        return len(self.turn_indices)

    @property
    def conductor_length_m(self) -> float:
        return float(sum(2.0 * np.pi * self.solenoid.layers[index].r_center for index in self.turn_indices))