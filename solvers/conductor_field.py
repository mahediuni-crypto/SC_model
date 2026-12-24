"""Coupled solenoid and cable self-field evaluation at HTS conductor samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data.coils import Solenoid
from solvers.cable_cross_section import CableCrossSectionFieldSolver
from solvers.magnetic_field import BFieldSolver
from utils.constants import MU0


@dataclass(frozen=True)
class ConductorFieldSample:
    """Combined field at one sample in an HTS stack cross-section."""

    turn_index: int
    stack_index: int
    local_x_m: float
    local_y_m: float
    r_m: float
    z_m: float
    solenoid_Br_T: float
    solenoid_Bz_T: float
    cable_Br_T: float
    cable_Bz_T: float
    Br_T: float
    Bz_T: float
    Bmag_T: float


@dataclass(frozen=True)
class ConductorFieldSolution:
    """Sampled total field across the HTS stacks throughout the solenoid."""

    samples: tuple[ConductorFieldSample, ...]

    @property
    def peak(self) -> ConductorFieldSample:
        if not self.samples:
            raise ValueError("No conductor field samples were produced")
        return max(self.samples, key=lambda sample: sample.Bmag_T)

    def samples_for_turn(self, turn_index: int) -> tuple[ConductorFieldSample, ...]:
        return tuple(sample for sample in self.samples if sample.turn_index == turn_index)


class ConductorFieldSolver:
    """Combine external solenoid field and cable self-field at stack samples.

    The cable cross-section x-axis maps to the winding radial direction and its
    y-axis maps to negative axial direction, giving a right-handed frame with
    positive azimuthal transport current.
    """

    def __init__(
        self,
        solenoid: Solenoid,
        samples_per_axis: int = 5,
        cable_filament_grid_size: int = 10,
        solenoid_filament_grid_size: int = 2,
    ):
        if samples_per_axis < 2:
            raise ValueError("samples_per_axis must be at least 2")
        if cable_filament_grid_size < 2 or solenoid_filament_grid_size < 2:
            raise ValueError("filament grid sizes must be at least 2")
        self.sol = solenoid
        self.samples_per_axis = int(samples_per_axis)
        self.cable_filament_grid_size = int(cable_filament_grid_size)
        self.solenoid_filament_grid_size = int(solenoid_filament_grid_size)

    def _sample_locations(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cable = self.sol.cable
        fractions = np.linspace(0.05, 0.95, self.samples_per_axis)
        tangential_offsets = (fractions - 0.5) * cable.stack.width
        radial_offsets = (fractions - 0.5) * cable.stack.height
        local_x = []
        local_y = []
        stack_indices = []
        for stack_index, (cx, cy, theta) in enumerate(cable.stack_geometry):
            radial = np.array([np.cos(theta), np.sin(theta)])
            tangential = np.array([-np.sin(theta), np.cos(theta)])
            for radial_offset in radial_offsets:
                for tangential_offset in tangential_offsets:
                    point = (
                        np.array([cx, cy])
                        + radial_offset * radial
                        + tangential_offset * tangential
                    )
                    local_x.append(point[0])
                    local_y.append(point[1])
                    stack_indices.append(stack_index)
        return (
            np.asarray(local_x),
            np.asarray(local_y),
            np.asarray(stack_indices, dtype=int),
            np.asarray(tangential_offsets),
            np.asarray(radial_offsets),
        )

    @staticmethod
    def _cable_self_field(
        x: np.ndarray,
        y: np.ndarray,
        filaments: list[tuple[float, float, float]],
    ) -> tuple[np.ndarray, np.ndarray]:
        source_x = np.asarray([item[0] for item in filaments])[:, None]
        source_y = np.asarray([item[1] for item in filaments])[:, None]
        source_current = np.asarray([item[2] for item in filaments])[:, None]
        dx = x[None, :] - source_x
        dy = y[None, :] - source_y
        radius_squared = dx * dx + dy * dy
        valid = radius_squared > 1e-20
        factor = np.zeros_like(radius_squared)
        factor[valid] = MU0 * source_current.repeat(x.size, axis=1)[valid] / (
            2.0 * np.pi * radius_squared[valid]
        )
        bx = np.sum(-factor * dy, axis=0)
        by = np.sum(factor * dx, axis=0)
        return bx, by

    def _prepare_cable_field(self):
        cable = self.sol.cable
        local_x, local_y, stack_indices, _, _ = self._sample_locations()
        source_solver = CableCrossSectionFieldSolver(
            cable,
            filament_grid_size=self.cable_filament_grid_size,
        )
        cable_filaments = source_solver._filaments(self.sol.layers[0].current if self.sol.layers else 0.0)
        cable_bx, cable_by = self._cable_self_field(local_x, local_y, cable_filaments)
        return local_x, local_y, stack_indices, cable_bx, cable_by

    def _compute_turn_samples(
        self,
        turn_index: int,
        local_x: np.ndarray,
        local_y: np.ndarray,
        stack_indices: np.ndarray,
        cable_bx: np.ndarray,
        cable_by: np.ndarray,
    ) -> tuple[ConductorFieldSample, ...]:
        turn = self.sol.layers[turn_index]
        sample_r = turn.r_center + local_x
        sample_z = turn.z_center - local_y
        field_solver = BFieldSolver(self.sol)
        solenoid_br, solenoid_bz = field_solver.field_at_points(
            sample_r,
            sample_z,
            exclude_turn_index=turn_index,
            filament_grid_size=self.solenoid_filament_grid_size,
        )

        # Local y is negative global z, so the cable By component reverses sign.
        total_br = solenoid_br + cable_bx
        total_bz = solenoid_bz - cable_by
        magnitudes = np.hypot(total_br, total_bz)
        return tuple(
            ConductorFieldSample(
                turn_index=turn_index,
                stack_index=int(stack_indices[sample_index]),
                local_x_m=float(local_x[sample_index]),
                local_y_m=float(local_y[sample_index]),
                r_m=float(sample_r[sample_index]),
                z_m=float(sample_z[sample_index]),
                solenoid_Br_T=float(solenoid_br[sample_index]),
                solenoid_Bz_T=float(solenoid_bz[sample_index]),
                cable_Br_T=float(cable_bx[sample_index]),
                cable_Bz_T=float(-cable_by[sample_index]),
                Br_T=float(total_br[sample_index]),
                Bz_T=float(total_bz[sample_index]),
                Bmag_T=float(magnitudes[sample_index]),
            )
            for sample_index in range(local_x.size)
        )

    def compute_innermost_turn(self) -> ConductorFieldSolution:
        """Evaluate the coupled field on the innermost turn nearest the mid-plane."""
        if not self.sol.layers:
            return ConductorFieldSolution(samples=())
        min_radius = min(turn.r_center for turn in self.sol.layers)
        candidate_indices = [
            index for index, turn in enumerate(self.sol.layers)
            if np.isclose(turn.r_center, min_radius, rtol=1e-9, atol=1e-12)
        ]
        turn_index = min(candidate_indices, key=lambda index: abs(self.sol.layers[index].z_center))
        local_x, local_y, stack_indices, cable_bx, cable_by = self._prepare_cable_field()
        samples = self._compute_turn_samples(
            turn_index, local_x, local_y, stack_indices, cable_bx, cable_by
        )
        return ConductorFieldSolution(samples=samples)

    def compute(self, turn_indices: tuple[int, ...] | None = None) -> ConductorFieldSolution:
        if not self.sol.layers:
            return ConductorFieldSolution(samples=())
        local_x, local_y, stack_indices, cable_bx, cable_by = self._prepare_cable_field()
        selected_indices = (
            tuple(range(len(self.sol.layers))) if turn_indices is None else tuple(turn_indices)
        )
        if any(index < 0 or index >= len(self.sol.layers) for index in selected_indices):
            raise IndexError("turn_indices contains an index outside the solenoid winding")
        samples = []
        for turn_index in selected_indices:
            samples.extend(self._compute_turn_samples(
                turn_index, local_x, local_y, stack_indices, cable_bx, cable_by
            ))
        return ConductorFieldSolution(samples=tuple(samples))