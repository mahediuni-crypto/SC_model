"""Two-dimensional magnetic field model of a radial stacked-slot cable."""

from dataclasses import dataclass

import numpy as np

from data.conductors import StackedSlotCable
from utils.constants import MU0


@dataclass(frozen=True)
class StackField:
    """Local field at one HTS stack in the cable cross-section."""
    stack_index: int
    angle_deg: float
    center_field_T: float
    inner_edge_field_T: float
    inner_edge_radial_T: float
    inner_edge_tangential_T: float
    inner_edge_angle_deg: float


class CableCrossSectionFieldSolver:
    """Compute the self-field of the rectangular HTS petals in 2D."""

    def __init__(self, cable: StackedSlotCable, filament_grid_size: int = 4):
        if filament_grid_size < 2:
            raise ValueError("filament_grid_size must be at least 2")
        self.cable = cable
        self.filament_grid_size = int(filament_grid_size)

    def _filaments(self, current: float) -> list[tuple[float, float, float]]:
        """Return (x, y, current) filaments for all oriented rectangular stacks."""
        n = self.filament_grid_size
        stack_current = current / self.cable.N_slots
        filament_current = stack_current / (n * n)

        filaments = []
        w_cell = self.cable.stack.width / n
        h_cell = self.cable.stack.height / n

        for cx, cy, angle in self.cable.stack_geometry:
            radial = np.array([np.cos(angle), np.sin(angle)])
            tangential = np.array([-np.sin(angle), np.cos(angle)])
            for jdx in range(n * n):
                line_rec = jdx // n
                column_rec = jdx % n

                x_c = w_cell/2 + column_rec * w_cell - self.cable.stack.width/2
                y_c = h_cell/2 + line_rec * h_cell - self.cable.stack.height/2

                point = np.array([cx, cy]) + y_c * radial + x_c * tangential
                filaments.append((point[0], point[1], filament_current))

        return filaments

    @staticmethod
    def _field_from_filaments(
        x: float,
        y: float,
        filaments_array: np.ndarray, # On passe maintenant un tableau NumPy 2D
    ) -> tuple[float, float]:
        """Return Bx, By from z-directed current filaments (Vectorized)."""
        # filaments_array contient [x_f, y_f, current] pour tous les filaments
        dx = x - filaments_array[:, 0]
        dy = y - filaments_array[:, 1]
        I = filaments_array[:, 2]
        
        rho2 = dx * dx + dy * dy
        
        # Filtre pour éviter la division par zéro (si on tombe pile sur un filament)
        valid = rho2 > 1e-20
        
        # Loi de Biot-Savart 2D (fil rectiligne infini)
        factor = np.zeros_like(rho2)
        factor[valid] = (MU0 * I[valid]) / (2.0 * np.pi * rho2[valid])
        
        # Somme vectorielle de toutes les contributions
        bx = np.sum(-factor * dy)
        by = np.sum(factor * dx)
        
        return bx, by

    def compute(self, current: float) -> list[StackField]:
        """Compute center and inner-edge fields for every radial stack."""
        filaments = np.asarray(self._filaments(current), dtype=float)
        results = []
        half_radial = 0.5 * self.cable.stack.height

        for index, (cx, cy, theta) in enumerate(self.cable.stack_geometry):
            radial = np.array([np.cos(theta), np.sin(theta)])
            tangential = np.array([-np.sin(theta), np.cos(theta)])
            edge = np.array([cx, cy]) - half_radial * radial

            center_bx, center_by = self._field_from_filaments(cx, cy, filaments)
            edge_bx, edge_by = self._field_from_filaments(edge[0], edge[1], filaments)
            edge_vector = np.array([edge_bx, edge_by])
            radial_field = float(np.dot(edge_vector, radial))
            tangential_field = float(np.dot(edge_vector, tangential))
            edge_magnitude = float(np.hypot(edge_bx, edge_by))
            angle = float(np.degrees(np.arctan2(abs(radial_field), abs(tangential_field))))

            results.append(StackField(
                stack_index=index,
                angle_deg=float(np.degrees(theta)),
                center_field_T=float(np.hypot(center_bx, center_by)),
                inner_edge_field_T=edge_magnitude,
                inner_edge_radial_T=radial_field,
                inner_edge_tangential_T=tangential_field,
                inner_edge_angle_deg=angle,
            ))
        return results
