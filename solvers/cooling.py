"""First-pass helium enthalpy balance for the double-pancake loss estimate."""

from __future__ import annotations

from dataclasses import dataclass

from CoolProp.CoolProp import PropsSI

from data.materials import HERMES_LIFT_FACTORS, HTSTape
from geometry.double_pancake import DoublePancake
from solvers.ac_loss import DoublePancakeACLossSolver, DoublePancakeACLossSolution


@dataclass(frozen=True)
class CoolingSolution:
    """Ideal steady-flow cooling limit and corresponding temperature margin."""

    inlet_temperature_K: float
    pressure_Pa: float
    maximum_mass_flow_kg_per_s: float
    minimum_mass_flow_kg_per_s: float
    outlet_temperature_at_max_flow_K: float
    hermes_supported_temperature_limit_K: float
    target_outlet_temperature_K: float
    conservative_temperature_margin_at_max_flow_K: float
    heat_load_W: float
    passes_available_flow_limit: bool


class HeliumCoolingSolver:
    """Steady, single-channel helium enthalpy balance using CoolProp properties.

    Assumes ideal thermal contact between helium and HTS, no pressure drop, one
    effective flow path, and uniform deposition of cycle-averaged modeled loss.
    The resulting flow is an optimistic lower bound, not a cooling guarantee.
    """

    def __init__(
        self,
        double_pancake: DoublePancake,
        loss_solver: DoublePancakeACLossSolver,
        tape: HTSTape,
        tapes_per_stack: int,
        operating_current_A: float,
        required_margin_K: float = 5.0,
    ):
        self.double_pancake = double_pancake
        self.loss_solver = loss_solver
        self.tape = tape
        self.tapes_per_stack = tapes_per_stack
        self.operating_current_A = operating_current_A
        self.required_margin_K = required_margin_K

    def _hermes_supported_limit(self, peak_field_T: float) -> float:
        supported_temperatures = [
            temperature
            for temperature, table in HERMES_LIFT_FACTORS.items()
            if peak_field_T <= max(table)
        ]
        if not supported_temperatures:
            raise ValueError("Peak field lies outside the Hermes data field range")
        return float(max(supported_temperatures))

    def _validate_capacity_at_supported_limit(
        self,
        peak_field_T: float,
        temperature_limit_K: float,
    ) -> None:
        cable = self.double_pancake.solenoid.cable
        if cable.critical_current(temperature_limit_K, peak_field_T) < self.operating_current_A:
            raise ValueError(
                "Cable Ic at the highest Hermes-supported temperature is below rated current; "
                "cannot establish the requested temperature margin from current data."
            )

    def compute(
        self,
        inlet_temperature_K: float = 4.5,
        pressure_Pa: float = 5.0e5,
        maximum_mass_flow_kg_per_s: float = 15.0e-3,
        ramp_rate_A_per_s: float = 0.2e3,
    ) -> tuple[CoolingSolution, DoublePancakeACLossSolution]:
        if (inlet_temperature_K <= 0.0 or pressure_Pa <= 0.0
                or maximum_mass_flow_kg_per_s <= 0.0 or ramp_rate_A_per_s <= 0.0):
            raise ValueError("Inlet temperature, pressure, and maximum mass flow must be positive")

        peak_field = max(sample.Bmag_T for sample in self.loss_solver.field.samples)
        hermes_limit = self._hermes_supported_limit(peak_field)
        self._validate_capacity_at_supported_limit(peak_field, hermes_limit)
        target_outlet_temperature = hermes_limit - self.required_margin_K
        if target_outlet_temperature <= inlet_temperature_K:
            raise ValueError("Inlet helium temperature already exceeds the 5 K-margin outlet limit")

        loss = self.loss_solver.compute(
            operating_current_A=self.operating_current_A,
            ramp_rate_A_per_s=ramp_rate_A_per_s,
            temperature_K=target_outlet_temperature,
            tapes_per_stack=self.tapes_per_stack,
        )

        inlet_enthalpy = PropsSI("Hmass", "T", inlet_temperature_K, "P", pressure_Pa, "Helium")
        outlet_enthalpy = PropsSI(
            "Hmass", "T", target_outlet_temperature, "P", pressure_Pa, "Helium"
        )
        enthalpy_rise = outlet_enthalpy - inlet_enthalpy
        if enthalpy_rise <= 0.0:
            raise ValueError("Helium enthalpy rise to the allowable outlet temperature is not positive")

        minimum_flow = loss.average_power_W / enthalpy_rise
        outlet_enthalpy_at_max_flow = inlet_enthalpy + (
            loss.average_power_W / maximum_mass_flow_kg_per_s
        )
        outlet_at_max_flow = PropsSI(
            "T", "P", pressure_Pa, "Hmass", outlet_enthalpy_at_max_flow, "Helium"
        )
        return CoolingSolution(
            inlet_temperature_K=inlet_temperature_K,
            pressure_Pa=pressure_Pa,
            maximum_mass_flow_kg_per_s=maximum_mass_flow_kg_per_s,
            minimum_mass_flow_kg_per_s=float(minimum_flow),
            outlet_temperature_at_max_flow_K=float(outlet_at_max_flow),
            hermes_supported_temperature_limit_K=hermes_limit,
            target_outlet_temperature_K=target_outlet_temperature,
            conservative_temperature_margin_at_max_flow_K=float(hermes_limit - outlet_at_max_flow),
            heat_load_W=loss.average_power_W,
            passes_available_flow_limit=minimum_flow <= maximum_mass_flow_kg_per_s,
        ), loss