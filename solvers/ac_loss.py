"""Geometry-aware transient AC-loss estimator for HTS solenoids."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import numpy as np
from scipy.special import xlogy

from data.materials import (
    COPPER_DEFAULT_RRR,
    HTSTape,
    STAINLESS_STEEL_RESISTIVITY_OHM_M,
    copper_resistivity,
)
from geometry.double_pancake import DoublePancake
from solvers.conductor_field import ConductorFieldSolution
from utils.constants import MU0


@dataclass
class TurnACLoss:
    """Per-turn AC-loss estimate for one winding turn."""
    turn_index: int
    r_m: float
    z_m: float
    B_local_T: float
    Ic_local_A: float
    loss_per_cycle_J_per_m: float
    power_W_per_m: float


@dataclass
class ACLossSolution:
    """Total AC-loss estimate for the full solenoid."""
    current_A: float
    ramp_rate_A_per_s: float
    temperature_K: float
    turns: List[TurnACLoss] = field(default_factory=list)

    @property
    def total_loss_per_cycle_J_per_m(self) -> float:
        return float(sum(turn.loss_per_cycle_J_per_m for turn in self.turns))

    @property
    def total_power_W_per_m(self) -> float:
        return float(sum(turn.power_W_per_m for turn in self.turns))

    @property
    def peak_turn_B_T(self) -> float:
        return float(max((turn.B_local_T for turn in self.turns), default=0.0))

    @property
    def cycle_period_s(self) -> float:
        if abs(self.ramp_rate_A_per_s) < 1e-12:
            return np.inf
        return abs(2.0 * self.current_A / self.ramp_rate_A_per_s)

    @property
    def cycles_per_second(self) -> float:
        period = self.cycle_period_s
        if not np.isfinite(period) or period <= 0.0:
            return 0.0
        return 1.0 / period


class ACLossSolver:
    """First-order, geometry-aware AC-loss estimator for a current-ramped HTS coil.

    Kept for compatibility; the active double-pancake model is
    `DoublePancakeACLossSolver`.
    """

    def __init__(self, solenoid):
        self.sol = solenoid

    def _field_map(self, filament_grid_size: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from solvers.magnetic_field import BFieldSolver

        solver = BFieldSolver(self.sol)
        field_sol = solver.compute(
            r_max=self.sol.r_outer * 2.0,
            z_max=self.sol.height * 0.75,
            nr=60,
            nz=80,
            filament_grid_size=filament_grid_size,
        )
        return field_sol.r, field_sol.z, field_sol.Bmag

    def _field_at_turn(self, turn, r_grid: np.ndarray, z_grid: np.ndarray, Bmag: np.ndarray) -> float:
        r_idx = int(np.argmin(np.abs(r_grid - turn.r_center)))
        z_idx = int(np.argmin(np.abs(z_grid - turn.z_center)))
        return float(Bmag[r_idx, z_idx])

    def _per_turn_hysteresis_loss(
        self,
        turn,
        current_A: float,
        ramp_rate_A_per_s: float,
        temperature_K: float,
        r_grid: np.ndarray,
        z_grid: np.ndarray,
        Bmag: np.ndarray,
    ) -> TurnACLoss:
        tape = self.sol.cable.stack.tape
        B_local = self._field_at_turn(turn, r_grid, z_grid, Bmag)
        Ic_local = float(tape.critical_current(temperature_K, B_local))

        current_ratio = abs(current_A) / max(Ic_local, 1.0)
        q_cycle = (2.0 / 3.0) * MU0 * (tape.width * tape.t_rebco) * max(B_local, 1e-6) * (current_ratio ** 2)

        if not np.isfinite(q_cycle) or q_cycle < 0.0:
            q_cycle = 0.0

        if abs(ramp_rate_A_per_s) < 1e-12:
            power = 0.0
        else:
            cycle_period = abs(2.0 * current_A / ramp_rate_A_per_s)
            cycles_per_second = 1.0 / max(cycle_period, 1e-12)
            power = q_cycle * cycles_per_second

        return TurnACLoss(
            turn_index=0,
            r_m=turn.r_center,
            z_m=turn.z_center,
            B_local_T=B_local,
            Ic_local_A=Ic_local,
            loss_per_cycle_J_per_m=q_cycle,
            power_W_per_m=power,
        )

    def compute(self, current_A: float, ramp_rate_A_per_s: float, temperature_K: float = 20.0) -> ACLossSolution:
        r_grid, z_grid, Bmag = self._field_map()
        turn_losses: List[TurnACLoss] = []
        for idx, turn in enumerate(self.sol.layers):
            result = self._per_turn_hysteresis_loss(
                turn,
                current_A,
                ramp_rate_A_per_s,
                temperature_K,
                r_grid,
                z_grid,
                Bmag,
            )
            result.turn_index = idx
            turn_losses.append(result)

        return ACLossSolution(
            current_A=current_A,
            ramp_rate_A_per_s=ramp_rate_A_per_s,
            temperature_K=temperature_K,
            turns=turn_losses,
        )


@dataclass(frozen=True)
class DoublePancakeACLossSolution:
    """Time- and mechanism-resolved AC-loss solution for the equatorial double pancake."""

    operating_current_A: float
    ramp_rate_A_per_s: float
    temperature_K: float
    cycle_period_s: float
    energy_per_cycle_J: float
    average_power_W: float
    minimum_local_Ic_A: float
    loss_model: str = "Homogenized-stack hysteresis (2/pi twisted Bean-Kim slab) + Campbell-Wilson coupling + PIT-VIPER Cu/SS transverse eddy"

    # Mechanism-resolved integrated energies [J]
    energy_hysteresis_J: float = 0.0
    energy_hysteresis_up_J: float = 0.0
    energy_hysteresis_down_J: float = 0.0
    energy_coupling_J: float = 0.0
    energy_eddy_cu_J: float = 0.0
    energy_eddy_ss_J: float = 0.0

    # Peak diagnostics
    peak_power_W: float = 0.0
    peak_power_time_s: float = 0.0
    peak_ramp_up_power_W: float = 0.0
    peak_ramp_down_power_W: float = 0.0
    peak_hysteresis_W: float = 0.0
    peak_coupling_W: float = 0.0
    peak_eddy_cu_W: float = 0.0
    peak_eddy_ss_W: float = 0.0
    max_current_ratio: float = 0.0

    # Waveform and discretization metadata
    hold_duration_s: float = 5.0
    post_pulse_duration_s: float = 10.0
    dt_s: float = 0.5
    spatial_mode: str = "per_sample"

    # Time series and per-turn arrays (directly usable by the 1D thermal-hydraulic solver)
    time_s: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    current_A: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    power_total_W: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    power_hysteresis_W: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    power_coupling_W: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    power_eddy_cu_W: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    power_eddy_ss_W: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    turn_indices: tuple[int, ...] = ()
    turn_radii_m: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    turn_lengths_m: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    turn_power_W: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    turn_power_ss_W: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    turn_energy_J: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))


class DoublePancakeACLossSolver:
    """Transient AC-loss solver for the equatorial double pancake.

    Evaluates the three dominant electromagnetic loss mechanisms across the
    trapezoidal pulse (0 -> I_op -> hold -> 0 -> post-pulse), using linear field
    scaling B(r, z, t) = B_ref(r, z) * I(t) / I_ref:

      1. HTS homogenized-stack hysteresis (applied external field + transport
         current): Awaji-Kajikawa / Macchiagodena-Savoldi slab law on ramp-up,
         zero during constant-current hold/post-pulse, and Kim trapped-flux
         slab return branch on ramp-down, with twist averaging factor 2/pi
         (Takayasu et al. 2011; Zappatore et al., IEEE TASC 34(5), 4704105,
         2024; Macchiagodena et al., IEEE TASC 33(5), 5900705, 2023).
      2. Inter-tape coupling AC loss (Campbell-Wilson / Oomen 2000 model with
         twist pitch Lp and transverse resistivity rho_perp = k_perp * rho_Cu).
      3. Transverse-field eddy-current losses (Oomen 2000, Eq. 2.26) in the
         partitioned copper former (PIT-VIPER architecture, Sanabria et al.,
         Supercond. Sci. Technol. 37, 115010, 2024) and circular stainless-steel
         jacket.

    All geometry parameters are read dynamically from `double_pancake.solenoid.cable`
    so changing the CICC configuration updates all loss mechanisms automatically.
    """

    def __init__(
        self,
        double_pancake: DoublePancake,
        field: ConductorFieldSolution,
        tape: HTSTape,
        twist_pitch_m: float = 0.20,
        coupling_k_perp: float = 2.0,
        coupling_shape_factor: float = 2.0,
        copper_rrr: float = COPPER_DEFAULT_RRR,
        steel_resistivity_ohm_m: float = STAINLESS_STEEL_RESISTIVITY_OHM_M,
        twist_hysteresis_factor: float = 2.0 / np.pi,
        former_architecture: str = "pit_viper",
    ):
        if twist_pitch_m <= 0.0:
            raise ValueError("twist_pitch_m must be positive")
        if coupling_k_perp <= 0.0 or coupling_shape_factor <= 0.0:
            raise ValueError("coupling parameters must be positive")
        if twist_hysteresis_factor <= 0.0:
            raise ValueError("twist_hysteresis_factor must be positive")
        if former_architecture not in {"pit_viper", "monolithic"}:
            raise ValueError("former_architecture must be 'pit_viper' or 'monolithic'")
        self.double_pancake = double_pancake
        self.field = field
        self.tape = tape
        self.twist_pitch_m = float(twist_pitch_m)
        self.coupling_k_perp = float(coupling_k_perp)
        self.coupling_shape_factor = float(coupling_shape_factor)
        self.copper_rrr = float(copper_rrr)
        self.steel_resistivity_ohm_m = float(steel_resistivity_ohm_m)
        self.twist_hysteresis_factor = float(twist_hysteresis_factor)
        self.former_architecture = former_architecture

    @staticmethod
    def norris_strip_loss_per_length(I_peak_A: float, Ic_A: float) -> float:
        """Full-cycle Norris transport self-field loss [J/m] for an isolated thin strip."""
        if Ic_A <= 0.0:
            raise ValueError("Ic_A must be positive")
        ratio = abs(I_peak_A) / Ic_A
        if ratio >= 1.0:
            raise ValueError("Tape operating current must remain below local Ic")
        bracket = (
            xlogy(1.0 - ratio, 1.0 - ratio)
            + (1.0 + ratio) * np.log1p(ratio)
            - ratio * ratio
        )
        return float(MU0 * Ic_A * Ic_A / np.pi * bracket)

    @staticmethod
    def stack_penetration_field_T(
        Ic_stack_A: float | np.ndarray,
        stack_width_m: float,
        stack_height_m: float,
    ) -> float | np.ndarray:
        """Homogenized-stack slab full-penetration field Bp [T].

        Uses the 1D homogenized-slab expression (Zappatore et al., IEEE Trans.
        Appl. Supercond. 34(5), 4704105, 2024, Eq. 6; Macchiagodena et al.,
        IEEE Trans. Appl. Supercond. 33(5), 5900705, 2023):
            Bp = mu0 * Jc_e * (W / 2) = mu0 * Ic_stack / (2 * D)
        which reproduces the exact saturated magnetic moment M_sat = Jc_e * W / 4
        of a rectangular stack of width W and height D in perpendicular field.
        """
        if stack_width_m <= 0.0 or stack_height_m <= 0.0:
            raise ValueError("Stack width and height must be positive")
        return MU0 * np.asarray(Ic_stack_A, dtype=float) / (2.0 * stack_height_m)

    @staticmethod
    def hysteresis_power_density_ramp_up(
        Be_T: np.ndarray,
        I_stack_A: np.ndarray,
        Be_dot_T_s: np.ndarray,
        I_dot_A_s: np.ndarray,
        Ic_stack_A: np.ndarray,
        Bp_T: np.ndarray,
    ) -> np.ndarray:
        """Instantaneous Awaji-Kajikawa slab hysteresis power density [W/m^3] on ramp-up."""
        Bp = np.maximum(Bp_T, 1e-12)
        Ic = np.maximum(Ic_stack_A, 1e-12)
        b = np.maximum(Be_T, 0.0) / Bp
        i = np.clip(np.abs(I_stack_A) / Ic, 0.0, 1.0 - 1e-9)
        b_dot = np.maximum(Be_dot_T_s, 0.0) / Bp
        i_dot = np.maximum(I_dot_A_s, 0.0) / Ic

        q_dimless = np.zeros_like(b, dtype=float)
        m1 = b <= i
        m2 = (b > i) & (b <= 1.0)
        m3 = b > 1.0

        # Awaji et al., IEEE Trans. Appl. Supercond. 25(3), 4601405 (2015), Eq. (6);
        # Macchiagodena et al., IEEE Trans. Appl. Supercond. 33(5), 5900705 (2023), Eq. (1).
        q_dimless[m1] = (2.0 * b[m1] * i[m1]) * b_dot[m1] + (b[m1] ** 2 + i[m1] ** 2) * i_dot[m1]
        q_dimless[m2] = (b[m2] ** 2 + i[m2] ** 2) * b_dot[m2] + (2.0 * b[m2] * i[m2]) * i_dot[m2]
        q_dimless[m3] = (1.0 + i[m3] ** 2) * b_dot[m3] + (2.0 * i[m3]) * i_dot[m3]
        return np.maximum(0.0, (Bp ** 2 / (2.0 * MU0)) * q_dimless)

    def kim_return_penetration_fields(
        self,
        Be_T: np.ndarray,
        temperature_K: float | np.ndarray,
        n_tapes: int,
        stack_width_m: float,
        stack_height_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 1D Kim trapped-flux reversal field dB_trap and Faraday-shielded Bp_eff on ramp-down.

        For a slab with Jc(T, B) = Jc0(T) * (1 + B / B0(T))^(-beta) during
        discharge (dB/dx = +mu0 * Jc(B)), integrating dB / Jc(B) across the
        effective half-thickness yields the exact trapped center field:
            B_ctr = B0 * [((1 + Be/B0)^(beta+1) + (beta+1) * Bp0 / B0)^(1/(beta+1)) - 1]
        and the exact Faraday-shielded effective penetration field:
            Bp_eff = (B_ctr - Be)^2 / Bp(Be),
        accounting for both internal trapped flux and surface shielding
        (dB/dBe = Jc(B) / Jc(Be) < 1) while reducing identically to Bp in the
        constant-Jc Bean limit.
        """
        Be_arr = np.maximum(np.asarray(Be_T, dtype=float), 0.0)
        T_arr = np.asarray(temperature_K, dtype=float)
        Ic_Be = n_tapes * np.asarray(self.tape.critical_current(T_arr, Be_arr), dtype=float)
        Bp_Be = np.asarray(
            self.stack_penetration_field_T(Ic_Be, stack_width_m, stack_height_m),
            dtype=float,
        )

        if self.tape.ic_model != "analytical":
            return Bp_Be, Bp_Be

        Ic0 = n_tapes * np.asarray(self.tape.critical_current(T_arr, 0.0), dtype=float)
        Bp0 = np.asarray(
            self.stack_penetration_field_T(Ic0, stack_width_m, stack_height_m),
            dtype=float,
        )
        B0 = np.maximum(np.asarray(self.tape.kim_scale_field_T(T_arr), dtype=float), 1e-9)
        beta = float(self.tape.fit_beta)

        B_ctr = B0 * (
            np.power(
                np.power(1.0 + Be_arr / B0, beta + 1.0) + (beta + 1.0) * Bp0 / B0,
                1.0 / (beta + 1.0),
            )
            - 1.0
        )
        dB_trap = np.maximum(B_ctr - Be_arr, 1e-12)
        Bp_eff = (dB_trap ** 2) / np.maximum(Bp_Be, 1e-12)
        return dB_trap, Bp_eff

    @staticmethod
    def hysteresis_power_density_ramp_down(
        Be_T: np.ndarray,
        I_stack_A: np.ndarray,
        Be_peak_T: np.ndarray,
        Bi_peak_T: np.ndarray,
        Be_dot_T_s: np.ndarray,
        I_dot_A_s: np.ndarray,
        Ic_stack_A: np.ndarray,
        Bp_T: np.ndarray,
        Bp_rev_T: np.ndarray | None = None,
        Bp_eff_T: np.ndarray | None = None,
    ) -> np.ndarray:
        """Instantaneous slab hysteresis power density [W/m^3] on ramp-down from peak.

        When `Bp_rev_T` and `Bp_eff_T` are omitted, reduces identically to the
        constant-Jc Bean slab return branch (`Bp_rev = Bp_eff = Bp_T`). When
        supplied from `kim_return_penetration_fields`, incorporates exact 1D
        Kim trapped-flux shielding during discharge.
        """
        Bp = np.maximum(Bp_T, 1e-12)
        Bp_rev = Bp if Bp_rev_T is None else np.maximum(Bp_rev_T, 1e-12)
        Bp_eff = Bp if Bp_eff_T is None else np.maximum(Bp_eff_T, 1e-12)
        Ic = np.maximum(Ic_stack_A, 1e-12)
        i = np.clip(np.abs(I_stack_A) / Ic, 0.0, 1.0 - 1e-9)
        Bi = Bp_eff * i

        dBe = np.maximum(Be_peak_T - Be_T, 0.0)
        dBi = np.maximum(Bi_peak_T - Bi, 0.0)
        db_dot = np.maximum(-Be_dot_T_s, 0.0) / Bp_eff
        di_dot = np.maximum(-I_dot_A_s, 0.0) / Ic

        q_dimless = np.zeros_like(Be_T, dtype=float)
        # Exact neutral-plane breakthrough for field-dominated discharge:
        # dBe - dBi >= 2 * (Bp_rev - Bi_peak) (reduces to dBe >= 2 * Bp when i = 0).
        full = (dBe >= dBi) & ((dBe - dBi) >= 2.0 * np.maximum(Bp_rev - Bi_peak_T, 0.0))
        part = ~full

        if np.any(part):
            # Partial flux reversal from both slab faces (reduces to Bean Bp^2/(3*mu0) when i=0)
            fp = np.minimum(np.maximum(dBe[part] + dBi[part], 0.0) / (2.0 * Bp_rev[part]), 1.0)
            fm = np.minimum(np.abs(dBe[part] - dBi[part]) / (2.0 * Bp_rev[part]), 1.0)
            dBp_dot = np.maximum(db_dot[part] + di_dot[part], 0.0)
            dBm_dot = np.abs(db_dot[part] - di_dot[part])
            q_dimless[part] = 0.5 * ((fp ** 2) * dBp_dot + (fm ** 2) * dBm_dot)

        if np.any(full):
            # Fully reversed critical state: J*E = (Bp_eff^2 / (2*mu0)) * [(1 + i^2)|b_dot| - 2*i*|i_dot|]
            q_dimless[full] = np.maximum(
                (1.0 + i[full] ** 2) * db_dot[full] - 2.0 * i[full] * di_dot[full],
                0.0,
            )

        return np.maximum(0.0, (Bp_eff ** 2 / (2.0 * MU0)) * q_dimless)

    @staticmethod
    def build_trapezoidal_waveform(
        operating_current_A: float,
        ramp_rate_A_per_s: float,
        hold_duration_s: float = 5.0,
        post_pulse_duration_s: float = 10.0,
        dt_s: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build trapezoidal pulse (0 -> I_op -> hold -> 0 -> post-pulse).

        Returns `(time_s, frac, dfrac_dt)` using exact breakpoints so ramp-up,
        hold, ramp-down, and post-pulse intervals are integrated cleanly for
        any `dt_s`.
        """
        if operating_current_A <= 0.0 or ramp_rate_A_per_s <= 0.0:
            raise ValueError("Operating current and ramp rate must be positive")
        if hold_duration_s < 0.0 or post_pulse_duration_s < 0.0 or dt_s <= 0.0:
            raise ValueError("Durations must be non-negative and dt_s must be positive")

        t_ramp = operating_current_A / ramp_rate_A_per_s
        t1 = t_ramp
        t2 = t_ramp + hold_duration_s
        t3 = 2.0 * t_ramp + hold_duration_s
        t4 = t3 + post_pulse_duration_s

        def segment_grid(t_start: float, t_end: float) -> np.ndarray:
            if t_end <= t_start:
                return np.array([t_start], dtype=float)
            n_steps = max(1, int(np.ceil((t_end - t_start) / dt_s - 1e-12)))
            return np.linspace(t_start, t_end, n_steps + 1)

        # Evaluate piecewise-constant rates on each phase cleanly (mid-interval/phase-tagged)
        t_up = segment_grid(0.0, t1)
        t_hold = segment_grid(t1, t2)
        t_dn = segment_grid(t2, t3)
        t_post = segment_grid(t3, t4)

        parts = [t_up]
        if hold_duration_s > 0.0:
            parts.append(t_hold[1:])
        parts.append(t_dn[1:])
        if post_pulse_duration_s > 0.0:
            parts.append(t_post[1:])
        time_s = np.concatenate(parts)

        frac = np.zeros_like(time_s)
        dfrac_dt = np.zeros_like(time_s)

        # Ramp-up: (0, t1], excluding t=0 where initial virgin rate starts smoothly
        m_up = time_s <= t1 + 1e-12
        frac[m_up] = np.clip(time_s[m_up] / t_ramp, 0.0, 1.0)
        dfrac_dt[m_up] = 1.0 / t_ramp

        # Hold: (t1, t2]
        m_hold = (time_s > t1 + 1e-12) & (time_s <= t2 + 1e-12)
        frac[m_hold] = 1.0
        dfrac_dt[m_hold] = 0.0

        # Ramp-down: (t2, t3]
        m_dn = (time_s > t2 + 1e-12) & (time_s <= t3 + 1e-12)
        frac[m_dn] = np.clip((t3 - time_s[m_dn]) / t_ramp, 0.0, 1.0)
        dfrac_dt[m_dn] = -1.0 / t_ramp

        # Post-pulse: > t3
        m_post = time_s > t3 + 1e-12
        frac[m_post] = 0.0
        dfrac_dt[m_post] = 0.0

        return time_s, frac, dfrac_dt

    def _eddy_geometry_factors(self, stack_height_m: float) -> tuple[float, float, float]:
        """Compute transverse-field eddy moment-of-inertia factors J_My [m^4].

        For a long conductor in an arbitrary transverse ramp dB/dt, the
        instantaneous eddy-current power per unit length is:
            P_e'(t) = (J_My / rho) * (dB/dt)^2
        (Oomen, AC Loss in Superconducting Tapes and Cables, 2000, Eq. 2.26,
        removing the sinusoidal 1/2 RMS factor for instantaneous dB/dt).

        For a hollow circular cylinder of radii (R_i, R_o), J_My = pi*(R_o^4 - R_i^4)/4.
        In the default 'pit_viper' architecture (Sanabria et al., Supercond. Sci.
        Technol. 37, 115010, 2024), the copper petals are electrically partitioned
        so eddy loops close separately in the inner ring and in each radial sector
        (orientation-averaged over N_slots symmetric sectors:
        N_slots * a * b * (a^2 + b^2) / 24).
        In the 'monolithic' architecture, eddy currents circulate across the full
        unpartitioned copper former annulus minus the slot cutouts.
        """
        cable = self.double_pancake.solenoid.cable
        r_he = cable.helium_radius
        r_cu_out = cable.jacket_inner_radius
        r_ss_out = cable.jacket_outer_radius
        r_slot_in = max(cable.slot_radius - 0.5 * stack_height_m, r_he)

        if self.former_architecture == "pit_viper":
            # Inner continuous copper annulus in transverse field: pi * (R_slot_in^4 - R_He^4) / 4
            geom_cu_ring = np.pi * max(r_slot_in ** 4 - r_he ** 4, 0.0) / 4.0

            # N_slots electrically isolated copper sectors, orientation-averaged over 2*pi:
            # J_My,avg = N_slots * a * b * (a^2 + b^2) / 24
            a_sec = max(r_cu_out - r_slot_in, 0.0)
            r_mid = 0.5 * (r_slot_in + r_cu_out)
            b_sec = max(2.0 * np.pi * r_mid / cable.N_slots - self.tape.width, 0.0)
            geom_cu_sectors = cable.N_slots * a_sec * b_sec * (a_sec ** 2 + b_sec ** 2) / 24.0
        else:
            # Monolithic unpartitioned copper former: full annulus minus slot cutouts (parallel-axis)
            j_annulus = np.pi * max(r_cu_out ** 4 - r_he ** 4, 0.0) / 4.0
            slot_area = self.tape.width * stack_height_m
            j_slots = cable.N_slots * slot_area * (
                0.5 * (cable.slot_radius ** 2)
                + (self.tape.width ** 2 + stack_height_m ** 2) / 24.0
            )
            geom_cu_ring = max(j_annulus - j_slots, 0.0)
            geom_cu_sectors = 0.0

        # Circular stainless-steel jacket annulus in transverse field: pi * (R_ss_out^4 - R_cu_out^4) / 4
        geom_ss_jacket = np.pi * max(r_ss_out ** 4 - r_cu_out ** 4, 0.0) / 4.0
        return float(geom_cu_ring), float(geom_cu_sectors), float(geom_ss_jacket)

    def compute(
        self,
        operating_current_A: float,
        ramp_rate_A_per_s: float,
        temperature_K: float,
        tapes_per_stack: int | None = None,
        hold_duration_s: float = 5.0,
        post_pulse_duration_s: float = 10.0,
        dt_s: float = 0.5,
        spatial_mode: str = "per_sample",
        turn_temperatures_K: np.ndarray | None = None,
    ) -> DoublePancakeACLossSolution:
        """Compute time- and turn-resolved AC losses for the double pancake.

        Optionally accepts `turn_temperatures_K` with shape `(n_turns,)` or
        `(n_turns, n_time)` (aligned with the double-pancake turn ordering) for
        two-way electro-thermal coupling with `HeliumCoolingSolver`.
        """
        if operating_current_A <= 0.0 or ramp_rate_A_per_s <= 0.0:
            raise ValueError("Operating current and ramp rate must be positive")
        if spatial_mode not in {"per_sample", "per_turn"}:
            raise ValueError("spatial_mode must be 'per_sample' or 'per_turn'")

        cable = self.double_pancake.solenoid.cable
        n_tapes = cable.stack.N_tapes if tapes_per_stack is None else int(tapes_per_stack)
        if n_tapes <= 0:
            raise ValueError("tapes_per_stack must be positive")

        n_slots = cable.N_slots
        stack_width = self.tape.width
        stack_height = n_tapes * self.tape.thickness + max(n_tapes - 1, 0) * cable.stack.gap
        stack_area = stack_width * stack_height

        time_s, frac, dfrac_dt = self.build_trapezoidal_waveform(
            operating_current_A=operating_current_A,
            ramp_rate_A_per_s=ramp_rate_A_per_s,
            hold_duration_s=hold_duration_s,
            post_pulse_duration_s=post_pulse_duration_s,
            dt_s=dt_s,
        )
        n_time = time_s.size
        current_waveform = operating_current_A * frac
        i_stack_wave = (operating_current_A / n_slots) * frac
        i_dot_wave = (operating_current_A / n_slots) * dfrac_dt

        m_up = dfrac_dt > 0.0
        m_dn = dfrac_dt < 0.0
        t_ramp = operating_current_A / ramp_rate_A_per_s
        t_dn_start = t_ramp + hold_duration_s
        t_dn_end = 2.0 * t_ramp + hold_duration_s

        # Reference current at which `self.field` was computed
        ref_turn_current = (
            self.double_pancake.solenoid.layers[self.double_pancake.turn_indices[0]].current
            if self.double_pancake.turn_indices
            else operating_current_A
        )
        field_scale = operating_current_A / max(abs(ref_turn_current), 1e-12)

        # Group field samples by turn
        samples_by_turn: dict[int, list] = {}
        for sample in self.field.samples:
            samples_by_turn.setdefault(sample.turn_index, []).append(sample)

        ordered_turns = tuple(
            idx for idx in self.double_pancake.turn_indices if idx in samples_by_turn
        )
        if not ordered_turns:
            raise ValueError("ConductorFieldSolution contains no samples for this double pancake")

        n_turns = len(ordered_turns)
        turn_radii = np.zeros(n_turns, dtype=float)
        turn_lengths = np.zeros(n_turns, dtype=float)
        turn_power_W = np.zeros((n_turns, n_time), dtype=float)
        turn_power_ss_W = np.zeros((n_turns, n_time), dtype=float)

        t_peak_idx = int(np.argmin(np.abs(time_s - t_ramp)))
        if turn_temperatures_K is not None:
            turn_T_arr = np.asarray(turn_temperatures_K, dtype=float)
            if turn_T_arr.ndim == 1:
                if turn_T_arr.shape != (n_turns,):
                    raise ValueError(f"turn_temperatures_K 1D shape must be ({n_turns},), got {turn_T_arr.shape}")
            elif turn_T_arr.ndim == 2:
                if turn_T_arr.shape != (n_turns, n_time):
                    raise ValueError(
                        f"turn_temperatures_K 2D shape must be ({n_turns}, {n_time}), got {turn_T_arr.shape}"
                    )
            else:
                raise ValueError("turn_temperatures_K must be 1D or 2D")
        else:
            turn_T_arr = None

        power_hyst = np.zeros(n_time, dtype=float)
        power_coupl = np.zeros(n_time, dtype=float)
        power_eddy_cu = np.zeros(n_time, dtype=float)
        power_eddy_ss = np.zeros(n_time, dtype=float)
        energy_hyst_up = 0.0
        energy_hyst_dn = 0.0

        geom_cu_ring, geom_cu_sectors, geom_ss_jacket = self._eddy_geometry_factors(stack_height)
        geom_cu_total = geom_cu_ring + geom_cu_sectors
        coupl_prefactor = (
            (self.coupling_shape_factor / (2.0 * self.coupling_k_perp))
            * ((self.twist_pitch_m / (2.0 * np.pi)) ** 2)
            * stack_area
        )

        minimum_tape_ic = np.inf
        max_current_ratio = 0.0

        for t_pos, turn_index in enumerate(ordered_turns):
            turn = self.double_pancake.solenoid.layers[turn_index]
            turn_radii[t_pos] = turn.r_center
            turn_length = 2.0 * np.pi * turn.r_center
            turn_lengths[t_pos] = turn_length

            turn_samples = samples_by_turn[turn_index]
            raw_b_ext = np.array(
                [np.hypot(s.solenoid_Br_T, s.solenoid_Bz_T) for s in turn_samples],
                dtype=float,
            ) * field_scale
            raw_b_tot = np.array([s.Bmag_T for s in turn_samples], dtype=float) * field_scale

            # Per-turn temperature history for electro-thermal coupling (defaults to scalar temperature_K)
            if turn_T_arr is None:
                T_turn_time: float | np.ndarray = float(temperature_K)
                T_turn_peak = float(temperature_K)
            elif turn_T_arr.ndim == 1:
                T_turn_time = float(turn_T_arr[t_pos])
                T_turn_peak = float(turn_T_arr[t_pos])
            else:
                T_turn_time = turn_T_arr[t_pos]
                T_turn_peak = float(turn_T_arr[t_pos, t_peak_idx])

            # Track conservative minimum local tape Ic at peak current (for compatibility/constraints)
            local_tape_ics = np.asarray(self.tape.critical_current(T_turn_peak, raw_b_tot), dtype=float)
            minimum_tape_ic = min(minimum_tape_ic, float(np.min(local_tape_ics)))

            if spatial_mode == "per_turn":
                b_ext_pts = np.array([float(np.mean(raw_b_ext))], dtype=float)
                b_tot_pts = np.array([float(np.mean(raw_b_tot))], dtype=float)
                stack_weights = np.array([float(n_slots)], dtype=float)
            else:
                # Weight each sample so all stacks in the turn sum to `n_slots`
                unique_stacks = sorted({s.stack_index for s in turn_samples})
                slot_scale = float(n_slots) / float(len(unique_stacks))
                counts = {st: 0 for st in unique_stacks}
                for s in turn_samples:
                    counts[s.stack_index] += 1
                stack_weights = np.array(
                    [slot_scale / counts[s.stack_index] for s in turn_samples],
                    dtype=float,
                )
                b_ext_pts = raw_b_ext
                b_tot_pts = raw_b_tot

            # Broadcast shape: (n_pts, n_time)
            Be = b_ext_pts[:, None] * frac[None, :]
            Be_dot = b_ext_pts[:, None] * dfrac_dt[None, :]
            B_tot = b_tot_pts[:, None] * frac[None, :]
            I_s = np.broadcast_to(i_stack_wave[None, :], Be.shape)
            I_dot = np.broadcast_to(i_dot_wave[None, :], Be.shape)
            T_grid = (
                T_turn_time[None, :]
                if isinstance(T_turn_time, np.ndarray)
                else float(T_turn_time)
            )

            Ic_stack = n_tapes * np.asarray(self.tape.critical_current(T_grid, B_tot), dtype=float)
            Bp = self.stack_penetration_field_T(Ic_stack, stack_width, stack_height)

            ratios = I_s / np.maximum(Ic_stack, 1e-12)
            max_current_ratio = max(max_current_ratio, float(np.max(ratios)))
            if float(np.max(ratios)) >= 1.0:
                raise ValueError(
                    f"Operating current exceeds stack Ic on turn {turn_index + 1} "
                    f"(T_peak={T_turn_peak:.2f} K, max I/Ic = {float(np.max(ratios)):.3f})"
                )

            # 1. HTS hysteresis [W/m^3] -> [W] summed over weighted stack points
            q_hyst = np.zeros_like(Be, dtype=float)
            if np.any(m_up):
                q_hyst[:, m_up] = self.hysteresis_power_density_ramp_up(
                    Be[:, m_up],
                    I_s[:, m_up],
                    Be_dot[:, m_up],
                    I_dot[:, m_up],
                    Ic_stack[:, m_up],
                    Bp[:, m_up],
                )
            if np.any(m_dn):
                T_dn = T_turn_time[None, m_dn] if isinstance(T_turn_time, np.ndarray) else float(T_turn_time)
                Bp_rev_dn, Bp_eff_dn = self.kim_return_penetration_fields(
                    Be[:, m_dn], T_dn, n_tapes, stack_width, stack_height
                )
                _, Bp_eff_pk = self.kim_return_penetration_fields(
                    b_ext_pts, T_turn_peak, n_tapes, stack_width, stack_height
                )
                Ic_peak = n_tapes * np.asarray(self.tape.critical_current(T_turn_peak, b_tot_pts), dtype=float)
                Bi_peak = Bp_eff_pk * np.clip(
                    (operating_current_A / n_slots) / np.maximum(Ic_peak, 1e-12), 0.0, 1.0 - 1e-9
                )
                q_hyst[:, m_dn] = self.hysteresis_power_density_ramp_down(
                    Be[:, m_dn],
                    I_s[:, m_dn],
                    b_ext_pts[:, None],
                    Bi_peak[:, None],
                    Be_dot[:, m_dn],
                    I_dot[:, m_dn],
                    Ic_stack[:, m_dn],
                    Bp[:, m_dn],
                    Bp_rev_T=Bp_rev_dn,
                    Bp_eff_T=Bp_eff_dn,
                )

            # Apply twist averaging factor (default 2/pi; Takayasu et al. 2011; Zappatore et al. 2024)
            p_turn_hyst = (
                self.twist_hysteresis_factor
                * (stack_weights @ q_hyst)
                * stack_area
                * turn_length
            )

            # 2. Inter-tape coupling (twist-averaged in-plane slew <B_dot_b^2> = 0.5 * B_dot^2)
            rho_cu_pts = np.asarray(copper_resistivity(T_grid, B_tot, rrr=self.copper_rrr), dtype=float)
            p_coupl_per_m_pts = (coupl_prefactor / rho_cu_pts) * (0.5 * (Be_dot ** 2))
            p_turn_coupl = (stack_weights @ p_coupl_per_m_pts) * turn_length

            # 3. Copper former & SS jacket eddy currents (turn-mean external field slew)
            b_ext_turn = float(np.mean(raw_b_ext))
            b_tot_turn = float(np.mean(raw_b_tot))
            b_dot_turn_sq = (b_ext_turn * dfrac_dt) ** 2
            rho_cu_turn = np.asarray(
                copper_resistivity(T_turn_time, b_tot_turn * frac, rrr=self.copper_rrr),
                dtype=float,
            )
            p_turn_eddy_cu = (geom_cu_total / rho_cu_turn) * b_dot_turn_sq * turn_length
            p_turn_eddy_ss = (geom_ss_jacket / self.steel_resistivity_ohm_m) * b_dot_turn_sq * turn_length

            p_turn_tot = p_turn_hyst + p_turn_coupl + p_turn_eddy_cu + p_turn_eddy_ss
            turn_power_W[t_pos, :] = p_turn_tot
            turn_power_ss_W[t_pos, :] = p_turn_eddy_ss

            power_hyst += p_turn_hyst
            power_coupl += p_turn_coupl
            power_eddy_cu += p_turn_eddy_cu
            power_eddy_ss += p_turn_eddy_ss

            # Integrate ramp-up and ramp-down hysteresis cleanly using phase boundaries
            m_up_int = time_s <= t_ramp + 1e-12
            m_dn_int = (time_s >= t_dn_start - 1e-12) & (time_s <= t_dn_end + 1e-12)
            energy_hyst_up += float(np.trapezoid(p_turn_hyst[m_up_int], time_s[m_up_int]))
            energy_hyst_dn += float(np.trapezoid(p_turn_hyst[m_dn_int], time_s[m_dn_int]))

        power_total = power_hyst + power_coupl + power_eddy_cu + power_eddy_ss

        # Integrate energies cleanly over each piecewise-smooth phase so step
        # discontinuities at phase switches do not distort trapezoidal integration.
        def integrate_piecewise(y: np.ndarray) -> float:
            total = 0.0
            phase_bounds = [(0.0, t_ramp)]
            if hold_duration_s > 0.0:
                phase_bounds.append((t_ramp, t_dn_start))
            phase_bounds.append((t_dn_start, t_dn_end))
            if post_pulse_duration_s > 0.0:
                phase_bounds.append((t_dn_end, float(time_s[-1])))
            for a, b in phase_bounds:
                mask = (time_s >= a - 1e-12) & (time_s <= b + 1e-12)
                if np.count_nonzero(mask) >= 2:
                    t_seg = time_s[mask]
                    y_seg = y[mask].copy()
                    # At the left boundary of a phase after a discontinuity, use the
                    # right-hand limit (first interior point) for exact phase integration.
                    if a > 0.0 and y_seg.size >= 2:
                        y_seg[0] = y_seg[1]
                    total += float(np.trapezoid(y_seg, t_seg))
            return total

        energy_hyst = integrate_piecewise(power_hyst)
        energy_coupl = integrate_piecewise(power_coupl)
        energy_eddy_cu = integrate_piecewise(power_eddy_cu)
        energy_eddy_ss = integrate_piecewise(power_eddy_ss)
        energy_total = integrate_piecewise(power_total)
        turn_energy_J = np.array([integrate_piecewise(turn_power_W[k]) for k in range(n_turns)], dtype=float)

        # Recompute up/down hysteresis with the same left-limit convention on ramp-down
        m_dn_phase = (time_s >= t_dn_start - 1e-12) & (time_s <= t_dn_end + 1e-12)
        if np.count_nonzero(m_dn_phase) >= 2:
            y_dn = power_hyst[m_dn_phase].copy()
            y_dn[0] = y_dn[1]
            energy_hyst_dn = float(np.trapezoid(y_dn, time_s[m_dn_phase]))

        cycle_duration = float(time_s[-1])
        average_power = energy_total / max(cycle_duration, 1e-12)
        peak_idx = int(np.argmax(power_total))
        peak_up = float(np.max(power_total[m_up])) if np.any(m_up) else 0.0
        peak_dn = float(np.max(power_total[m_dn])) if np.any(m_dn) else 0.0

        return DoublePancakeACLossSolution(
            operating_current_A=float(operating_current_A),
            ramp_rate_A_per_s=float(ramp_rate_A_per_s),
            temperature_K=float(temperature_K if turn_T_arr is None else np.mean(turn_T_arr)),
            cycle_period_s=cycle_duration,
            energy_per_cycle_J=float(energy_total),
            average_power_W=float(average_power),
            minimum_local_Ic_A=float(minimum_tape_ic),
            energy_hysteresis_J=float(energy_hyst),
            energy_hysteresis_up_J=float(energy_hyst_up),
            energy_hysteresis_down_J=float(energy_hyst_dn),
            energy_coupling_J=float(energy_coupl),
            energy_eddy_cu_J=float(energy_eddy_cu),
            energy_eddy_ss_J=float(energy_eddy_ss),
            peak_power_W=float(power_total[peak_idx]),
            peak_power_time_s=float(time_s[peak_idx]),
            peak_ramp_up_power_W=peak_up,
            peak_ramp_down_power_W=peak_dn,
            peak_hysteresis_W=float(np.max(power_hyst)),
            peak_coupling_W=float(np.max(power_coupl)),
            peak_eddy_cu_W=float(np.max(power_eddy_cu)),
            peak_eddy_ss_W=float(np.max(power_eddy_ss)),
            max_current_ratio=float(max_current_ratio),
            hold_duration_s=float(hold_duration_s),
            post_pulse_duration_s=float(post_pulse_duration_s),
            dt_s=float(dt_s),
            spatial_mode=spatial_mode,
            time_s=time_s,
            current_A=current_waveform,
            power_total_W=power_total,
            power_hysteresis_W=power_hyst,
            power_coupling_W=power_coupl,
            power_eddy_cu_W=power_eddy_cu,
            power_eddy_ss_W=power_eddy_ss,
            turn_indices=ordered_turns,
            turn_radii_m=turn_radii,
            turn_lengths_m=turn_lengths,
            turn_power_W=turn_power_W,
            turn_power_ss_W=turn_power_ss_W,
            turn_energy_J=turn_energy_J,
        )
