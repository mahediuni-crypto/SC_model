"""1D transient supercritical-helium cooling solver for the equatorial double pancake.

Models the symmetric two-branch hydraulic layout of a double pancake (common
helium inlet at the innermost, highest-field turn splitting into two parallel
single-pancake branches of equal mass flow m_branch = m_total / 2 flowing
radially outward). Solves the coupled 1D finite-volume energy equations for
supercritical helium and the lumped Cu/HTS conductor using CoolProp properties,
Gnielinski convection, Wiedemann-Franz axial conduction, and quasi-steady
Darcy-Weisbach pressure drop, and evaluates the local current-sharing margin
delta_T_cs(s, t) = T_cs(B(s, t), I(t)) - T_solid(s, t).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import CoolProp.CoolProp as CP
import numpy as np
from scipy.linalg import solve_banded

from data.materials import (
    COPPER_DEFAULT_RRR,
    COPPER_DENSITY_KG_M3,
    HTSTape,
    copper_resistivity,
    copper_specific_heat,
    copper_thermal_conductivity,
)
from geometry.double_pancake import DoublePancake
from solvers.ac_loss import DoublePancakeACLossSolution, DoublePancakeACLossSolver


HELIUM_CRITICAL_PRESSURE_PA = 2.2746e5  # ~2.275 bar
HELIUM_CRITICAL_TEMPERATURE_K = 5.1953  # K


@dataclass(frozen=True)
class CoolingSolution:
    """1D transient cooling result and minimum-flow sizing summary for the double pancake."""

    # Core operating & sizing summary (backward-compatible fields)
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

    # 1D transient performance at the selected operating mass flow
    operating_mass_flow_kg_per_s: float = 0.0
    branch_mass_flow_kg_per_s: float = 0.0
    required_margin_K: float = 5.0
    minimum_temperature_margin_K: float = 0.0
    minimum_margin_position_m: float = 0.0
    minimum_margin_time_s: float = 0.0
    minimum_margin_T_solid_K: float = 0.0
    minimum_margin_T_cs_K: float = 0.0
    minimum_margin_field_T: float = 0.0
    max_solid_temperature_K: float = 0.0
    max_solid_temp_position_m: float = 0.0
    max_solid_temp_time_s: float = 0.0
    max_helium_temperature_K: float = 0.0
    max_outlet_temperature_K: float = 0.0
    final_outlet_temperature_K: float = 0.0
    max_pressure_drop_Pa: float = 0.0
    min_outlet_pressure_Pa: float = 0.0
    min_reynolds_number: float = 0.0
    max_reynolds_number: float = 0.0
    min_convection_h_W_m2K: float = 0.0
    max_convection_h_W_m2K: float = 0.0

    # Energy conservation diagnostics (double-pancake total = 2 symmetric branches)
    energy_ac_in_J: float = 0.0
    energy_advected_discrete_J: float = 0.0
    energy_advected_enthalpy_J: float = 0.0
    energy_stored_he_J: float = 0.0
    energy_stored_solid_J: float = 0.0
    discrete_energy_balance_rel_error: float = 0.0
    enthalpy_energy_balance_rel_error: float = 0.0

    # Constraint compliance flags
    supercritical_pressure_ok: bool = True
    turbulent_regime_ok: bool = True
    meets_margin_requirement: bool = False

    # Discretization metadata
    n_cells_per_turn: int = 8
    dt_s: float = 0.5
    branch_length_m: float = 0.0

    # 1D spatial-temporal histories for one symmetric branch (shapes: (Nx,), (Nt,), (Nx, Nt))
    s_m: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    time_s: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    T_he_history_K: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    T_solid_history_K: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    P_history_Pa: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=float))
    T_cs_at_min_margin_K: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    margin_at_min_margin_K: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))


class _HeliumPropertyTable:
    """Fast bilinear CoolProp lookup table for supercritical helium over (T, P)."""

    def __init__(self, t_min_K: float, t_max_K: float, p_min_Pa: float, p_max_Pa: float, nt: int = 180, np_pts: int = 12):
        t_grid = np.linspace(max(t_min_K, 3.2), max(t_max_K, 40.0), nt)
        p_low = max(p_min_Pa, HELIUM_CRITICAL_PRESSURE_PA * 1.05)
        p_high = max(p_max_Pa, p_low + 0.5e5)
        p_grid = np.linspace(p_low, p_high, np_pts)

        rho = np.empty((nt, np_pts), dtype=float)
        cp = np.empty((nt, np_pts), dtype=float)
        mu = np.empty((nt, np_pts), dtype=float)
        k_th = np.empty((nt, np_pts), dtype=float)
        h_mass = np.empty((nt, np_pts), dtype=float)
        u_mass = np.empty((nt, np_pts), dtype=float)

        state = CP.AbstractState("HEOS", "Helium")

        def eval_point(t_val: float, p_val: float) -> tuple[float, float, float, float, float, float]:
            state.update(CP.PT_INPUTS, p_val, t_val)
            r_v = float(state.rhomass())
            cp_v = float(state.cpmass())
            h_v = float(state.hmass())
            u_v = float(state.umass())
            try:
                mu_v = float(state.viscosity())
                k_v = float(state.conductivity())
            except ValueError:
                # CoolProp occasionally fails on transport properties right on the
                # He pseudocritical ridge; bracket symmetrically in T.
                mu_v = k_v = np.nan
                for delta in (0.02, 0.05, 0.15):
                    try:
                        state.update(CP.PT_INPUTS, p_val, max(3.0, t_val - delta))
                        mu_lo, k_lo = float(state.viscosity()), float(state.conductivity())
                        state.update(CP.PT_INPUTS, p_val, t_val + delta)
                        mu_hi, k_hi = float(state.viscosity()), float(state.conductivity())
                        mu_v = 0.5 * (mu_lo + mu_hi)
                        k_v = 0.5 * (k_lo + k_hi)
                        break
                    except ValueError:
                        continue
                if not (np.isfinite(mu_v) and np.isfinite(k_v)):
                    raise
            return r_v, cp_v, mu_v, k_v, h_v, u_v

        for j, p_val in enumerate(p_grid):
            for i, t_val in enumerate(t_grid):
                rho[i, j], cp[i, j], mu[i, j], k_th[i, j], h_mass[i, j], u_mass[i, j] = eval_point(
                    float(t_val), float(p_val)
                )

        self.t_min = float(t_grid[0])
        self.t_max = float(t_grid[-1])
        self.p_min = float(p_grid[0])
        self.p_max = float(p_grid[-1])
        self._nt = nt
        self._np = np_pts
        self._inv_dt = (nt - 1) / (self.t_max - self.t_min)
        self._inv_dp = (np_pts - 1) / (self.p_max - self.p_min)

        # Stack all 6 tables along the last axis so one vectorized bilinear lookup
        # evaluates (rho, cp, mu, k, h, u) simultaneously in pure NumPy.
        self._tables = np.stack((rho, cp, mu, k_th, h_mass, u_mass), axis=-1)

    def _interp_all(self, T: np.ndarray, P: np.ndarray) -> np.ndarray:
        T_c = np.clip(np.asarray(T, dtype=float), self.t_min, self.t_max)
        P_c = np.clip(np.asarray(P, dtype=float), self.p_min, self.p_max)
        T_b, P_b = np.broadcast_arrays(T_c, P_c)

        ft = (T_b - self.t_min) * self._inv_dt
        fp = (P_b - self.p_min) * self._inv_dp
        it = np.minimum(ft.astype(int), self._nt - 2)
        ip = np.minimum(fp.astype(int), self._np - 2)
        wt = (ft - it)[..., None]
        wp = (fp - ip)[..., None]

        v00 = self._tables[it, ip]
        v10 = self._tables[it + 1, ip]
        v01 = self._tables[it, ip + 1]
        v11 = self._tables[it + 1, ip + 1]
        return (
            (1.0 - wt) * (1.0 - wp) * v00
            + wt * (1.0 - wp) * v10
            + (1.0 - wt) * wp * v01
            + wt * wp * v11
        )

    def properties(self, T: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vals = self._interp_all(T, P)
        return vals[..., 0], vals[..., 1], vals[..., 2], vals[..., 3], vals[..., 4]

    def enthalpy(self, T: np.ndarray, P: np.ndarray) -> np.ndarray:
        return self._interp_all(T, P)[..., 4]

    def internal_energy(self, T: np.ndarray, P: np.ndarray) -> np.ndarray:
        return self._interp_all(T, P)[..., 5]


class HeliumCoolingSolver:
    """1D transient supercritical-helium thermohydraulic solver for a double pancake."""

    def __init__(
        self,
        double_pancake: DoublePancake,
        loss_solver: DoublePancakeACLossSolver,
        tape: HTSTape,
        tapes_per_stack: int | None = None,
        operating_current_A: float = 50e3,
        required_margin_K: float = 5.0,
        copper_rrr: float = COPPER_DEFAULT_RRR,
    ):
        self.double_pancake = double_pancake
        self.loss_solver = loss_solver
        self.tape = tape
        cable = double_pancake.solenoid.cable
        self.tapes_per_stack = cable.stack.N_tapes if tapes_per_stack is None else int(tapes_per_stack)
        self.operating_current_A = float(operating_current_A)
        self.required_margin_K = float(required_margin_K)
        self.copper_rrr = float(copper_rrr)
        self._prop_cache: dict[tuple[float, float], _HeliumPropertyTable] = {}

    def _get_property_table(self, inlet_temperature_K: float, pressure_Pa: float) -> _HeliumPropertyTable:
        key = (round(inlet_temperature_K, 2), round(pressure_Pa, -3))
        if key not in self._prop_cache:
            t_min = max(3.5, inlet_temperature_K - 1.5)
            t_max = max(55.0, inlet_temperature_K + 35.0)
            p_min = max(HELIUM_CRITICAL_PRESSURE_PA * 1.05, pressure_Pa - 3.0e5)
            p_max = pressure_Pa + 0.5e5
            self._prop_cache[key] = _HeliumPropertyTable(t_min, t_max, p_min, p_max)
        return self._prop_cache[key]

    @staticmethod
    def _friction_and_nusselt(Re: np.ndarray, Pr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Darcy friction factor (Petukhov/laminar) and Nusselt number (Gnielinski/laminar)."""
        Re_safe = np.maximum(Re, 1.0)
        f_lam = 64.0 / Re_safe
        Nu_lam = np.full_like(Re_safe, 4.36)

        Re_turb = np.maximum(Re_safe, 3000.0)
        f_turb = (0.790 * np.log(Re_turb) - 1.64) ** (-2.0)
        Nu_turb = (
            (f_turb / 8.0) * (Re_turb - 1000.0) * Pr
            / (1.0 + 12.7 * np.sqrt(f_turb / 8.0) * (np.power(np.maximum(Pr, 1e-6), 2.0 / 3.0) - 1.0))
        )

        # Smooth linear blend over transition 2300 < Re < 3000
        alpha = np.clip((Re_safe - 2300.0) / (3000.0 - 2300.0), 0.0, 1.0)
        f_darcy = (1.0 - alpha) * f_lam + alpha * f_turb
        Nu = (1.0 - alpha) * Nu_lam + alpha * Nu_turb
        return f_darcy, Nu

    def _copper_area_m2(self) -> float:
        cable = self.double_pancake.solenoid.cable
        inner_annulus = np.pi * (cable.jacket_inner_radius ** 2 - cable.helium_radius ** 2)
        stack_height = self.tapes_per_stack * self.tape.thickness + max(self.tapes_per_stack - 1, 0) * cable.stack.gap
        gross_stacks = cable.N_slots * (self.tape.width * stack_height)
        return float(max(inner_annulus - gross_stacks, 1e-6))

    def _build_branch_mesh(
        self,
        ac_loss: DoublePancakeACLossSolution,
        n_cells_per_turn: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build 1D cell grid for one symmetric single-pancake branch (inlet -> outlet).

        Returns `(s_centers_m, ds_m, b_peak_ref_T, q_line_W_m)` where `q_line_W_m`
        has shape `(Nx, Nt)`.
        """
        if n_cells_per_turn < 1:
            raise ValueError("n_cells_per_turn must be at least 1")

        # Identify the two symmetric pancakes by z-coordinate; select the first pancake
        # ordered radially from innermost turn (inlet) to outermost turn (outlet).
        solenoid = self.double_pancake.solenoid
        z_target = self.double_pancake.pancake_z_positions_m[0]
        turn_pos_map = {turn_idx: pos for pos, turn_idx in enumerate(ac_loss.turn_indices)}

        branch_turn_indices = sorted(
            (
                idx
                for idx in ac_loss.turn_indices
                if np.isclose(solenoid.layers[idx].z_center, z_target, rtol=0.0, atol=1e-9)
            ),
            key=lambda idx: solenoid.layers[idx].r_center,
        )
        if not branch_turn_indices:
            raise ValueError("Could not identify single-pancake turns in AC-loss solution")

        # Reference current used to scale ConductorFieldSolution samples
        ref_current = abs(solenoid.layers[branch_turn_indices[0]].current)
        field_scale = self.operating_current_A / max(ref_current, 1e-12)

        # Conservative peak coupled field per turn at rated operating current
        b_peak_by_turn: dict[int, float] = {}
        for sample in self.loss_solver.field.samples:
            b_val = sample.Bmag_T * field_scale
            b_peak_by_turn[sample.turn_index] = max(b_peak_by_turn.get(sample.turn_index, 0.0), b_val)

        ds_list = []
        b_list = []
        q_rows = []
        for turn_idx in branch_turn_indices:
            pos = turn_pos_map[turn_idx]
            L_turn = float(ac_loss.turn_lengths_m[pos])
            b_pk = b_peak_by_turn[turn_idx]
            q_per_m = ac_loss.turn_power_W[pos] / L_turn
            cell_ds = L_turn / n_cells_per_turn
            for _ in range(n_cells_per_turn):
                ds_list.append(cell_ds)
                b_list.append(b_pk)
                q_rows.append(q_per_m)

        ds = np.asarray(ds_list, dtype=float)
        s_edges = np.concatenate(([0.0], np.cumsum(ds)))
        s_centers = 0.5 * (s_edges[:-1] + s_edges[1:])
        b_peak_ref = np.asarray(b_list, dtype=float)
        q_line = np.asarray(q_rows, dtype=float)
        return s_centers, ds, b_peak_ref, q_line

    @staticmethod
    def _solve_coupled_banded(
        Nx: int,
        diag_he: np.ndarray,
        sub_he: np.ndarray,
        g_conv: np.ndarray,
        diag_s: np.ndarray,
        g_cond: np.ndarray,
        rhs_he: np.ndarray,
        rhs_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solve the coupled 1D He-solid implicit step via LAPACK banded LU (bw=2).

        Interleaving unknowns as [T_he_0, T_s_0, T_he_1, T_s_1, ...] gives an
        exact pentadiagonal system with lower/upper bandwidth (2, 2):
          row 2*i   (He): cols {2*i-2, 2*i, 2*i+1}
          row 2*i+1 (S) : cols {2*i-1, 2*i, 2*i+1, 2*i+3}
        """
        n = 2 * Nx
        ab = np.zeros((5, n), dtype=float)
        # Band storage: ab[u + r - c, c] = A[r, c] with u = 2
        # Main diagonal (r == c -> row 2)
        ab[2, 0::2] = diag_he
        ab[2, 1::2] = diag_s
        # Upper-1 (r = c - 1 -> row 1): He(2*i) coupled to S(2*i+1)
        ab[1, 1::2] = -g_conv
        # Lower-1 (r = c + 1 -> row 3): S(2*i+1) coupled to He(2*i)
        ab[3, 0::2] = -g_conv
        if Nx > 1:
            # Upper-2 (r = c - 2 -> row 0): S(2*i+1) coupled to S(2*i+3) -> c = 3, 5, ..., 2*Nx-1
            ab[0, 3::2] = -g_cond
            # Lower-2 (r = c + 2 -> row 4):
            #   He(2*i) coupled to He(2*i-2) -> c = 0, 2, ..., 2*Nx-4
            #   S(2*i+1) coupled to S(2*i-1) -> c = 1, 3, ..., 2*Nx-3
            ab[4, 0 : n - 2 : 2] = -sub_he[1:]
            ab[4, 1 : n - 2 : 2] = -g_cond

        rhs = np.empty(n, dtype=float)
        rhs[0::2] = rhs_he
        rhs[1::2] = rhs_s
        sol = solve_banded((2, 2), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
        return sol[0::2], sol[1::2]

    def simulate_transient(
        self,
        inlet_temperature_K: float,
        pressure_Pa: float,
        total_mass_flow_kg_per_s: float,
        ac_loss: DoublePancakeACLossSolution,
        n_cells_per_turn: int = 8,
        constant_properties: dict[str, float] | None = None,
        disable_axial_conduction: bool = False,
    ) -> CoolingSolution:
        """Run the 1D transient simulation for one symmetric pancake branch at fixed m_dot."""
        if inlet_temperature_K <= 0.0 or pressure_Pa <= 0.0 or total_mass_flow_kg_per_s <= 0.0:
            raise ValueError("Inlet temperature, pressure, and mass flow must be positive")

        cable = self.double_pancake.solenoid.cable
        Dh = cable.helium_channel_diameter
        A_he = cable.A_he
        P_wet = np.pi * Dh
        A_cu = self._copper_area_m2()
        total_tapes = cable.N_slots * self.tapes_per_stack
        mdot_branch = 0.5 * float(total_mass_flow_kg_per_s)

        s_centers, ds, b_peak_ref, q_line = self._build_branch_mesh(ac_loss, n_cells_per_turn)
        Nx = ds.size
        time_s = ac_loss.time_s
        Nt = time_s.size
        branch_length = float(np.sum(ds))
        ds_face = 0.5 * (ds[:-1] + ds[1:]) if Nx > 1 else np.empty(0, dtype=float)

        prop_table = None if constant_properties is not None else self._get_property_table(inlet_temperature_K, pressure_Pa)

        T_he = np.full(Nx, inlet_temperature_K, dtype=float)
        T_s = np.full(Nx, inlet_temperature_K, dtype=float)
        P_cell = np.full(Nx, pressure_Pa, dtype=float)

        T_he_hist = np.empty((Nx, Nt), dtype=float)
        T_s_hist = np.empty((Nx, Nt), dtype=float)
        P_hist = np.empty((Nx, Nt), dtype=float)
        T_he_hist[:, 0] = T_he
        T_s_hist[:, 0] = T_s
        P_hist[:, 0] = P_cell

        if prop_table is not None:
            H_in_exact = float(prop_table.enthalpy(np.array([inlet_temperature_K]), np.array([pressure_Pa]))[0])
            rho_init = prop_table.properties(T_he, P_cell)[0]
            u_he_init = prop_table.internal_energy(T_he, P_cell)
        else:
            H_in_exact = constant_properties["cp_he"] * inlet_temperature_K
            rho_init = np.full(Nx, constant_properties["rho_he"], dtype=float)
            u_he_init = np.full(Nx, constant_properties["cp_he"] * inlet_temperature_K, dtype=float)

        # Energy accounting accumulators (for one branch; multiplied by 2 at end for full DP)
        E_ac_branch = 0.0
        E_adv_discrete_branch = 0.0
        E_adv_enthalpy_branch = 0.0
        E_stored_he_discrete_branch = 0.0
        E_stored_solid_discrete_branch = 0.0

        min_margin = np.inf
        min_margin_idx = 0
        min_margin_time_idx = 0
        min_margin_Ts = inlet_temperature_K
        min_margin_Tcs = self.tape.tc_K
        min_margin_B = 0.0
        tcs_profile_at_min = np.full(Nx, self.tape.tc_K, dtype=float)
        margin_profile_at_min = np.full(Nx, self.tape.tc_K - inlet_temperature_K, dtype=float)

        max_Ts = inlet_temperature_K
        max_Ts_idx = 0
        max_Ts_time_idx = 0
        max_The = inlet_temperature_K
        max_outlet_T = inlet_temperature_K
        max_dP = 0.0
        min_P_out = pressure_Pa
        min_Re = np.inf
        max_Re = 0.0
        min_h = np.inf
        max_h = 0.0

        # Track piecewise-smooth step heat deposition consistently with ac_loss integration
        t_ramp = ac_loss.operating_current_A / ac_loss.ramp_rate_A_per_s
        t_dn_start = t_ramp + ac_loss.hold_duration_s

        for n in range(1, Nt):
            dt_n = float(time_s[n] - time_s[n - 1])
            t_prev = float(time_s[n - 1])
            # On the step immediately following a phase switch (t_prev == t_ramp or t_dn_start),
            # use the new-phase power q_line[:, n] rather than averaging across the discontinuity.
            is_phase_jump = (
                abs(t_prev - t_ramp) < 1e-9
                or abs(t_prev - t_dn_start) < 1e-9
                or abs(t_prev - (t_dn_start + t_ramp)) < 1e-9
            )
            q_step = q_line[:, n] if is_phase_jump else 0.5 * (q_line[:, n - 1] + q_line[:, n])

            I_now = float(ac_loss.current_A[n])
            B_cell = b_peak_ref * (I_now / self.operating_current_A)

            if prop_table is not None:
                rho_he, cp_he, mu_he, k_he, H_he = prop_table.properties(T_he, P_cell)
                # Secant specific heat across upstream face improves enthalpy conservation
                T_up = np.empty(Nx, dtype=float)
                T_up[0] = inlet_temperature_K
                T_up[1:] = T_he[:-1]
                H_up = np.empty(Nx, dtype=float)
                H_up[0] = H_in_exact
                H_up[1:] = H_he[:-1]
                dT_up = T_he - T_up
                cp_adv = np.where(np.abs(dT_up) > 1e-5, (H_he - H_up) / np.where(np.abs(dT_up) > 1e-5, dT_up, 1.0), cp_he)
                cp_adv = np.clip(cp_adv, 0.5 * cp_he, 2.0 * cp_he)
            else:
                rho_he = np.full(Nx, constant_properties["rho_he"], dtype=float)
                cp_he = np.full(Nx, constant_properties["cp_he"], dtype=float)
                cp_adv = cp_he
                mu_he = np.full(Nx, constant_properties["mu_he"], dtype=float)
                k_he = np.full(Nx, constant_properties["k_he"], dtype=float)

            Re = mdot_branch * Dh / (mu_he * A_he)
            Pr = mu_he * cp_he / k_he
            f_darcy, Nu = self._friction_and_nusselt(Re, Pr)
            if constant_properties is not None and "h_conv" in constant_properties:
                h_conv = np.full(Nx, constant_properties["h_conv"], dtype=float)
            else:
                h_conv = Nu * k_he / Dh

            # Quasi-steady Darcy-Weisbach pressure profile along the branch
            dP_cell = f_darcy * (ds / Dh) * (mdot_branch ** 2) / (2.0 * rho_he * (A_he ** 2))
            P_cell = pressure_Pa - np.cumsum(dP_cell)
            total_dP = float(np.sum(dP_cell))
            max_dP = max(max_dP, total_dP)
            min_P_out = min(min_P_out, float(P_cell[-1]))

            min_Re = min(min_Re, float(np.min(Re)))
            max_Re = max(max_Re, float(np.max(Re)))
            min_h = min(min_h, float(np.min(h_conv)))
            max_h = max(max_h, float(np.max(h_conv)))

            # Solid thermal capacity and axial conductivity
            if constant_properties is not None:
                cp_s = np.full(Nx, constant_properties["cp_solid"], dtype=float)
                k_s = np.full(Nx, constant_properties.get("k_solid", 0.0), dtype=float)
            else:
                cp_s = np.asarray(copper_specific_heat(T_s), dtype=float)
                k_s = (
                    np.zeros(Nx, dtype=float)
                    if disable_axial_conduction
                    else np.asarray(copper_thermal_conductivity(T_s, B_cell, rrr=self.copper_rrr), dtype=float)
                )

            C_he = rho_he * cp_he * A_he * ds
            C_s = COPPER_DENSITY_KG_M3 * cp_s * A_cu * ds
            G_conv = h_conv * P_wet * ds
            sub_he = mdot_branch * cp_adv

            if Nx > 1 and not disable_axial_conduction:
                g_cond = 0.5 * (k_s[:-1] + k_s[1:]) * A_cu / ds_face
            else:
                g_cond = np.zeros(max(Nx - 1, 0), dtype=float)

            diag_he = C_he / dt_n + sub_he + G_conv
            diag_s = C_s / dt_n + G_conv
            if Nx > 1:
                diag_s[:-1] = diag_s[:-1] + g_cond
                diag_s[1:] = diag_s[1:] + g_cond

            rhs_he = (C_he / dt_n) * T_he
            rhs_he[0] += sub_he[0] * inlet_temperature_K
            rhs_s = (C_s / dt_n) * T_s + q_step * ds

            T_he_new, T_s_new = self._solve_coupled_banded(
                Nx, diag_he, sub_he, G_conv, diag_s, g_cond, rhs_he, rhs_s
            )

            # Accumulate exact discrete energy balance terms over this step
            E_ac_branch += float(np.sum(q_step * ds)) * dt_n
            T_up_new = np.empty(Nx, dtype=float)
            T_up_new[0] = inlet_temperature_K
            T_up_new[1:] = T_he_new[:-1]
            E_adv_discrete_branch += float(np.sum(sub_he * (T_he_new - T_up_new))) * dt_n
            E_stored_he_discrete_branch += float(np.sum(C_he * (T_he_new - T_he)))
            E_stored_solid_discrete_branch += float(np.sum(C_s * (T_s_new - T_s)))

            # Physical CoolProp outlet enthalpy advection
            if prop_table is not None:
                H_out_new = float(prop_table.enthalpy(np.array([T_he_new[-1]]), np.array([P_cell[-1]]))[0])
            else:
                H_out_new = constant_properties["cp_he"] * float(T_he_new[-1])
            E_adv_enthalpy_branch += mdot_branch * (H_out_new - H_in_exact) * dt_n

            T_he = T_he_new
            T_s = T_s_new
            T_he_hist[:, n] = T_he
            T_s_hist[:, n] = T_s
            P_hist[:, n] = P_cell

            # Track temperature extrema
            cur_max_idx = int(np.argmax(T_s))
            if T_s[cur_max_idx] > max_Ts:
                max_Ts = float(T_s[cur_max_idx])
                max_Ts_idx = cur_max_idx
                max_Ts_time_idx = n
            max_The = max(max_The, float(np.max(T_he)))
            max_outlet_T = max(max_outlet_T, float(T_he[-1]))

            # Evaluate local current-sharing temperature & margin during active current
            if I_now > 1.0:
                t_cs_cells = np.asarray(
                    self.tape.current_sharing_temperature(B_cell, I_now / total_tapes),
                    dtype=float,
                )
                margin_cells = t_cs_cells - T_s
                loc_idx = int(np.argmin(margin_cells))
                if margin_cells[loc_idx] < min_margin:
                    min_margin = float(margin_cells[loc_idx])
                    min_margin_idx = loc_idx
                    min_margin_time_idx = n
                    min_margin_Ts = float(T_s[loc_idx])
                    min_margin_Tcs = float(t_cs_cells[loc_idx])
                    min_margin_B = float(B_cell[loc_idx])
                    tcs_profile_at_min = t_cs_cells.copy()
                    margin_profile_at_min = margin_cells.copy()

        # Double-pancake total energy accounting (2 symmetric branches)
        E_ac_total = 2.0 * E_ac_branch
        E_adv_disc_total = 2.0 * E_adv_discrete_branch
        E_adv_enth_total = 2.0 * E_adv_enthalpy_branch
        E_stored_he_total = 2.0 * E_stored_he_discrete_branch
        E_stored_solid_total = 2.0 * E_stored_solid_discrete_branch

        # Also compare physical internal-energy change for CoolProp enthalpy balance
        if prop_table is not None:
            rho_end = prop_table.properties(T_he, P_cell)[0]
            u_he_end = prop_table.internal_energy(T_he, P_cell)
            E_he_phys_total = 2.0 * float(np.sum((rho_end * u_he_end - rho_init * u_he_init) * A_he * ds))
        else:
            E_he_phys_total = E_stored_he_total

        denom = max(abs(E_ac_total), 1e-12)
        disc_err = abs((E_adv_disc_total + E_stored_he_total + E_stored_solid_total) - E_ac_total) / denom
        enth_err = abs((E_adv_enth_total + E_stored_he_total + E_stored_solid_total) - E_ac_total) / denom

        peak_B = max(sample.Bmag_T for sample in self.loss_solver.field.samples)
        t_cs_peak = float(self.tape.current_sharing_temperature(peak_B, self.operating_current_A / total_tapes))
        supercritical_ok = min_P_out > HELIUM_CRITICAL_PRESSURE_PA
        turbulent_ok = min_Re >= 3000.0
        meets_margin = (min_margin >= self.required_margin_K) and supercritical_ok

        return CoolingSolution(
            inlet_temperature_K=float(inlet_temperature_K),
            pressure_Pa=float(pressure_Pa),
            maximum_mass_flow_kg_per_s=float(total_mass_flow_kg_per_s),
            minimum_mass_flow_kg_per_s=float(total_mass_flow_kg_per_s),
            outlet_temperature_at_max_flow_K=float(max_outlet_T),
            hermes_supported_temperature_limit_K=t_cs_peak,
            target_outlet_temperature_K=t_cs_peak - self.required_margin_K,
            conservative_temperature_margin_at_max_flow_K=float(min_margin),
            heat_load_W=float(ac_loss.average_power_W),
            passes_available_flow_limit=meets_margin,
            operating_mass_flow_kg_per_s=float(total_mass_flow_kg_per_s),
            branch_mass_flow_kg_per_s=float(mdot_branch),
            required_margin_K=float(self.required_margin_K),
            minimum_temperature_margin_K=float(min_margin),
            minimum_margin_position_m=float(s_centers[min_margin_idx]),
            minimum_margin_time_s=float(time_s[min_margin_time_idx]),
            minimum_margin_T_solid_K=float(min_margin_Ts),
            minimum_margin_T_cs_K=float(min_margin_Tcs),
            minimum_margin_field_T=float(min_margin_B),
            max_solid_temperature_K=float(max_Ts),
            max_solid_temp_position_m=float(s_centers[max_Ts_idx]),
            max_solid_temp_time_s=float(time_s[max_Ts_time_idx]),
            max_helium_temperature_K=float(max_The),
            max_outlet_temperature_K=float(max_outlet_T),
            final_outlet_temperature_K=float(T_he[-1]),
            max_pressure_drop_Pa=float(max_dP),
            min_outlet_pressure_Pa=float(min_P_out),
            min_reynolds_number=float(min_Re),
            max_reynolds_number=float(max_Re),
            min_convection_h_W_m2K=float(min_h),
            max_convection_h_W_m2K=float(max_h),
            energy_ac_in_J=float(E_ac_total),
            energy_advected_discrete_J=float(E_adv_disc_total),
            energy_advected_enthalpy_J=float(E_adv_enth_total),
            energy_stored_he_J=float(E_stored_he_total),
            energy_stored_solid_J=float(E_stored_solid_total),
            discrete_energy_balance_rel_error=float(disc_err),
            enthalpy_energy_balance_rel_error=float(enth_err),
            supercritical_pressure_ok=supercritical_ok,
            turbulent_regime_ok=turbulent_ok,
            meets_margin_requirement=meets_margin,
            n_cells_per_turn=int(n_cells_per_turn),
            dt_s=float(ac_loss.dt_s),
            branch_length_m=branch_length,
            s_m=s_centers,
            time_s=time_s,
            T_he_history_K=T_he_hist,
            T_solid_history_K=T_s_hist,
            P_history_Pa=P_hist,
            T_cs_at_min_margin_K=tcs_profile_at_min,
            margin_at_min_margin_K=margin_profile_at_min,
        )

    def compute(
        self,
        inlet_temperature_K: float = 10.0,
        pressure_Pa: float = 10.0e5,
        maximum_mass_flow_kg_per_s: float = 15.0e-3,
        ramp_rate_A_per_s: float = 0.2e3,
        hold_duration_s: float = 5.0,
        post_pulse_duration_s: float = 10.0,
        dt_s: float = 0.5,
        n_cells_per_turn: int = 8,
        flow_tolerance_kg_per_s: float = 5e-5,
        min_search_flow_kg_per_s: float = 0.2e-3,
        ac_loss: DoublePancakeACLossSolution | None = None,
    ) -> tuple[CoolingSolution, DoublePancakeACLossSolution]:
        """Find minimum helium mass flow guaranteeing delta_T_cs >= required_margin_K.

        Evaluates the AC loss waveform (if not precomputed) and uses bisection
        over `[min_search_flow_kg_per_s, maximum_mass_flow_kg_per_s]` to locate
        the minimum total helium flow rate that meets the 5 K temperature-margin
        requirement while remaining supercritical (`P_out > P_crit`).
        """
        if (
            inlet_temperature_K <= 0.0
            or pressure_Pa <= 0.0
            or maximum_mass_flow_kg_per_s <= 0.0
            or ramp_rate_A_per_s <= 0.0
        ):
            raise ValueError("Inlet temperature, pressure, mass flow, and ramp rate must be positive")

        peak_B = max(sample.Bmag_T for sample in self.loss_solver.field.samples)
        total_tapes = self.double_pancake.solenoid.cable.N_slots * self.tapes_per_stack
        t_cs_peak = float(self.tape.current_sharing_temperature(peak_B, self.operating_current_A / total_tapes))
        allowable_peak_T = t_cs_peak - self.required_margin_K

        if ac_loss is None:
            # Evaluate AC loss at a conservative representative temperature between inlet and allowable ceiling
            t_ac_eval = min(max(inlet_temperature_K + 2.0, inlet_temperature_K), max(allowable_peak_T, inlet_temperature_K))
            ac_loss = self.loss_solver.compute(
                operating_current_A=self.operating_current_A,
                ramp_rate_A_per_s=ramp_rate_A_per_s,
                temperature_K=t_ac_eval,
                tapes_per_stack=self.tapes_per_stack,
                hold_duration_s=hold_duration_s,
                post_pulse_duration_s=post_pulse_duration_s,
                dt_s=dt_s,
            )

        # Evaluate at maximum available flow first to check feasibility
        sol_max = self.simulate_transient(
            inlet_temperature_K=inlet_temperature_K,
            pressure_Pa=pressure_Pa,
            total_mass_flow_kg_per_s=maximum_mass_flow_kg_per_s,
            ac_loss=ac_loss,
            n_cells_per_turn=n_cells_per_turn,
        )

        if not sol_max.meets_margin_requirement:
            # Infeasible within the available 15 g/s envelope at this (T_in, P_in)
            return (
                CoolingSolution(
                    **{
                        **sol_max.__dict__,
                        "maximum_mass_flow_kg_per_s": float(maximum_mass_flow_kg_per_s),
                        "minimum_mass_flow_kg_per_s": float(np.inf),
                        "outlet_temperature_at_max_flow_K": float(sol_max.max_outlet_temperature_K),
                        "conservative_temperature_margin_at_max_flow_K": float(sol_max.minimum_temperature_margin_K),
                        "passes_available_flow_limit": False,
                    }
                ),
                ac_loss,
            )

        # Bisection for minimum feasible total mass flow
        low = min(float(min_search_flow_kg_per_s), 0.5 * float(maximum_mass_flow_kg_per_s))
        high = float(maximum_mass_flow_kg_per_s)
        sol_low = self.simulate_transient(
            inlet_temperature_K=inlet_temperature_K,
            pressure_Pa=pressure_Pa,
            total_mass_flow_kg_per_s=low,
            ac_loss=ac_loss,
            n_cells_per_turn=n_cells_per_turn,
        )

        if sol_low.meets_margin_requirement:
            sol_opt = sol_low
            min_flow = low
        else:
            sol_opt = sol_max
            for _ in range(24):
                if (high - low) <= flow_tolerance_kg_per_s:
                    break
                mid = 0.5 * (low + high)
                sol_mid = self.simulate_transient(
                    inlet_temperature_K=inlet_temperature_K,
                    pressure_Pa=pressure_Pa,
                    total_mass_flow_kg_per_s=mid,
                    ac_loss=ac_loss,
                    n_cells_per_turn=n_cells_per_turn,
                )
                if sol_mid.meets_margin_requirement:
                    high = mid
                    sol_opt = sol_mid
                else:
                    low = mid
            min_flow = high

        final_solution = CoolingSolution(
            **{
                **sol_opt.__dict__,
                "maximum_mass_flow_kg_per_s": float(maximum_mass_flow_kg_per_s),
                "minimum_mass_flow_kg_per_s": float(min_flow),
                "outlet_temperature_at_max_flow_K": float(sol_max.max_outlet_temperature_K),
                "conservative_temperature_margin_at_max_flow_K": float(sol_max.minimum_temperature_margin_K),
                "passes_available_flow_limit": min_flow <= maximum_mass_flow_kg_per_s,
            }
        )
        return final_solution, ac_loss
