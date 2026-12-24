"""Material properties for superconducting components."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Hermes data-book lift factors: Ic(B, T) / Ic(77 K, self-field).
# The data are for the conservative minimum Ic and B parallel to c, which
# matches the perpendicular-to-tape-face orientation used in the lab.
HERMES_LIFT_FACTORS = {
    4.2: {0.0: 15.9, 0.5: 11.5, 1.0: 9.3, 2.0: 7.0, 3.0: 5.8, 4.0: 5.0, 5.0: 4.4, 6.0: 4.0, 7.0: 3.7, 8.0: 3.4, 9.0: 3.2, 10.0: 3.0, 12.0: 2.7, 14.0: 2.5, 16.0: 2.3, 18.0: 2.1, 20.0: 2.0},
    20.0: {0.0: 11.7, 0.01: 11.7, 0.03: 11.6, 0.1: 11.3, 0.3: 9.8, 0.5: 7.3, 1.0: 6.1, 2.0: 4.3, 3.0: 3.5, 4.0: 3.0, 5.0: 2.6, 6.0: 2.3, 7.0: 2.1, 8.0: 1.9, 9.0: 1.8, 10.0: 1.7, 12.0: 1.5, 14.0: 1.4, 16.0: 1.3, 18.0: 1.2, 20.0: 1.1},
    30.0: {0.0: 9.1, 0.1: 8.6, 0.3: 7.0, 0.5: 5.8, 1.0: 4.2, 2.0: 2.9, 3.0: 2.4, 4.0: 2.1, 5.0: 1.8, 6.0: 1.7, 7.0: 1.5, 8.0: 1.3},
    40.0: {0.0: 6.8, 0.1: 6.2, 0.3: 4.7, 0.5: 3.9, 1.0: 2.8, 2.0: 2.0, 3.0: 1.6, 4.0: 1.4, 5.0: 1.2, 6.0: 1.1, 7.0: 1.0, 8.0: 0.89},
    50.0: {0.0: 5.0, 0.1: 4.3, 0.3: 3.0, 0.5: 2.5, 1.0: 1.8, 2.0: 1.3, 3.0: 1.0, 4.0: 0.88, 5.0: 0.76, 6.0: 0.68, 7.0: 0.60, 8.0: 0.53},
    60.0: {0.0: 3.3, 0.1: 2.6, 0.3: 1.8, 0.5: 1.4, 1.0: 1.0, 2.0: 0.69, 3.0: 0.54, 4.0: 0.46, 5.0: 0.38, 6.0: 0.33, 7.0: 0.28, 8.0: 0.24},
    70.0: {0.0: 1.9, 0.1: 1.2, 0.3: 0.76, 0.5: 0.58, 1.0: 0.40, 2.0: 0.26, 3.0: 0.19, 4.0: 0.15},
    77.3: {0.0: 1.0, 0.01: 0.91, 0.03: 0.74, 0.1: 0.46, 0.3: 0.27, 0.5: 0.22, 1.0: 0.12},
}

# Continuous, strictly monotonic scaling law fitted to all 101 points of
# HERMES_LIFT_FACTORS (4.2 <= T <= 77.3 K, 0 <= B <= 20 T) with Tc = 92.0 K
# (REBCO/YBCO zero-field critical temperature matching Faraday Factory Hermes
# Conductor Data Book, July 2025, and laboratory measurements):
#
#   L(T, B) = L0 * t^alpha * (1 + B / (B00 * t^alpha))^(-beta),  t = 1 - T / Tc
#
# Because B0(T) = B00 * (1 - T/Tc)^alpha scales with temperature like the
# irreversibility field while keeping only 4 fitted parameters, it reproduces
# Hermes across the full temperature range (RMSE ~4.6% overall, ~3.8% for
# T <= 40 K) and remains strictly decreasing in T for unique T_cs(B, I)
# inversion even above 20 K at 15 T.
HERMES_TC_K = 92.0
HERMES_ANALYTICAL_FIT = {
    "Tc_K": HERMES_TC_K,
    "L0": 17.210012,
    "alpha": 1.544576,
    "beta": 0.651803,
    "B00_T": 0.843432,
}

# Cryogenic normal-metal reference properties (course specification: Cu RRR=100, SS jacket).
COPPER_DEFAULT_RRR = 100.0
COPPER_DENSITY_KG_M3 = 8960.0
LORENZ_NUMBER_W_OHM_K2 = 2.44e-8
STAINLESS_STEEL_DENSITY_KG_M3 = 7950.0
STAINLESS_STEEL_RESISTIVITY_OHM_M = 5.2e-7  # 316LN cryogenic electrical resistivity (~4-50 K)
COPPER_JACKET_CONTACT_H_W_M2K = 1000.0  # Cu former <-> SS jacket thermal contact conductance


def stainless_steel_specific_heat(temperature_K: float | np.ndarray) -> float | np.ndarray:
    """NIST cryogenic austenitic stainless-steel specific heat cp(T) [J/(kg*K)] for 4 <= T <= 300 K."""
    is_scalar = np.ndim(temperature_K) == 0
    T = np.asarray(temperature_K, dtype=float)
    if np.any(T <= 0.0):
        raise ValueError("temperature_K must be positive")
    T_clamped = np.clip(T, 4.0, 300.0)
    lt = np.log10(T_clamped)
    coeffs = (22.0061, -127.5528, 303.647, -381.0098, 274.0328, -112.9212, 24.7593, -2.239153)
    log_cp = np.zeros_like(lt, dtype=float)
    for power, coeff in enumerate(coeffs):
        log_cp = log_cp + coeff * (lt ** power)
    cp = 10.0 ** log_cp
    return float(cp) if is_scalar else cp


def stainless_steel_thermal_conductivity(temperature_K: float | np.ndarray) -> float | np.ndarray:
    """NIST cryogenic austenitic stainless-steel thermal conductivity k(T) [W/(m*K)] for 4 <= T <= 300 K."""
    is_scalar = np.ndim(temperature_K) == 0
    T = np.asarray(temperature_K, dtype=float)
    if np.any(T <= 0.0):
        raise ValueError("temperature_K must be positive")
    T_clamped = np.clip(T, 4.0, 300.0)
    lt = np.log10(T_clamped)
    coeffs = (-1.4087, 1.3982, 0.2543, -0.6260, 0.2334, 0.4256, -0.4658, 0.1650, -0.0199)
    log_k = np.zeros_like(lt, dtype=float)
    for power, coeff in enumerate(coeffs):
        log_k = log_k + coeff * (lt ** power)
    k_ss = 10.0 ** log_k
    return float(k_ss) if is_scalar else k_ss


def copper_specific_heat(temperature_K: float | np.ndarray) -> float | np.ndarray:
    """NIST cryogenic OFHC copper specific heat cp(T) [J/(kg*K)] for 4 <= T <= 300 K."""
    is_scalar = np.ndim(temperature_K) == 0
    T = np.asarray(temperature_K, dtype=float)
    if np.any(T <= 0.0):
        raise ValueError("temperature_K must be positive")
    T_clamped = np.clip(T, 4.0, 300.0)
    lt = np.log10(T_clamped)
    coeffs = (-1.91844, -0.15973, 8.61013, -18.996, 21.9661, -12.7328, 3.54322, -0.3797)
    log_cp = np.zeros_like(lt, dtype=float)
    for power, coeff in enumerate(coeffs):
        log_cp = log_cp + coeff * (lt ** power)
    cp = 10.0 ** log_cp
    return float(cp) if is_scalar else cp


def copper_thermal_conductivity(
    temperature_K: float | np.ndarray,
    field_T: float | np.ndarray = 0.0,
    rrr: float = COPPER_DEFAULT_RRR,
) -> float | np.ndarray:
    """Cryogenic copper thermal conductivity k(T, B) [W/(m*K)] via Wiedemann-Franz."""
    is_scalar = np.ndim(temperature_K) == 0 and np.ndim(field_T) == 0
    T = np.asarray(temperature_K, dtype=float)
    rho = np.asarray(copper_resistivity(temperature_K, field_T, rrr=rrr), dtype=float)
    k_cu = LORENZ_NUMBER_W_OHM_K2 * T / np.maximum(rho, 1e-30)
    return float(k_cu) if is_scalar else k_cu


def copper_resistivity(
    temperature_K: float | np.ndarray,
    field_T: float | np.ndarray = 0.0,
    rrr: float = COPPER_DEFAULT_RRR,
) -> float | np.ndarray:
    """NIST cryogenic copper electrical resistivity [Ohm*m] with Kohler magnetoresistance.

    Uses the Matula/NIST zero-field correlation (Simon, Drexler, Reed) combined
    with the Fickett/NIST Kohler magnetoresistance polynomial for OFHC copper.
    """
    is_scalar = np.ndim(temperature_K) == 0 and np.ndim(field_T) == 0
    T = np.asarray(temperature_K, dtype=float)
    B = np.abs(np.asarray(field_T, dtype=float))
    if np.any(T <= 0.0):
        raise ValueError("temperature_K must be positive")
    if rrr <= 0.0:
        raise ValueError("rrr must be positive")

    T_b, B_b = np.broadcast_arrays(T, B)
    rho_273 = 1.545e-8  # Ohm*m at 273 K
    rho_0 = rho_273 / float(rrr)

    # Intrinsic phonon term + Matthiessen deviation (NIST cryogenic copper fit)
    c1, c2, c3, c4, c5, c6, c7 = 1.171e-17, 4.49, 3.841e10, 1.14, 50.0, 6.428, 0.4531
    rho_i = (c1 * (T_b ** c2)) / (
        1.0 + c1 * c3 * (T_b ** (c2 - c4)) * np.exp(-((c5 / T_b) ** c6))
    )
    rho_i0 = c7 * (rho_i * rho_0) / np.maximum(rho_i + rho_0, 1e-30)
    rho_b0 = rho_0 + rho_i + rho_i0

    # Kohler magnetoresistance
    kohler_x = B_b * (rho_273 / rho_b0)
    mr = np.zeros_like(kohler_x, dtype=float)
    pos = kohler_x > 1e-6
    if np.any(pos):
        lx = np.log10(kohler_x[pos])
        mr[pos] = 10.0 ** (
            -2.662
            + 0.3168 * lx
            + 0.6229 * (lx ** 2)
            - 0.1839 * (lx ** 3)
            + 0.01827 * (lx ** 4)
        )
    rho = rho_b0 * (1.0 + mr)
    return float(rho) if is_scalar else rho


def fit_hermes_scaling_law(tc_K: float = HERMES_TC_K) -> dict[str, float]:
    """Refit the 4-parameter analytical lift-factor law on HERMES_LIFT_FACTORS."""
    from scipy.optimize import least_squares

    points = np.array(
        [
            (temperature, field, lift_factor)
            for temperature, table in sorted(HERMES_LIFT_FACTORS.items())
            for field, lift_factor in sorted(table.items())
        ],
        dtype=float,
    )
    T_data, B_data, L_data = points[:, 0], points[:, 1], points[:, 2]
    t_data = np.maximum(1.0 - T_data / tc_K, 0.0)

    def residuals(params: np.ndarray) -> np.ndarray:
        L0, alpha, beta, B00 = params
        t_pow = t_data ** alpha
        pred = L0 * t_pow * (1.0 + B_data / (B00 * t_pow)) ** (-beta)
        return (pred - L_data) / L_data

    result = least_squares(
        residuals,
        x0=[17.0, 1.5, 0.65, 0.85],
        bounds=([1.0, 0.1, 0.1, 1e-3], [50.0, 6.0, 4.0, 50.0]),
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
    )
    L0, alpha, beta, B00 = [float(val) for val in result.x]
    return {
        "Tc_K": float(tc_K),
        "L0": L0,
        "alpha": alpha,
        "beta": beta,
        "B00_T": B00,
    }


@dataclass
class HTSTape:
    """High-temperature superconducting tape properties."""
    width: float  # m
    thickness: float  # m
    t_rebco: float  # m, REBCO layer thickness
    t_copper: float  # m, copper stabilizer thickness
    t_substrate: float  # m, substrate thickness
    hermes_ic77_sf: float = 120.0  # A, conservative 4 mm tape lower bound
    hermes_data_source: str = "Faraday Factory Hermes data book, July 2025"
    tc_K: float = HERMES_TC_K  # K, YBCO critical temperature at B = 0
    ic_model: str = "analytical"  # "analytical" or "hermes_table"
    fit_L0: float = HERMES_ANALYTICAL_FIT["L0"]
    fit_alpha: float = HERMES_ANALYTICAL_FIT["alpha"]
    fit_beta: float = HERMES_ANALYTICAL_FIT["beta"]
    fit_B00_T: float = HERMES_ANALYTICAL_FIT["B00_T"]

    @property
    def A_sc(self) -> float:
        """Superconducting cross-sectional area."""
        return self.width * self.t_rebco

    @property
    def A_total(self) -> float:
        """Total tape cross-sectional area."""
        return self.width * self.thickness

    @property
    def width_ratio(self) -> float:
        """Ratio of this tape width to the 4 mm reference width used in the lab measurements."""
        return self.width / 4e-3

    @property
    def ic_scale_A(self) -> float:
        """Reference critical current at 77 K, self-field for this tape width."""
        return self.hermes_ic77_sf * self.width_ratio

    def hermes_lift_factor(self, temperature: float, field: float) -> float:
        """Return the Hermes table lift factor by linear interpolation."""
        if temperature < 4.2 or temperature > 77.3:
            raise ValueError("Hermes lift factors are defined for 4.2 <= T <= 77.3 K")
        if field < 0.0:
            raise ValueError("field must be non-negative")

        temperatures = np.array(sorted(HERMES_LIFT_FACTORS), dtype=float)
        temperature = float(temperature)
        lower_t = temperatures[temperatures <= temperature].max(initial=temperatures[0])
        upper_t = temperatures[temperatures >= temperature].min(initial=temperatures[-1])

        def field_factor(table: dict[float, float]) -> float:
            fields = np.array(sorted(table), dtype=float)
            values = np.array([table[value] for value in fields], dtype=float)
            if field > fields[-1]:
                raise ValueError(
                    f"Hermes lift-factor data at {temperature:.1f} K only extend "
                    f"to {fields[-1]:g} T"
                )
            return float(np.interp(field, fields, values))

        lower_value = field_factor(HERMES_LIFT_FACTORS[float(lower_t)])
        upper_value = field_factor(HERMES_LIFT_FACTORS[float(upper_t)])
        if lower_t == upper_t:
            return lower_value
        return float(np.interp(temperature, [lower_t, upper_t], [lower_value, upper_value]))

    def kim_scale_field_T(self, temperature: float | np.ndarray) -> float | np.ndarray:
        """Characteristic field scale B0(T) [T] in Ic(T, B) = Ic0(T) * (1 + B / B0(T))^(-beta)."""
        is_scalar = np.ndim(temperature) == 0
        T = np.asarray(temperature, dtype=float)
        if np.any(T < 0.0):
            raise ValueError("temperature must be non-negative")
        t = np.maximum(1.0 - T / self.tc_K, 1e-9)
        b0 = self.fit_B00_T * (t ** self.fit_alpha)
        return float(b0) if is_scalar else b0

    def analytical_lift_factor(
        self,
        temperature: float | np.ndarray,
        field: float | np.ndarray,
    ) -> float | np.ndarray:
        """Continuous analytical lift factor L(T, B) valid for T >= 0 K and B >= 0 T."""
        is_scalar = np.ndim(temperature) == 0 and np.ndim(field) == 0
        T = np.asarray(temperature, dtype=float)
        B = np.asarray(field, dtype=float)
        if np.any(T < 0.0):
            raise ValueError("temperature must be non-negative")
        if np.any(B < 0.0):
            raise ValueError("field must be non-negative")

        T_b, B_b = np.broadcast_arrays(T, B)
        t = np.maximum(1.0 - T_b / self.tc_K, 0.0)
        lift = np.zeros_like(t, dtype=float)
        active = t > 0.0
        if np.any(active):
            x = t[active] ** self.fit_alpha
            lift[active] = (
                self.fit_L0
                * x
                * (1.0 + B_b[active] / (self.fit_B00_T * x)) ** (-self.fit_beta)
            )
        return float(lift) if is_scalar else lift

    def critical_current(
        self,
        temperature: float | np.ndarray,
        field: float | np.ndarray,
        model: str | None = None,
    ) -> float | np.ndarray:
        """Return tape critical current Ic(T, B) in amperes.

        Uses the continuous analytical law by default (`ic_model="analytical"`),
        or the original Hermes lookup table when `model="hermes_table"`.
        """
        selected_model = self.ic_model if model is None else model
        if selected_model == "analytical":
            return self.ic_scale_A * self.analytical_lift_factor(temperature, field)
        if selected_model == "hermes_table":
            return self.ic_scale_A * self.hermes_lift_factor(float(temperature), float(field))
        raise ValueError(f"Unknown ic_model '{selected_model}'; expected 'analytical' or 'hermes_table'")

    def current_sharing_temperature(
        self,
        field: float | np.ndarray,
        current: float | np.ndarray,
    ) -> float | np.ndarray:
        """Invert the analytical Ic(T, B) law to obtain T_cs(B, I) in kelvin.

        Solves Ic(T_cs, B) = |I| for a single tape. Returns Tc when I = 0 and
        0.0 K when |I| >= Ic(0 K, B).
        """
        is_scalar = np.ndim(field) == 0 and np.ndim(current) == 0
        B = np.asarray(field, dtype=float)
        I = np.abs(np.asarray(current, dtype=float))
        if np.any(B < 0.0):
            raise ValueError("field must be non-negative")

        B_b, I_b = np.broadcast_arrays(B, I)
        ic_zero_T = self.critical_current(np.zeros_like(B_b), B_b, model="analytical")
        t_cs = np.zeros_like(B_b, dtype=float)

        zero_current = I_b <= 0.0
        t_cs[zero_current] = self.tc_K

        interior = (I_b > 0.0) & (I_b < ic_zero_T)
        if np.any(interior):
            B_in = B_b[interior]
            L_target = I_b[interior] / self.ic_scale_A
            y = np.log(L_target / self.fit_L0)
            b_ratio = B_in / self.fit_B00_T
            beta = self.fit_beta

            # Exact solution at B = 0: x = L_target / L0 -> u = log(x) = y.
            # For B > 0, solve h(u) = (1 + beta) * u - beta * log(e^u + b_ratio) - y = 0.
            # Its derivative h'(u) lies strictly in [1, 1 + beta], so Newton's method
            # converges quadratically to machine precision in ~6 iterations.
            u = np.where(
                b_ratio > 0.0,
                np.minimum(0.0, (y + beta * np.log(np.maximum(b_ratio, 1e-300))) / (1.0 + beta)),
                y,
            )
            for _ in range(12):
                exp_u = np.exp(u)
                denom = exp_u + b_ratio
                h = (1.0 + beta) * u - beta * np.log(denom) - y
                dh = 1.0 + beta * (b_ratio / denom)
                step = h / dh
                u = u - step
                if np.max(np.abs(step)) < 1e-13:
                    break

            x = np.clip(np.exp(u), 0.0, 1.0)
            t_cs[interior] = self.tc_K * (1.0 - x ** (1.0 / self.fit_alpha))

        return float(t_cs) if is_scalar else t_cs

    def temperature_margin(
        self,
        temperature: float | np.ndarray,
        field: float | np.ndarray,
        current: float | np.ndarray,
    ) -> float | np.ndarray:
        """Return the local temperature margin delta_T_cs = T_cs(B, I) - T in kelvin."""
        t_cs = self.current_sharing_temperature(field, current)
        margin = np.asarray(t_cs, dtype=float) - np.asarray(temperature, dtype=float)
        if np.ndim(temperature) == 0 and np.ndim(field) == 0 and np.ndim(current) == 0:
            return float(margin)
        return margin

    def __repr__(self) -> str:
        return (f"HTSTape(w={self.width*1e3:.2f} mm, "
                f"t={self.thickness*1e3:.2f} mm, model={self.ic_model})")


def verify_analytical_fit(tape: HTSTape | None = None) -> None:
    """Print a verification report comparing the analytical law to Hermes data."""
    if tape is None:
        tape = HTSTape(
            width=4e-3,
            thickness=0.1e-3,
            t_rebco=2.5e-6,
            t_copper=10e-6,
            t_substrate=40e-6,
            hermes_ic77_sf=120.0,
        )

    print("=" * 78)
    print("ANALYTICAL Ic(T, B) SCALING LAW — HERMES FIT VERIFICATION")
    print("=" * 78)
    print("Formula: L(T, B) = L0 * t^alpha * (1 + B / (B00 * t^alpha))^(-beta),  t = 1 - T/Tc")
    print(
        f"Params : Tc={tape.tc_K:.1f} K, L0={tape.fit_L0:.6f}, "
        f"alpha={tape.fit_alpha:.6f}, beta={tape.fit_beta:.6f}, B00={tape.fit_B00_T:.6f} T"
    )
    print(f"Tape   : width={tape.width*1e3:.1f} mm, Ic(77 K, sf)={tape.ic_scale_A:.1f} A")

    all_errors = []
    op_errors = []
    print("\nPer-temperature summary vs HERMES_LIFT_FACTORS:")
    print(f"{'T [K]':>7} {'Pts':>4} {'RMSE [%]':>10} {'Min err [%]':>13} {'Max err [%]':>13}")
    for temperature, table in sorted(HERMES_LIFT_FACTORS.items()):
        t_errs = []
        for field, hermes_lf in sorted(table.items()):
            pred_lf = float(tape.analytical_lift_factor(temperature, field))
            err_pct = 100.0 * (pred_lf - hermes_lf) / hermes_lf
            t_errs.append(err_pct)
            all_errors.append(err_pct)
            if temperature <= 40.0:
                op_errors.append(err_pct)
        t_arr = np.asarray(t_errs)
        print(
            f"{temperature:7.1f} {t_arr.size:4d} {np.sqrt(np.mean(t_arr**2)):10.2f} "
            f"{t_arr.min():+13.2f} {t_arr.max():+13.2f}"
        )

    all_arr = np.asarray(all_errors)
    op_arr = np.asarray(op_errors)
    print("-" * 78)
    print(
        f"Global ({all_arr.size} pts, 4.2-77.3 K): "
        f"RMSE = {np.sqrt(np.mean(all_arr**2)):.2f}%, max |err| = {np.max(np.abs(all_arr)):.2f}%"
    )
    print(
        f"Operating region (T <= 40 K, {op_arr.size} pts): "
        f"RMSE = {np.sqrt(np.mean(op_arr**2)):.2f}%, max |err| = {np.max(np.abs(op_arr)):.2f}%"
    )

    print("\nDetailed comparison at representative Hermes points:")
    print(
        f"{'T [K]':>6} {'B [T]':>6} {'L_Hermes':>10} {'L_model':>10} "
        f"{'Ic_Hermes [A]':>14} {'Ic_model [A]':>13} {'Err [%]':>9}"
    )
    sample_fields = (0.0, 0.5, 1.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0)
    for temperature, table in sorted(HERMES_LIFT_FACTORS.items()):
        for field in sample_fields:
            if field in table:
                lf_h = table[field]
                lf_m = float(tape.analytical_lift_factor(temperature, field))
                ic_h = tape.critical_current(temperature, field, model="hermes_table")
                ic_m = float(tape.critical_current(temperature, field, model="analytical"))
                err = 100.0 * (lf_m - lf_h) / lf_h
                print(
                    f"{temperature:6.1f} {field:6.2f} {lf_h:10.3f} {lf_m:10.3f} "
                    f"{ic_h:14.2f} {ic_m:13.2f} {err:+9.2f}"
                )

    print("\nContinuous evaluation at B = 15 T (including T > 20 K) & T_cs inversion check:")
    print(f"{'T [K]':>6} {'L(T,15T)':>10} {'Ic_tape [A]':>13} {'T_cs(15T,Ic) [K]':>18} {'|T_cs - T| [K]':>16}")
    max_inv_err = 0.0
    for temperature in (4.2, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0):
        lf_m = float(tape.analytical_lift_factor(temperature, 15.0))
        ic_m = float(tape.critical_current(temperature, 15.0))
        t_cs = float(tape.current_sharing_temperature(15.0, ic_m))
        inv_err = abs(t_cs - temperature)
        max_inv_err = max(max_inv_err, inv_err)
        print(f"{temperature:6.1f} {lf_m:10.4f} {ic_m:13.2f} {t_cs:18.10f} {inv_err:16.3e}")

    assert max_inv_err < 1e-10, f"T_cs inversion residual too large: {max_inv_err}"
    print(f"\nRound-trip T_cs inversion check: PASS (max error = {max_inv_err:.3e} K)")
    print("=" * 78)


if __name__ == "__main__":
    verify_analytical_fit()