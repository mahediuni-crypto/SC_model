"""Quantitative analysis and clean separate plots for the laboratory REBCO tests.

Reads the six experimental CSV files in `../Lab_Data/` and saves four separate,
easy-to-read figures inside `Elaborazione_Lab/`:
  1. `lab_rt_ohmic.png`     : Cool-down R(T) curve + room-temperature ohmic inset
  2. `lab_iv_linear.png`    : Linear background-subtracted I-V curves at 76.9 K
  3. `lab_iv_loglog.png`    : Log-log I-V curves with dual power-law fits (N1, N2)
  4. `lab_ic_n_summary.png` : Field-induced reduction of Ic and N1 / N2
"""

from __future__ import annotations

import csv
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker


VC_CRITERION_V = 1.0e-6  # 1 uV/cm across ~1 cm micro-bridge


def load_lab_csv(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Time, Current, Voltage, and Temperature columns from a Lab_Data CSV."""
    rows: list[tuple[float, float, float, float]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append((
                float(row["Time (s)"]),
                float(row["Current (A)"]),
                float(row["Voltage (V)"]),
                float(row["Temperature (K)"]),
            ))
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def analyze_iv_dataset(
    path: str,
    bg_i_max: float,
    fit1_v_bounds: tuple[float, float] = (5.0e-8, 3.5e-6),
    fit2_v_min: float = 1.0e-5,
) -> dict:
    """Compute settled plateaus, background voltage, and dual power-law fits."""
    _, I, V, T = load_lab_csv(path)
    unique_I = np.unique(I)

    # Average the second half of each plateau to remove power-supply step transients.
    V_tail = np.empty_like(unique_I)
    V_std = np.empty_like(unique_I)
    for idx, cur in enumerate(unique_I):
        vals = V[I == cur]
        tail = vals[len(vals) // 2 :] if len(vals) >= 4 else vals
        V_tail[idx] = float(np.mean(tail))
        V_std[idx] = float(np.std(tail))

    bg_mask = unique_I <= bg_i_max + 1e-9
    V_bg = float(np.mean(V_tail[bg_mask]))
    V_bg_std = float(np.std(V_tail[bg_mask]))
    V_sub = V_tail - V_bg

    # Fit 1: initial superconducting transition around Vc = 1 uV
    m1 = (V_sub >= fit1_v_bounds[0]) & (V_sub <= fit1_v_bounds[1])
    n1, b1 = np.polyfit(np.log(unique_I[m1]), np.log(V_sub[m1]), 1)
    ic1 = float(np.exp((np.log(VC_CRITERION_V) - b1) / n1))
    r2_1 = float(np.corrcoef(np.log(unique_I[m1]), np.log(V_sub[m1]))[0, 1] ** 2)

    # Fit 2: higher-current copper-shunting regime
    m2 = V_sub >= fit2_v_min
    n2, b2 = np.polyfit(np.log(unique_I[m2]), np.log(V_sub[m2]), 1)
    r2_2 = float(np.corrcoef(np.log(unique_I[m2]), np.log(V_sub[m2]))[0, 1] ** 2)

    # Direct log-linear crossing at V_sub = Vc
    cross = int(np.where(V_sub >= VC_CRITERION_V)[0][0])
    ic_interp = float(
        np.exp(
            np.interp(
                np.log(VC_CRITERION_V),
                [np.log(V_sub[cross - 1]), np.log(V_sub[cross])],
                [np.log(unique_I[cross - 1]), np.log(unique_I[cross])],
            )
        )
    )

    return {
        "I": unique_I,
        "V_tail": V_tail,
        "V_std": V_std,
        "V_bg": V_bg,
        "V_bg_std": V_bg_std,
        "V_sub": V_sub,
        "T_med": float(np.median(T)),
        "m1": m1,
        "n1": float(n1),
        "b1": float(b1),
        "ic_fit": ic1,
        "ic_interp": ic_interp,
        "r2_1": r2_1,
        "m2": m2,
        "n2": float(n2),
        "b2": float(b2),
        "r2_2": r2_2,
    }


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    lab_dir = os.path.normpath(os.path.join(out_dir, "..", "Lab_Data"))

    # 1. Ambient resistive test
    _, I_amb, V_amb, T_amb = load_lab_csv(os.path.join(lab_dir, "prova_resistiva_T_amb.csv"))
    uI_amb = np.unique(I_amb)
    V_amb_tail = np.array([V_amb[I_amb == c][2:].mean() for c in uI_amb])
    R_amb_slope, V_amb_off = np.polyfit(uI_amb, V_amb_tail, 1)
    r2_amb = float(np.corrcoef(uI_amb, V_amb_tail)[0, 1] ** 2)

    # 2. Cool-down R(T)
    _, I_rt, V_rt, T_rt = load_lab_csv(os.path.join(lab_dir, "prova_temperatura.csv"))
    R_rt_mOhm = (V_rt / I_rt) * 1.0e3

    # 3. Four I-V sweeps at LN2 temperature
    iv_sf_fine = analyze_iv_dataset(
        os.path.join(lab_dir, "prova_T_cooling_0.1_s.csv"),
        bg_i_max=1.60,
        fit1_v_bounds=(5.0e-8, 3.5e-6),
        fit2_v_min=1.0e-5,
    )
    iv_sf_coarse = analyze_iv_dataset(
        os.path.join(lab_dir, "prova_T_cooling.csv"),
        bg_i_max=1.20,
        fit1_v_bounds=(5.0e-7, 1.0e-5),
        fit2_v_min=1.5e-5,
    )
    iv_m2 = analyze_iv_dataset(
        os.path.join(lab_dir, "prova_T_cooling_magnet_2.csv"),
        bg_i_max=0.90,
        fit1_v_bounds=(5.0e-8, 3.5e-6),
        fit2_v_min=1.0e-5,
    )
    iv_m4 = analyze_iv_dataset(
        os.path.join(lab_dir, "prova_T_cooling_magnet_4.csv"),
        bg_i_max=0.40,
        fit1_v_bounds=(5.0e-8, 3.5e-6),
        fit2_v_min=2.0e-5,
    )

    print("LABORATORY REBCO MICRO-BRIDGE CHARACTERIZATION SUMMARY")
    print(f"  Ambient (T={T_amb.mean():.2f} K): R_slope={R_amb_slope*1e3:.3f} mOhm, offset={V_amb_off*1e3:.3f} mV, R^2={r2_amb:.6f}")
    print(f"  Cool-down R(T): R(287.6 K)={R_rt_mOhm[0]:.2f} mOhm -> R(100 K)={np.median(R_rt_mOhm[(T_rt>=99.5)&(T_rt<=100.5)]):.2f} mOhm -> R_sc={R_rt_mOhm[-1]*1e3:.2f} uOhm")
    for tag, res in [
        ("Self-field (0.1 A)", iv_sf_fine),
        ("Self-field (0.2 A)", iv_sf_coarse),
        ("2 magnets (0.1 A) ", iv_m2),
        ("4 magnets (0.1 A) ", iv_m4),
    ]:
        print(
            f"  {tag}: V_bg={res['V_bg']*1e6:.3f} uV | Ic={res['ic_fit']:.3f} A "
            f"(interp {res['ic_interp']:.3f} A) | N1={res['n1']:.2f} (R2={res['r2_1']:.4f}) | "
            f"N2={res['n2']:.2f} (R2={res['r2_2']:.4f})"
        )

    # Shared large, clean typography for standalone figures
    plt.rcParams.update({
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "legend.fontsize": 9.8,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    c_sf = "#003366"      # PoliTO blue
    c_m2 = "#C84B31"      # Warm terracotta
    c_m4 = "#2A8C6E"      # Teal green
    c_gray = "#555D66"

    # =========================================================================
    # FIGURE 1: Cool-Down R(T) + Room-Temperature Ohmic Inset
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=240)
    ax.plot(T_rt, R_rt_mOhm, color=c_sf, lw=2.2, label=r"Cool-down ($I = 0.1$ A)")
    ax.set_xlabel("Sensor temperature $T$ [K]")
    ax.set_ylabel(r"Apparent bridge resistance $R = V/I$ [m$\Omega$]")
    ax.set_title(r"Cool-Down $R(T)$ Transition and Ambient Ohmic Check")
    ax.set_xlim(68, 295)
    ax.set_ylim(-2.5, 52)
    ax.annotate(
        "Cu-dominated normal branch\n(47.5 $\\rightarrow$ 16.9 m$\\Omega$ at 100 K)",
        xy=(175, 27.0), xytext=(105, 38.5),
        fontsize=9.6, color=c_sf,
        arrowprops=dict(arrowstyle="->", color=c_sf, lw=1.1),
    )
    ax.annotate(
        "SC transition ($>3.5$ decades drop;\nLN$_2$ sensor lag at 76.8 K)",
        xy=(77.0, 7.0), xytext=(96, 3.0),
        fontsize=9.4, color=c_m2,
        arrowprops=dict(arrowstyle="->", color=c_m2, lw=1.1),
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)

    ax_in = ax.inset_axes([0.55, 0.16, 0.41, 0.37])
    I_line = np.linspace(0.08, 0.52, 50)
    ax_in.plot(I_line, (R_amb_slope * I_line + V_amb_off) * 1e3, color=c_m2, lw=1.5, ls="--")
    ax_in.plot(uI_amb, V_amb_tail * 1e3, "o", color=c_sf, ms=5.0)
    ax_in.set_title(f"286.2 K ohmic ($R={R_amb_slope*1e3:.1f}$ m$\\Omega$)", fontsize=9.0, fontweight="bold", pad=3)
    ax_in.set_xlabel("$I$ [A]", fontsize=9.0, labelpad=1)
    ax_in.set_ylabel("$V$ [mV]", fontsize=9.0, labelpad=1)
    ax_in.tick_params(labelsize=8.5)
    ax_in.grid(True, alpha=0.25, ls="--")

    fig.tight_layout()
    p1 = os.path.join(out_dir, "lab_rt_ohmic.png")
    fig.savefig(p1, dpi=240)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Linear I-V Curves at 76.9 K
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=240)
    ax.plot(iv_sf_fine["I"], iv_sf_fine["V_sub"] * 1e6, "o-", color=c_sf, ms=5.0, lw=2.0,
            label=f"Self-field ($\\Delta I=0.1$ A, $I_c={iv_sf_fine['ic_fit']:.2f}$ A)")
    ax.plot(iv_sf_coarse["I"], iv_sf_coarse["V_sub"] * 1e6, "s", color=c_sf, mfc="white", ms=6.0, mew=1.4,
            label=f"Self-field repeat ($\\Delta I=0.2$ A, $I_c={iv_sf_coarse['ic_fit']:.2f}$ A)")
    ax.plot(iv_m2["I"], iv_m2["V_sub"] * 1e6, "^-", color=c_m2, ms=5.2, lw=2.0,
            label=f"2 permanent magnets ($I_c={iv_m2['ic_fit']:.2f}$ A)")
    ax.plot(iv_m4["I"], iv_m4["V_sub"] * 1e6, "d-", color=c_m4, ms=5.2, lw=2.0,
            label=f"4 permanent magnets ($I_c={iv_m4['ic_fit']:.2f}$ A)")
    ax.axhline(1.0, color=c_gray, lw=1.2, ls=":", label=r"Criterion $V_c = 1.0\;\mu$V")
    ax.set_xlabel("Transport current $I$ [A]")
    ax.set_ylabel(r"Background-subtracted voltage $V - V_{\mathrm{bg}}$ [$\mu$V]")
    ax.set_title(r"Linear $I$–$V$ Curves at $T \approx 76.9$ K (Magnetic-Field Shift)")
    ax.set_xlim(0.0, 3.15)
    ax.set_ylim(-4, 105)
    ax.annotate(
        "4 magnets reaches\n389 $\\mu$V at 2.0 A",
        xy=(1.36, 101.0), xytext=(1.92, 92.0),
        fontsize=9.6, color=c_m4, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=c_m4, lw=1.1),
    )
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.8)

    fig.tight_layout()
    p2 = os.path.join(out_dir, "lab_iv_linear.png")
    fig.savefig(p2, dpi=240)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Log-Log I-V Transition & Dual Power-Law Fits
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=240)
    for res, col, mk, lbl in [
        (iv_sf_fine, c_sf, "o", "Self-field"),
        (iv_m2, c_m2, "^", "2 magnets"),
        (iv_m4, c_m4, "d", "4 magnets"),
    ]:
        pos = res["V_sub"] > 3.0e-8
        ax.loglog(res["I"][pos], res["V_sub"][pos] * 1e6, mk, color=col, ms=5.5, label=f"{lbl} data")

        I_f1 = np.geomspace(res["I"][res["m1"]].min() * 0.94, res["I"][res["m1"]].max() * 1.12, 40)
        V_f1 = np.exp(res["b1"]) * I_f1 ** res["n1"]
        ax.loglog(I_f1, V_f1 * 1e6, "-", color=col, lw=1.8)

        I_f2 = np.geomspace(res["I"][res["m2"]].min() * 0.92, res["I"][res["m2"]].max() * 1.03, 40)
        V_f2 = np.exp(res["b2"]) * I_f2 ** res["n2"]
        ax.loglog(I_f2, V_f2 * 1e6, "--", color=col, lw=1.6, alpha=0.88)

    ax.axhline(1.0, color="#222222", lw=1.2, ls=":", zorder=1)
    ax.text(0.415, 1.38, r"$V_c = 1.0\;\mu\mathrm{V}$ ($1\;\mu\mathrm{V/cm}$)",
            fontsize=9.4, color="#222222", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.88))

    ax.annotate(f"$N_1={iv_sf_fine['n1']:.1f}$", xy=(1.96, 2.1), xytext=(1.36, 2.0),
                fontsize=9.6, color=c_sf, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=c_sf, lw=1.0))
    ax.annotate(f"$N_2={iv_sf_fine['n2']:.1f}$", xy=(2.62, 36.0), xytext=(2.10, 175.0),
                fontsize=9.6, color=c_sf,
                arrowprops=dict(arrowstyle="->", color=c_sf, lw=1.0))
    ax.annotate(f"$N_1={iv_m2['n1']:.1f}$", xy=(1.17, 0.85), xytext=(0.74, 0.22),
                fontsize=9.6, color=c_m2, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=c_m2, lw=1.0))
    ax.annotate(f"$N_1={iv_m4['n1']:.1f}$", xy=(0.61, 0.52), xytext=(0.42, 0.14),
                fontsize=9.6, color=c_m4, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=c_m4, lw=1.0))

    ax.plot([], [], "-", color="#444444", lw=1.8, label="Fit 1: initial SC transition ($N_1$)")
    ax.plot([], [], "--", color="#444444", lw=1.6, label="Fit 2: Cu-shunt regime ($N_2$)")
    ax.set_xlabel("Transport current $I$ [A]")
    ax.set_ylabel(r"$V - V_{\mathrm{bg}}$ [$\mu$V]")
    ax.set_title(r"Log–Log $I$–$V$ Curves and Dual Power-Law Fits")
    ax.set_xlim(0.40, 3.35)
    ax.set_ylim(0.04, 650)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=8.8)

    fig.tight_layout()
    p3 = os.path.join(out_dir, "lab_iv_loglog.png")
    fig.savefig(p3, dpi=240)
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Field-Induced Degradation of Ic and N-Value
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=240)
    labels = ["Self-field\n(no magnets)", "2 permanent\nmagnets", "4 permanent\nmagnets"]
    x = np.arange(len(labels))
    ic_vals = [iv_sf_fine["ic_fit"], iv_m2["ic_fit"], iv_m4["ic_fit"]]
    n1_vals = [iv_sf_fine["n1"], iv_m2["n1"], iv_m4["n1"]]
    n2_vals = [iv_sf_fine["n2"], iv_m2["n2"], iv_m4["n2"]]

    bars = ax.bar(x - 0.18, ic_vals, width=0.34, color=c_sf, alpha=0.88, label=r"$I_c$ at $1\;\mu$V [A]")
    for b, val in zip(bars, ic_vals):
        pct = 100.0 * (val / ic_vals[0] - 1.0)
        tag = f"{val:.2f} A" if pct == 0 else f"{val:.2f} A\n({pct:+.0f}%)"
        ax.text(b.get_x() + b.get_width() / 2.0, val + 0.05, tag, ha="center", va="bottom",
                fontsize=9.6, fontweight="bold", color=c_sf)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.55, 2.58)
    ax.set_ylabel(r"Bridge critical current $I_c$ [A]", color=c_sf)
    ax.tick_params(axis="y", labelcolor=c_sf)
    ax.set_ylim(0, 2.48)
    ax.set_title(r"Field-Induced Reduction of $I_c$ and Power-Law Exponents")

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(x + 0.18, n1_vals, "o-", color=c_m2, lw=2.1, ms=7.2, label=r"Initial exponent $N_1$")
    ax2.plot(x + 0.18, n2_vals, "s--", color=c_m4, lw=1.8, ms=6.5, label=r"High-$V$ exponent $N_2$")
    for idx_pt, (xi, n1v, n2v) in enumerate(zip(x + 0.18, n1_vals, n2_vals)):
        dx = 0.08 if idx_pt == 1 else 0.0
        ax2.text(xi + dx, n1v + 1.0, f"{n1v:.1f}", ha="center", fontsize=9.6, color=c_m2, fontweight="bold")
        ax2.text(xi, n2v - 2.0, f"{n2v:.1f}", ha="center", fontsize=9.6, color=c_m4)
    ax2.set_ylabel(r"Power-law exponent $N$ [--]", color=c_m2)
    ax2.tick_params(axis="y", labelcolor=c_m2)
    ax2.set_ylim(0, 27.5)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.95, fontsize=9.4)

    fig.tight_layout()
    p4 = os.path.join(out_dir, "lab_ic_n_summary.png")
    fig.savefig(p4, dpi=240)
    plt.close(fig)

    for p in (p1, p2, p3, p4):
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
