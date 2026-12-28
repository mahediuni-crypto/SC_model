"""Verification report tee-logger and LaTeX verification summary table exporter."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sys
from typing import Any

RESULTS_JSON_PATH = "verification_results.json"
VERIFICATION_TEX_PATH = "verification_table.tex"


class _TeeStream:
    """Mirror writes to both the original stdout and a UTF-8 log file."""

    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def write(self, data: str) -> int:
        self._primary.write(data)
        self._secondary.write(data)
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._secondary.flush()


@contextmanager
def tee_to_file(txt_path: str):
    """Capture stdout to `txt_path` while still printing live to the console."""
    original_stdout = sys.stdout
    with open(txt_path, "w", encoding="utf-8") as fh:
        sys.stdout = _TeeStream(original_stdout, fh)
        try:
            yield fh
        finally:
            sys.stdout.flush()
            sys.stdout = original_stdout
    print(f"Saved: {txt_path}")


def record_verification_section(
    section: str,
    metrics: dict[str, Any],
    results_path: str = RESULTS_JSON_PATH,
    tex_path: str = VERIFICATION_TEX_PATH,
) -> None:
    """Persist verified metrics for one suite and regenerate `verification_table.tex`."""
    data: dict[str, Any] = {}
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    data[section] = metrics
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    export_verification_latex(data, tex_path=tex_path)


def export_verification_latex(
    data: dict[str, Any],
    tex_path: str = VERIFICATION_TEX_PATH,
) -> None:
    """Write a publication-ready booktabs LaTeX verification summary table."""
    g = data.get("geometry", {})
    a = data.get("ac_loss", {})
    c = data.get("cooling", {})

    rows: list[tuple[str, str, str, str, str]] = []

    if g:
        rows.extend([
            (
                "Geometry",
                "Corner-aware Cu-wall clearance (He / jacket / web)",
                f"{g['he_wall_mm']:.2f} / {g['jacket_corner_wall_mm']:.2f} / {g['slot_web_mm']:.2f}~mm",
                "$\\ge 1.0$ / $1.0$ / $0.5$~mm",
                "PASS" if g.get("clearance_ok") else "FAIL",
            ),
            (
                "Geometry",
                "Cross-sectional area closure ($A_{\\text{tot}}$)",
                f"{g['area_closure_rel_err']:.2e}",
                "$< 10^{-12}$",
                "PASS" if g.get("area_closure_ok") else "FAIL",
            ),
            (
                "Geometry",
                "VIPER central He-channel area fraction ($A_{\\text{He}}/A_{\\text{int}}$)",
                f"{g['he_area_fraction_pct']:.2f}\\%",
                "5--20\\% (VIPER lit.)",
                "PASS" if g.get("he_fraction_ok") else "FAIL",
            ),
        ])

    if a:
        rows.extend([
            (
                "AC Loss",
                "Pure Bean slab cycle vs.\\ exact analytical",
                f"{a['bean_cycle_err_pct']:.2e}\\%",
                "$< 0.01\\%$",
                "PASS" if a.get("check_1_ok") else "FAIL",
            ),
            (
                "AC Loss",
                "Awaji--Kajikawa continuity at $b=i$ and $b=1$",
                f"{a['awaji_max_jump_pct']:.2e}\\%",
                "$< 10^{-3}\\%$",
                "PASS" if a.get("check_1_ok") else "FAIL",
            ),
            (
                "AC Loss",
                "Kim trapped-flux ramp-down vs.\\ 1D ODE ($B_p \\approx "
                f"{a['kim_bp_T']:.1f}$~T)",
                f"{a['kim_energy_err_pct']:.2f}\\%",
                "$< 3.0\\%$ (closed-form approx.)",
                "PASS" if a.get("check_1_ok") else "FAIL",
            ),
            (
                "AC Loss",
                "Mechanism / turn energy conservation residual",
                f"{a['energy_conservation_res']:.2e}",
                "$< 10^{-12}$",
                "PASS" if a.get("check_2_ok") else "FAIL",
            ),
            (
                "AC Loss",
                "Temporal grid convergence ($\\Delta t = 0.5$ vs.\\ $0.125$~s)",
                f"{a['dt_conv_pct']:.4f}\\%",
                "$< 0.5\\%$",
                "PASS" if a.get("check_3_ok") else "FAIL",
            ),
            (
                "AC Loss",
                "Spatial sampling (\\texttt{per\\_turn} vs.\\ \\texttt{per\\_sample})",
                f"{a['spatial_energy_diff_pct']:+.2f}\\% ($E$), {a['spatial_peak_diff_pct']:+.2f}\\% ($P_{{\\text{{pk}}}}$)",
                "Consistent",
                "PASS" if a.get("check_3_ok") else "FAIL",
            ),
            (
                "AC Loss",
                "Subcritical \\& zero hold/post-pulse dissipation",
                f"$\\max I/I_c = {a['max_current_ratio']:.4f}$",
                "$< 1.0$, $P_{\\text{hold}}=0$",
                "PASS" if a.get("check_4_ok") else "FAIL",
            ),
        ])

    if c:
        rows.extend([
            (
                "1D Cooling",
                "Steady 1D $T_{\\text{He}}(s)$, $T_s(s)$, $\\Delta P$ vs.\\ exact",
                f"{c['steady_T_err_pct']:.2e}\\% ($T$), {c['steady_dP_err_pct']:.2e}\\% ($\\Delta P$)",
                "$< 10^{-4}\\%$",
                "PASS" if c.get("check_1_ok") else "FAIL",
            ),
            (
                "1D Cooling",
                "Transient solid relaxation vs.\\ exact exponential",
                f"{c['transient_err_pct']:.3f}\\%",
                "$< 0.5\\%$",
                "PASS" if c.get("check_1_ok") else "FAIL",
            ),
            (
                "1D Cooling",
                "1D discrete / CoolProp enthalpy energy balance",
                f"{c['discrete_energy_err_pct']:.2e}\\% / {c['enthalpy_energy_err_pct']:.3f}\\%",
                "$< 10^{-10}\\%$ / $< 2\\%$",
                "PASS" if c.get("check_2_ok") else "FAIL",
            ),
            (
                "1D Cooling",
                "Temporal grid convergence ($\\Delta t = 0.5$ vs.\\ $0.125$~s)",
                f"{c['dt_conv_pct']:.4f}\\%",
                "$< 1.0\\%$",
                "PASS" if c.get("check_3_ok") else "FAIL",
            ),
            (
                "1D Cooling",
                "Spatial mesh convergence (8 vs.\\ 16 cells/turn)",
                f"{c['spatial_conv_pct']:.4f}\\%",
                "$< 1.0\\%$",
                "PASS" if c.get("check_3_ok") else "FAIL",
            ),
            (
                "1D Cooling",
                "Design constraints ($\\Delta T_{cs} > 5$~K, $\\dot{m} \\le 15$~g/s, $P > P_c$, $\\mathrm{Re} \\ge 3000$)",
                f"$\\dot{{m}}_{{\\min}} = {c['m_min_ref_g_s']:.3f}$~g/s (@{c['T_ref_K']:.0f}~K)",
                "All satisfied",
                "PASS" if c.get("check_4_ok") else "FAIL",
            ),
        ])

    lines = [
        "% Auto-generated by verify_geometry.py, verify_ac_loss.py, and verify_cooling.py",
        "% via utils/verification_report.py. Requires \\usepackage{booktabs}.",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption[Summary of numerical verification checks]{Summary of numerical verification checks across conductor geometry, "
        "transient AC-loss, and 1D supercritical-helium cooling solvers.}",
        "\\label{tab:verification_summary}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llllc@{}}",
        "\\toprule",
        "Module & Verification test & Achieved metric & Criterion & Status \\\\",
        "\\midrule",
    ]
    prev_mod = None
    for mod, test, metric, crit, status in rows:
        if prev_mod is not None and mod != prev_mod:
            lines.append("\\midrule")
        prev_mod = mod
        status_tex = f"\\textbf{{{status}}}" if status == "PASS" else f"\\textbf{{{status}}}"
        lines.append(f"{mod} & {test} & {metric} & {crit} & {status_tex} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
    ])
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"Saved: {tex_path}")
