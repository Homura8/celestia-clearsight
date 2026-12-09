#!/usr/bin/env python3
"""
Independent Analytical Cross-Validation Script (Python Standard Library Only)

Independently re-derives key optical & psychophysical quantities from published equations
(Thibos 1992/1997, ANSI Z80.28, Barten 2003, vertex distance optics, Fraunhofer diffraction)
and checks agreement against Celestia ClearSight's TypeScript implementation via Node/tsx.
"""

import json
import math
import subprocess
import sys


def ref_vertex_corneal(f_spec: float, d_mm: float) -> float:
    d_m = d_mm * 1e-3
    return f_spec / (1.0 - d_m * f_spec)


def ref_thibos_lca(lambda_nm: float) -> float:
    lam_um = lambda_nm * 1e-3
    return 1.7312 - 0.63346 / (lam_um - 0.21410)


def ref_power_vectors(s: float, c: float, axis_deg: float):
    rad = math.radians(axis_deg)
    m = s + 0.5 * c
    j0 = -0.5 * c * math.cos(2.0 * rad)
    j45 = -0.5 * c * math.sin(2.0 * rad)
    return m, j0, j45


def ref_ansi_zernike_um(m: float, j0: float, j45: float, pupil_d_mm: float):
    r2 = (pupil_d_mm * 0.5) ** 2
    c20 = (m * r2) / (4.0 * math.sqrt(3.0))
    c2p2 = (j0 * r2) / (2.0 * math.sqrt(6.0))
    c2m2 = (j45 * r2) / (2.0 * math.sqrt(6.0))
    return c20, c2p2, c2m2


def ref_diffraction_mtf(u_cpd: float, pupil_d_mm: float, lambda_nm: float = 555.0) -> float:
    uc_cpd = ((pupil_d_mm * 1e-3) / (lambda_nm * 1e-9)) * (math.pi / 180.0)
    r = u_cpd / uc_cpd
    if r >= 1.0:
        return 0.0
    return (2.0 / math.pi) * (math.acos(r) - r * math.sqrt(1.0 - r * r))


def ref_barten_csf(u: float, lum: float = 180.0, x0: float = 10.0) -> float:
    a = 540.0 * ((1.0 + 0.7 / lum) ** -0.2) / (1.0 + 12.0 / (x0 * ((1.0 + u / 3.0) ** 2)))
    b = 0.3 * ((1.0 + 100.0 / lum) ** 0.15)
    c = 0.06
    return a * u * math.exp(-b * u) * math.sqrt(1.0 + c * math.exp(b * u))


def main():
    ts_probe = r"""
import {
  spectacleToCornealPower,
  ocularLcaExcessPowerD,
  meridiansToPowerVectors,
  powerVectorsToZernikeUm,
  analyticalDiffractionMtf,
  bartenCsf,
  computeResidualRefraction,
  DEFAULT_OPTICAL_CONFIG,
} from './src/optics';

const rx = { sphereD: -3.5, cylinderD: -1.75, axisDeg: 35, vertexDistanceMm: 12 };
const f1 = spectacleToCornealPower(rx.sphereD, rx.vertexDistanceMm);
const f2 = spectacleToCornealPower(rx.sphereD + rx.cylinderD, rx.vertexDistanceMm);
const pv = meridiansToPowerVectors(f1, f2, rx.axisDeg);
const z = powerVectorsToZernikeUm(pv, 5.0);
const res = computeResidualRefraction({
  ...DEFAULT_OPTICAL_CONFIG,
  eye: rx,
  viewingDistanceCm: 65,
  accommodationMode: 'relaxed',
  pupilDiameterMm: 5.0,
  autoPupilFromLuminance: false,
});

console.log(JSON.stringify({
  vertex_m6: spectacleToCornealPower(-6.0, 12),
  vertex_p5: spectacleToCornealPower(5.0, 12),
  lca_blue: ocularLcaExcessPowerD(464, 555),
  lca_red: ocularLcaExcessPowerD(612, 555),
  pv,
  z,
  diff_mtf_20: analyticalDiffractionMtf(20, 4.0, 555),
  csf_3cpd: bartenCsf(3.0, 180, 10),
  res_m: res.residualVectors.mD,
  res_j0: res.residualVectors.j0D,
  res_j45: res.residualVectors.j45D,
}));
"""
    proc = subprocess.run(
        ["npx", "tsx", "-e", ts_probe],
        capture_output=True,
        text=True,
        check=True,
    )
    ts_out = json.loads(proc.stdout.strip().splitlines()[-1])

    # Independent Python calculations
    f1_py = ref_vertex_corneal(-3.5, 12)
    f2_py = ref_vertex_corneal(-3.5 - 1.75, 12)
    m_py, j0_py, j45_py = ref_power_vectors(f1_py, f2_py - f1_py, 35)
    c20_py, c2p2_py, c2m2_py = ref_ansi_zernike_um(m_py, j0_py, j45_py, 5.0)

    checks = [
        ("Vertex -6.00 D @ 12mm", ts_out["vertex_m6"], ref_vertex_corneal(-6.0, 12)),
        ("Vertex +5.00 D @ 12mm", ts_out["vertex_p5"], ref_vertex_corneal(5.0, 12)),
        ("LCA Blue 464nm vs 555nm", ts_out["lca_blue"], -(ref_thibos_lca(464) - ref_thibos_lca(555))),
        ("LCA Red 612nm vs 555nm", ts_out["lca_red"], -(ref_thibos_lca(612) - ref_thibos_lca(555))),
        ("Power Vector M", ts_out["pv"]["mD"], m_py),
        ("Power Vector J0", ts_out["pv"]["j0D"], j0_py),
        ("Power Vector J45", ts_out["pv"]["j45D"], j45_py),
        ("Zernike C2^0 (um)", ts_out["z"]["c20Um"], c20_py),
        ("Zernike C2^+2 (um)", ts_out["z"]["c2p2Um"], c2p2_py),
        ("Zernike C2^-2 (um)", ts_out["z"]["c2m2Um"], c2m2_py),
        ("Diffraction MTF @ 20 cpd (4mm)", ts_out["diff_mtf_20"], ref_diffraction_mtf(20.0, 4.0, 555.0)),
        ("Barten CSF @ 3 cpd (180 cd/m2)", ts_out["csf_3cpd"], ref_barten_csf(3.0, 180.0, 10.0)),
        ("Residual M @ 65cm relaxed", ts_out["res_m"], -m_py - (1.0 / 0.65)),
        ("Residual J0 @ 65cm relaxed", ts_out["res_j0"], -j0_py),
        ("Residual J45 @ 65cm relaxed", ts_out["res_j45"], -j45_py),
    ]

    all_ok = True
    print("=== Independent Python vs TypeScript Optical Cross-Validation ===")
    for label, ts_val, py_val in checks:
        err = abs(ts_val - py_val)
        status = "PASS" if err < 1e-9 else "FAIL"
        if status == "FAIL":
            all_ok = False
        print(f"  [{status}] {label:34s} | TS={ts_val:+.9f} | PY={py_val:+.9f} | |err|={err:.2e}")

    if not all_ok:
        sys.exit(1)
    print("\nAll 15 independent Python cross-validation checks matched to < 1e-9.")


if __name__ == "__main__":
    main()
