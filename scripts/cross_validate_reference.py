#!/usr/bin/env python3
"""
Independent End-to-End Optical, Convolution & Optimization Cross-Validation (Python Stdlib Only)

Independently re-derives and cross-validates against Celestia ClearSight's TypeScript engine:
  Part A (15 checks): Published scalar optical & psychophysical equations (Thibos 1992/1997,
                      ANSI Z80.28, Barten 2003, vertex distance, diffraction MTF).
  Part B (3 checks):  Full 2D Fraunhofer wave-optics PSF (with defocus + astigmatism + coma),
                      Strehl ratio, and captured energy fraction via an independent pure-Python 2D FFT.
  Part C (2 checks):  Full 2D reflect-padded convolution pixel-by-pixel vs. TypeScript FFT convolution
                      and exact reflect-padded adjoint inner-product check.
  Part D (2 checks):  Independent pure-Python Projected Gradient Descent (PGD) solution of the
                      box-constrained [0,1] TV objective compared against TypeScript bounded-tv-admm.
"""

import cmath
import json
import math
import subprocess
import sys


# --- Part A: Independent Scalar Optical Reference Equations ---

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


# --- Part B: Independent Pure-Python 2D Radix-2 FFT & Fraunhofer Wave-Optics PSF ---

def py_fft1d(x):
    n = len(x)
    if n <= 1:
        return list(x)
    # Iterative Cooley-Tukey
    bits = n.bit_length() - 1
    out = [0j] * n
    for i in range(n):
        rev = int(f"{i:0{bits}b}"[::-1], 2)
        out[rev] = x[i]
    size = 2
    while size <= n:
        half = size // 2
        wstep = cmath.exp(-2j * math.pi / size)
        for start in range(0, n, size):
            w = 1 + 0j
            for j in range(half):
                u = out[start + j]
                v = out[start + j + half] * w
                out[start + j] = u + v
                out[start + j + half] = u - v
                w *= wstep
        size <<= 1
    return out


def py_fft2d(grid):
    h = len(grid)
    w = len(grid[0])
    rows = [py_fft1d(r) for r in grid]
    cols = []
    for c in range(w):
        col = [rows[r][c] for r in range(h)]
        cols.append(py_fft1d(col))
    return [[cols[c][r] for c in range(w)] for r in range(h)]


def py_wave_psf_reference(m_res, j0_res, j45_res, c3m1_um, pupil_d_mm, ppd, out_size, grid_size, oversample):
    lam_nm = 555.0
    lam_m = lam_nm * 1e-9
    lam_um = lam_nm * 1e-3
    r_m = pupil_d_mm * 0.5e-3
    rad_per_px = math.pi / (180.0 * ppd)
    d_theta = rad_per_px / oversample
    du = lam_m / (grid_size * d_theta)
    r_samples = r_m / du
    c20, c2p2, c2m2 = ref_ansi_zernike_um(m_res, j0_res, j45_res, pupil_d_mm)
    k_phase = 2.0 * math.pi / lam_um
    half = grid_size // 2

    pupil = [[0j] * grid_size for _ in range(grid_size)]
    sum_amp = 0.0
    for row in range(grid_size):
        ys = row - half
        ym = -ys
        for col in range(grid_size):
            xs = col - half
            rs = math.hypot(xs, ys)
            rho = rs / r_samples
            if rho <= 1.0:
                ew = max(0.0, min(1.0, r_samples + 0.5 - rs)) if rs > r_samples - 0.5 else 1.0
                th = math.atan2(ym, xs)
                r2 = rho * rho
                w_um = (
                    c20 * math.sqrt(3.0) * (2.0 * r2 - 1.0)
                    + c2p2 * math.sqrt(6.0) * r2 * math.cos(2.0 * th)
                    + c2m2 * math.sqrt(6.0) * r2 * math.sin(2.0 * th)
                    + c3m1_um * math.sqrt(8.0) * (3.0 * r2 * rho - 2.0 * rho) * math.sin(th)
                )
                ph = k_phase * w_um
                pupil[row][col] = ew * cmath.exp(1j * ph)
                sum_amp += ew

    # ifftshift
    shifted = [[pupil[(r + half) % grid_size][(c + half) % grid_size] for c in range(grid_size)] for r in range(grid_size)]
    spec = py_fft2d(shifted)
    raw = [[(spec[r][c].real ** 2 + spec[r][c].imag ** 2) for c in range(grid_size)] for r in range(grid_size)]
    sum_all = sum(sum(row) for row in raw)
    peak_ab = max(max(row) for row in raw)
    strehl = min(1.0, peak_ab / (sum_amp * sum_amp))

    # fftshift
    centered = [[raw[(r + half) % grid_size][(c + half) % grid_size] for c in range(grid_size)] for r in range(grid_size)]

    def bin_weights(center):
        lo = center - oversample * 0.5
        hi = center + oversample * 0.5
        i0 = max(1, math.floor(lo + 0.5))
        i1 = min(grid_size - 1, math.ceil(hi - 0.5))
        taps = []
        for i in range(i0, i1 + 1):
            ov = min(hi, i + 0.5) - max(lo, i - 0.5)
            if ov > 1e-12:
                taps.append((i, ov))
        return taps

    out_half = (out_size - 1) * 0.5
    xbins = [bin_weights(half + (o - out_half) * oversample) for o in range(out_size)]
    ybins = [bin_weights(half + (o - out_half) * oversample) for o in range(out_size)]
    psf = [[0.0] * out_size for _ in range(out_size)]
    crop_sum = 0.0
    for oy in range(out_size):
        for ox in range(out_size):
            acc = 0.0
            for iy, wy in ybins[oy]:
                for ix, wx in xbins[ox]:
                    acc += centered[iy][ix] * wy * wx
            psf[oy][ox] = acc
            crop_sum += acc
    captured = crop_sum / sum_all
    psf_norm = [[v / crop_sum for v in row] for row in psf]
    return psf_norm, strehl, captured


# --- Part C: Independent Direct Reflect-Padded Spatial Convolution & Adjoint ---

def py_reflect_index(i: int, length: int) -> int:
    while i < 0 or i >= length:
        if i < 0:
            i = -i
        if i >= length:
            i = 2 * length - 2 - i
    return i


def py_reflect_convolve(img, w, h, kernel, ksize):
    half = ksize // 2
    out = [0.0] * (w * h)
    for y in range(h):
        for x in range(w):
            s = 0.0
            for ky in range(ksize):
                sy = py_reflect_index(y - (ky - half), h)
                for kx in range(ksize):
                    sx = py_reflect_index(x - (kx - half), w)
                    s += img[sy * w + sx] * kernel[ky * ksize + kx]
            out[y * w + x] = s
    return out


def py_reflect_adjoint(y_img, w, h, kernel, ksize):
    # Exact transpose of py_reflect_convolve
    half = ksize // 2
    out = [0.0] * (w * h)
    for y in range(h):
        for x in range(w):
            val = y_img[y * w + x]
            for ky in range(ksize):
                sy = py_reflect_index(y - (ky - half), h)
                for kx in range(ksize):
                    sx = py_reflect_index(x - (kx - half), w)
                    out[sy * w + sx] += val * kernel[ky * ksize + kx]
    return out


# --- Part D: Independent Pure-Python Projected Gradient Descent (Box + Huber-TV) ---

def py_eval_box_tv_obj(x, target, w, h, kernel, ksize, lam_tv):
    ax = py_reflect_convolve(x, w, h, kernel, ksize)
    data = 0.5 * sum((ax[i] - target[i]) ** 2 for i in range(w * h))
    tv = 0.0
    for y in range(h):
        yn = min(h - 1, y + 1)
        for x0 in range(w):
            xn = min(w - 1, x0 + 1)
            gx = x[y * w + xn] - x[y * w + x0]
            gy = x[yn * w + x0] - x[y * w + x0]
            tv += math.hypot(gx, gy)
    return data + lam_tv * tv


def py_solve_pgd_box_tv(target, w, h, kernel, ksize, lam_tv, iters=120, step=0.75):
    x = list(target)
    eps2 = 1e-8
    for _ in range(iters):
        ax = py_reflect_convolve(x, w, h, kernel, ksize)
        resid = [ax[i] - target[i] for i in range(w * h)]
        gd = py_reflect_adjoint(resid, w, h, kernel, ksize)
        gt = [0.0] * (w * h)
        for y in range(h):
            yn = min(h - 1, y + 1)
            for x0 in range(w):
                xn = min(w - 1, x0 + 1)
                idx = y * w + x0
                gx = x[y * w + xn] - x[idx]
                gy = x[yn * w + x0] - x[idx]
                inv = 1.0 / math.sqrt(gx * gx + gy * gy + eps2)
                gt[idx] -= (gx + gy) * inv
                gt[y * w + xn] += gx * inv
                gt[yn * w + x0] += gy * inv
        for i in range(w * h):
            v = x[i] - step * (gd[i] + lam_tv * gt[i])
            x[i] = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
    return x


def py_project_reflect_box(v_buf, width, height, pad, fft_w, fft_h):
    """Independent pure-Python Euclidean projection onto C = { R(x) : x in [0, 1]^(W*H) }."""
    sums = [0.0] * (width * height)
    counts = [0] * (width * height)
    for y in range(fft_h):
        sy = py_reflect_index(y - pad, height)
        for x in range(fft_w):
            sx = py_reflect_index(x - pad, width)
            p = sy * width + sx
            sums[p] += v_buf[y * fft_w + x]
            counts[p] += 1
    x_star = [0.0 if (s / c) < 0.0 else (1.0 if (s / c) > 1.0 else (s / c)) for s, c in zip(sums, counts)]
    out = [0.0] * (fft_w * fft_h)
    for y in range(fft_h):
        sy = py_reflect_index(y - pad, height)
        for x in range(fft_w):
            sx = py_reflect_index(x - pad, width)
            out[y * fft_w + x] = x_star[sy * width + sx]
    return out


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
  generatePsf,
  DEFAULT_OPTICAL_CONFIG,
  DEFAULT_HOA,
} from './src/optics';
import {
  convolvePlaneFft,
  convolvePlaneReflectAdjoint,
  createPaddedWorkspace,
  projectReflectBoxInPlace,
  runAlgorithm,
  DEFAULT_ALGORITHM_PARAMS,
} from './src/algorithms';

// Part A scalars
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

// Part B full 2D wave-optics PSF with defocus + astigmatism + coma
const psfCfg = {
  ...DEFAULT_OPTICAL_CONFIG,
  eye: { sphereD: -2.0, cylinderD: -1.0, axisDeg: 30, vertexDistanceMm: 0 },
  viewingDistanceCm: 100,
  displayPpi: 110,
  pupilDiameterMm: 4.0,
  autoPupilFromLuminance: false,
  accommodationMode: 'relaxed' as const,
  psfModel: 'wave-monochromatic' as const,
  hoa: { ...DEFAULT_HOA, c3m1: 0.18 },
};
const psfRes = generatePsf(psfCfg, { maxKernelSize: 25 });

// Part C reflect-padded convolution + adjoint on 20x16 image with asymmetric 5x5 kernel
const cw = 20, ch = 16, ck = 5;
const imgC = new Float32Array(cw * ch);
for (let i = 0; i < imgC.length; i++) imgC[i] = 0.5 + 0.4 * Math.sin(i * 0.31);
const kernC = new Float32Array(ck * ck);
let kSum = 0;
for (let ky = 0; ky < ck; ky++) for (let kx = 0; kx < ck; kx++) {
  const v = (ky + 1) * 1.3 + (kx + 1) * 0.7 + (ky === 0 ? 2 : 0);
  kernC[ky * ck + kx] = v; kSum += v;
}
for (let i = 0; i < kernC.length; i++) kernC[i] /= kSum;
const convC = convolvePlaneFft(imgC, cw, ch, kernC, ck, { clamp01: false });
const adjC = convolvePlaneReflectAdjoint(imgC, cw, ch, kernC, ck);

// Part D convex optimization cross-check on 16x16 bar pattern
const ow = 16, oh = 16;
const optPlane = new Float32Array(ow * oh).fill(0.85);
for (let y = 4; y < 12; y++) for (let x = 5; x < 11; x++) if (x < 7 || y < 6 || y > 9) optPlane[y * ow + x] = 0.15;
const optSrc = { width: ow, height: oh, r: new Float32Array(optPlane), g: new Float32Array(optPlane), b: new Float32Array(optPlane) };
const optPsf = generatePsf({ ...DEFAULT_OPTICAL_CONFIG, psfModel: 'wave-monochromatic' }, { maxKernelSize: 15 });
const optParams = { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.85, contrastHeadroom: 0.1, tvWeight: 0.008, admmIterations: 45 };
const admmOut = runAlgorithm('bounded-tv-admm', optSrc, { psf: optPsf, luminanceCdM2: 180 }, optParams);

// Part E exact Euclidean reflect-box projection check
const projWs = createPaddedWorkspace(10, 8, 5);
const projV = new Float64Array(projWs.fftW * projWs.fftH);
for (let i = 0; i < projV.length; i++) projV[i] = 0.5 + 0.85 * Math.sin(i * 0.37) + 0.25 * Math.cos(i * 0.19);
const projZ = new Float64Array(projV.length);
projectReflectBoxInPlace(projV, projZ, projWs);

console.log(JSON.stringify({
  vertex_m6: spectacleToCornealPower(-6.0, 12),
  vertex_p5: spectacleToCornealPower(5.0, 12),
  lca_blue: ocularLcaExcessPowerD(464, 555),
  lca_red: ocularLcaExcessPowerD(612, 555),
  pv, z,
  diff_mtf_20: analyticalDiffractionMtf(20, 4.0, 555),
  csf_3cpd: bartenCsf(3.0, 180, 10),
  res_m: res.residualVectors.mD,
  res_j0: res.residualVectors.j0D,
  res_j45: res.residualVectors.j45D,
  psf: {
    size: psfRes.size,
    gridSize: psfRes.pupilGridSize,
    oversample: psfRes.oversampleFactor,
    ppd: psfRes.residual.pixelsPerDegree,
    mRes: psfRes.residual.residualVectors.mD,
    j0Res: psfRes.residual.residualVectors.j0D,
    j45Res: psfRes.residual.residualVectors.j45D,
    strehl: psfRes.strehlRatio,
    captured: psfRes.capturedEnergyFraction,
    values: Array.from(psfRes.channels[1]),
  },
  conv: {
    img: Array.from(imgC),
    kern: Array.from(kernC),
    out: Array.from(convC),
    adj: Array.from(adjC),
  },
  opt: {
    src: Array.from(optPlane),
    psfSize: optPsf.size,
    psfVals: Array.from(optPsf.channels[1]),
    admmOut: Array.from(admmOut.displayed.g),
  },
  proj: {
    width: projWs.width,
    height: projWs.height,
    pad: projWs.pad,
    fftW: projWs.fftW,
    fftH: projWs.fftH,
    v: Array.from(projV),
    z: Array.from(projZ),
  },
}));
"""
    proc = subprocess.run(
        ["npx", "tsx", "-e", ts_probe],
        capture_output=True,
        text=True,
        check=True,
    )
    ts_out = json.loads(proc.stdout.strip().splitlines()[-1])

    # --- Part A checks ---
    f1_py = ref_vertex_corneal(-3.5, 12)
    f2_py = ref_vertex_corneal(-3.5 - 1.75, 12)
    m_py, j0_py, j45_py = ref_power_vectors(f1_py, f2_py - f1_py, 35)
    c20_py, c2p2_py, c2m2_py = ref_ansi_zernike_um(m_py, j0_py, j45_py, 5.0)

    scalar_checks = [
        ("Vertex -6.00 D @ 12mm", ts_out["vertex_m6"], ref_vertex_corneal(-6.0, 12), 1e-9),
        ("Vertex +5.00 D @ 12mm", ts_out["vertex_p5"], ref_vertex_corneal(5.0, 12), 1e-9),
        ("LCA Blue 464nm vs 555nm", ts_out["lca_blue"], -(ref_thibos_lca(464) - ref_thibos_lca(555)), 1e-9),
        ("LCA Red 612nm vs 555nm", ts_out["lca_red"], -(ref_thibos_lca(612) - ref_thibos_lca(555)), 1e-9),
        ("Power Vector M", ts_out["pv"]["mD"], m_py, 1e-9),
        ("Power Vector J0", ts_out["pv"]["j0D"], j0_py, 1e-9),
        ("Power Vector J45", ts_out["pv"]["j45D"], j45_py, 1e-9),
        ("Zernike C2^0 (um)", ts_out["z"]["c20Um"], c20_py, 1e-9),
        ("Zernike C2^+2 (um)", ts_out["z"]["c2p2Um"], c2p2_py, 1e-9),
        ("Zernike C2^-2 (um)", ts_out["z"]["c2m2Um"], c2m2_py, 1e-9),
        ("Diffraction MTF @ 20 cpd (4mm)", ts_out["diff_mtf_20"], ref_diffraction_mtf(20.0, 4.0, 555.0), 1e-9),
        ("Barten CSF @ 3 cpd (180 cd/m2)", ts_out["csf_3cpd"], ref_barten_csf(3.0, 180.0, 10.0), 1e-9),
        ("Residual M @ 65cm relaxed", ts_out["res_m"], -m_py - (1.0 / 0.65), 1e-9),
        ("Residual J0 @ 65cm relaxed", ts_out["res_j0"], -j0_py, 1e-9),
        ("Residual J45 @ 65cm relaxed", ts_out["res_j45"], -j45_py, 1e-9),
    ]

    # --- Part B: Full 2D Fraunhofer PSF ---
    pinfo = ts_out["psf"]
    py_psf, py_strehl, py_captured = py_wave_psf_reference(
        pinfo["mRes"], pinfo["j0Res"], pinfo["j45Res"], 0.18,
        4.0, pinfo["ppd"], pinfo["size"], pinfo["gridSize"], pinfo["oversample"]
    )
    py_flat = [v for row in py_psf for v in row]
    max_psf_err = max(abs(a - b) for a, b in zip(pinfo["values"], py_flat))

    # --- Part C: Full 2D Reflect Convolution & Adjoint ---
    cinfo = ts_out["conv"]
    py_conv = py_reflect_convolve(cinfo["img"], 20, 16, cinfo["kern"], 5)
    py_adj = py_reflect_adjoint(cinfo["img"], 20, 16, cinfo["kern"], 5)
    max_conv_err = max(abs(a - b) for a, b in zip(cinfo["out"], py_conv))
    max_adj_err = max(abs(a - b) for a, b in zip(cinfo["adj"], py_adj))

    # --- Part D: Independent PGD vs. TS ADMM ---
    oinfo = ts_out["opt"]
    head = 0.1 * 0.85
    c_low = head * 0.65
    c_span = 1.0 - head - c_low
    target = [c_low + c_span * v for v in oinfo["src"]]
    lam_tv = 0.008 * (1.5 - 0.8 * 0.85)
    obj_init = py_eval_box_tv_obj(target, target, 16, 16, oinfo["psfVals"], oinfo["psfSize"], lam_tv)
    pgd_sol = py_solve_pgd_box_tv(target, 16, 16, oinfo["psfVals"], oinfo["psfSize"], lam_tv)
    obj_pgd = py_eval_box_tv_obj(pgd_sol, target, 16, 16, oinfo["psfVals"], oinfo["psfSize"], lam_tv)
    obj_admm = py_eval_box_tv_obj(oinfo["admmOut"], target, 16, 16, oinfo["psfVals"], oinfo["psfSize"], lam_tv)
    rel_opt_gap = abs(obj_admm - obj_pgd) / obj_init

    # --- Part E: Exact Euclidean Reflect-Box Projection ---
    pr = ts_out["proj"]
    py_proj = py_project_reflect_box(pr["v"], pr["width"], pr["height"], pr["pad"], pr["fftW"], pr["fftH"])
    max_proj_err = max(abs(a - b) for a, b in zip(pr["z"], py_proj))

    pipeline_checks = [
        ("2D Wave PSF Strehl (def+astig+coma)", pinfo["strehl"], py_strehl, 1e-6),
        ("2D Wave PSF Captured Energy", pinfo["captured"], py_captured, 1e-6),
        ("2D Wave PSF Max Pixel Error", max_psf_err, 0.0, 1e-6),
        ("2D Reflect Conv Max Pixel Error", max_conv_err, 0.0, 1e-5),
        ("2D Reflect Adjoint Max Pixel Error", max_adj_err, 0.0, 1e-5),
        ("Exact Reflect-Box Proj Max Error", max_proj_err, 0.0, 1e-12),
        ("Interior Reflect-TV ADMM vs Py-PGD", rel_opt_gap, 0.0, 0.015),
    ]

    all_ok = True
    print("=== Independent Python vs. TypeScript End-to-End Cross-Validation ===")
    for label, ts_val, py_val, tol in scalar_checks + pipeline_checks:
        err = abs(ts_val - py_val)
        status = "PASS" if err <= tol else "FAIL"
        if status == "FAIL":
            all_ok = False
        print(f"  [{status}] {label:36s} | TS={ts_val:+.8f} | PY={py_val:+.8f} | |err|={err:.2e} (tol {tol:.0e})")

    print(f"\n  Optimization summary (16x16 box+TV): Init={obj_init:.4f}, Py-PGD={obj_pgd:.4f}, TS-ADMM={obj_admm:.4f}")
    if not all_ok:
        sys.exit(1)
    print(f"\nAll {len(scalar_checks) + len(pipeline_checks)} independent Python cross-validation checks PASSED.")


if __name__ == "__main__":
    main()
