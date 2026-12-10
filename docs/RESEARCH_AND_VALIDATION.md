# Celestia ClearSight — Scientific Research, Optical Model & Validation Report

> **Important Epistemic Distinction:** This document strictly separates **analytical mathematical verification**, **simulated retinal model metrics**, and **actual human reading performance without corrective eyewear**. Simulated retinal gains (e.g., SSIM, edge gradient recovery) confirm physical model consistency and bounded optimization behavior, **not** clinical efficacy. Human reading performance must be evaluated empirically with uncorrected observers using controlled protocols such as the in-app Landolt C and MNREAD Readability Lab.

---

## 1. Critical Review of Primary Literature & Reference Implementations

We reviewed the eight primary publications, supporting resources (PyOLimp, SCA-2023 / Zenodo 15926161, MNREAD, NEI), and adjacent vision-science literature (Thibos 1992/1997, ANSI Z80.28, Barten 1999/2003, Watson & Yellott 2012, Piepenbrock/Legge positive polarity & typography studies).

### Summary of Key Findings & Limitations Across Literature

| Source | Method Family | Core Contribution | Key Limitations / Relevance to ClearSight |
| :--- | :--- | :--- | :--- |
| **Alonso et al. (2005, 2013)** | Modified Wiener / dynamic ocular adaptation | Pioneered personalised optical pre-compensation for computer access and noted dynamic ocular changes. | Unconstrained inverse filtering causes severe dynamic-range burst; linear rescaling collapses contrast while clipping introduces strong Gibbs ringing. |
| **Huang et al. (SIGGRAPH 2014)** | 4D Light-Field Display + pre-filtering | Showed angular light-field hardware overcomes single-layer 2D contrast/zero-crossing collapse. | Quantifies the **fundamental limit of 2D consumer displays**: OTF zero crossings destroy spatial frequencies irreversibly on a non-negative 2D screen, and 2D pre-filtering faces a strict contrast–resolution–ringing ceiling. |
| **Ji et al. (CVPR 2014)** | Analytical contrast–ringing tone mapping | Formalized metrics for ringing vs. contrast under global tone mapping. | Post-hoc global tone mapping underperforms direct box-constrained optimization (confirmed both in Alkzir et al. 2026 and in our own benchmark below). |
| **Montalto, Garcia-Dorado et al. (TOG 2015)** | Constrained Total Variation (TV / RTV) | Landmark software-only bounded optimization with camera-screen and human-observer evaluation. | Iterative gradient descent (e.g., 5000 Adam steps in PyOLimp's port: 1.76 s GPU / 188 s ARM CPU) is far too slow for 60 fps mobile UI without reformulation (e.g., closed-form Fourier ADMM / HQS or compact GPU shaders). |
| **ChromaCorrect — Güzel et al. (BOE 2023)** | Differentiable display + LMS cone SGD | Introduced perceptual LMS cone-space guidance and display primary modeling for VR headsets. | Slow per-frame SGD (4.39 s GPU / 843 s ARM CPU in Alkzir et al. 2026); omits ocular longitudinal chromatic aberration (LCA); and our code audit revealed two mathematical bugs in its public spherocylindrical Zernike helper (see below). |
| **2024 Software Compensation Review** | Literature survey (classical → learned) | Synthesized 20+ years of refractive pre-compensation approaches across monitors and HMDs. | Confirms gap between algorithmic simulation benchmarks and real-time ergonomic mobile deployment. |
| **Alkzir et al. (*J. Imaging* 2026) & PyOLimp** | Dual-input NNs (`USRNet-PC`, `DWDN-PC`, `KerUnc-PC`) + SCA-2023 | Proved `[0, 1]` display constraints must be enforced *inside* training/optimization, not post-hoc; showed divergence between quantitative metrics and subjective preferences. | **Critical caveats:** (1) Human studies only showed *simulated* retinal images to *normally sighted / corrected* judges — no uncorrected reading tests; (2) Current ARM CPU inference times are **118–641 s/frame** (GPU 0.98–2.49 s/frame), orders of magnitude above a 16.6 ms mobile 60 Hz frame budget; (3) `USRNet-PC` improved simulated MS-SSIM by only ~0.018–0.022 over classical bounded optimization (Montalto / Güzel). |

### Independent Audit Findings in Public Reference Implementations

Inspecting the MIT-licensed public repositories of **ChromaCorrect** (`complight/ChromaCorrect`) and **PyOLimp** (`pyolimp/pyolimp`) revealed specific modeling defects that ClearSight deliberately avoided:

1. **ChromaCorrect (`optical_aberration_generator.py`)**:
   - Used raw `spherical_power` ($S$) for Zernike defocus $C_2^0$ instead of the clinical **spherical equivalent** $M = S + C/2$, creating a spherical focus shift whenever cylinder $C \neq 0$.
   - Divided cylindrical Zernike coefficients $C_2^{\pm 2}$ by $8\sqrt{6}$ instead of $16\sqrt{6}$ when parameterized by pupil diameter $D$ (since $R^2 = D^2/4$ and $J_0 = -\frac{C}{2}\cos 2\alpha$, $\frac{J_0 R^2}{2\sqrt{6}} = \frac{-C\cos(2\alpha) D^2}{16\sqrt{6}}$), producing a **2× cylinder error**.
   - Did not include ocular longitudinal chromatic aberration (LCA) across wavelengths.
2. **PyOLimp (`olimp/simulate/psf_sca.py`)**:
   - Models ocular blur exclusively as a hard-edged geometric pillbox ellipse (`dist <= 1`), neglecting diffraction, wavefront interference, chromatic aberration, higher-order aberrations, and accommodation; hardcodes a 400 cm viewing distance; and divides by zero (`x_rot / a`, `y_rot / b`) if `sphere_dpt == 0` or `sphere_dpt + cylinder_dpt == 0`.

---

## 2. Celestia ClearSight Optical Physics & Assumptions

### Core Equations Implemented (`src/optics/`)

1. **Vertex-Distance Compensation (per principal meridian)**:
   $$F_{c,k} = \frac{F_{s,k}}{1 - d_v F_{s,k}}, \quad k \in \{1, 2\}, \quad d_v \text{ in meters (default } 0.012\text{ m)}$$
2. **Thibos Power Vectors (invariant to minus- vs. plus-cylinder notation)**:
   $$M_c = \frac{F_{c,1} + F_{c,2}}{2}, \quad J_{0,c} = \frac{F_{c,1} - F_{c,2}}{2}\cos(2\alpha), \quad J_{45,c} = \frac{F_{c,1} - F_{c,2}}{2}\sin(2\alpha)$$
3. **Unified Residual Ocular Error (Myopia, Hyperopia, Presbyopia, Astigmatism)**:
   $$\Delta P(\theta) = \underbrace{(-M_c + A - 1/z_d)}_{M_{\text{res}}} - J_{0,c}\cos(2\theta) - J_{45,c}\sin(2\theta)$$
   where viewing demand is $1/z_d$ ($\text{m}^{-1}$) and accommodation $A \in [0, A_{\max}]$ follows Hofstetter's empirical age average $A_{\max} = \max(0, 18.5 - 0.30 \cdot \text{age})$ or manual override. Positive $\Delta P$ denotes excess converging power (myopic blur); negative $\Delta P$ denotes insufficient converging power (hyperopic/presbyopic blur).
4. **OSA/ANSI Z80.28 Orthonormal Zernike Wavefront & Thibos LCA**:
   $$C_2^0(\lambda) = \frac{(M_{\text{res}} + \Delta P_{\text{LCA}}(\lambda)) R^2}{4\sqrt{3}}, \quad C_2^{+2} = \frac{J_{0,\text{res}} R^2}{2\sqrt{6}}, \quad C_2^{-2} = \frac{J_{45,\text{res}} R^2}{2\sqrt{6}}$$
   with Thibos (1992) / Marimont & Wandell (1994) dispersion:
   $$\Delta P_{\text{LCA}}(\lambda) = -\left[ D_{\text{Thibos}}(\lambda) - D_{\text{Thibos}}(555\text{ nm}) \right], \quad D_{\text{Thibos}}(\lambda_{\mu\text{m}}) = 1.7312 - \frac{0.63346}{\lambda_{\mu\text{m}} - 0.21410}$$
   yielding $+0.68\text{ D}$ excess myopic shift at blue ($464\text{ nm}$) and $-0.27\text{ D}$ hyperopic shift at red ($612\text{ nm}$) relative to $555\text{ nm}$ green—reproducing the clinical duochrome test. Extensible to 3rd/4th-order Zernike HOAs (coma, trefoil, primary spherical aberration, secondary astigmatism).
5. **Fraunhofer Wave-Optics PSF & Linear-Light Processing**:
   $$\text{PSF}(\theta_x, \theta_y; \lambda) \propto \left|\mathcal{F}\!\left\{ A(\rho)\exp\!\left(i\frac{2\pi}{\lambda} W(\rho, \theta; \lambda)\right) \right\}\right|^2$$
   with automatic pupil grid sizing and oversampling verified against the Nyquist phase-wrapping criterion $\max|\nabla \phi|\Delta u < \pi$. All convolution, pre-compensation, and retinal simulation operate strictly in **linear light** via exact IEC 61966-2-1 sRGB EOTF/OETF with reflect boundary padding.

### Documented Model Assumptions
- **Isoplanatic (shift-invariant) foveal PSF**: Models central reading gaze; peripheral off-axis aberrations are not modeled spatially.
- **Discrete RGB display primaries** ($612, 549, 464\text{ nm}$): Approximates continuous LED/OLED subpixel emission spectra; real wide-gamut OLED and LCD spectra differ slightly in bandwidth.
- **Static pupil & viewing geometry per frame**: Real eyes exhibit microfluctuations in accommodation (~0.1–0.3 D), pupillary hippus, and head-distance drift (investigated explicitly via our Parameter Mismatch Robustness Analyzer).
- **Monocular PSF optimization on a shared 2D display**: Binocular summation and rivalry are flagged analytically rather than neural-fused.

---

## 3. Verification & Validation Results

### 3.1 Analytical, Regression, Cross-Language & Live Browser/GPU Verification (`npm test` + `scripts/cross_validate_reference.py` + WebGL2 Parity)
- **37 / 37 Vitest analytical & scientific regression tests pass** (`tests/optics.test.ts`: 23 tests; `tests/algorithms.test.ts`: 14 tests):
  - 1D/2D FFT matches naive $O(N^2)$ DFT and satisfies Parseval's theorem to `< 1e-10`.
  - IEC 61966-2-1 sRGB EOTF/OETF and HPE LMS cone transforms round-trip accurately.
  - Vertex distance conversion matches clinical standard values ($-6.00\text{ D} \to -5.597\text{ D}$; $+6.00\text{ D} \to +6.466\text{ D}$ at 12 mm).
  - Minus $\leftrightarrow$ plus cylinder transposition preserves meridian power and Thibos power vectors identically.
  - OSA/ANSI Z80.28 Zernike basis verified orthonormal across 2nd, 3rd, and 4th orders; wavefront curvature matches $\frac{1}{2}\Delta P(\theta)r^2$ to `< 1e-10`.
  - **Symmetric subpixel oversampling & centring**: Verified zero centroid drift (`< 1e-6 px`) and zero chromatic misalignment across R, G, and B channels under even-factor oversampling (`oversample = 2`).
  - **PSF truncation, HOA Nyquist safety & reliability propagation**: Verified exact captured-energy fraction reporting (`capturedEnergyFraction`), `modelReliability` degradation under severe truncation, HOA-inclusive wavefront phase-step aliasing detection, and propagation of reliability diagnostics onto sensitivity sweep points and UI/CLI outputs.
  - **Complex OTF near-nulls vs. asymmetric phase rotation**: Verified Hopkins/Bessel zero-crossing agreement for defocus, zero false nulls on Gaussian approximation, and independent detection of asymmetric coma phase rotation (`Re(OTF) < 0`) vs. true complex nulls (`|OTF| < 0.045`).
  - **Production reflect-padded-and-cropped convolution & adjoint**: Verified `<convolvePlaneFft(x, K), y> == <x, convolvePlaneReflectAdjoint(y, K)>` and pixel-exact agreement (`< 1e-5`) with direct spatial reflect-padded convolution on asymmetric kernels.
  - **Exact Euclidean reflect-box projection (`projectReflectBoxInPlace`)**: Verified idempotence (`< 1e-14`), exact convex variational optimality inequality $\langle v - \Pi_{\mathcal{C}}(v),\, y - \Pi_{\mathcal{C}}(v) \rangle \le 10^{-11}$ across arbitrary feasible reflect-padded signals $y = R(x) \in \mathcal{C}$, and strictly lower $L_2$ distance than naive halo overwriting.
  - **Asymmetric FIR convolution correctness**: Verified that true spatial convolution cancels vertical coma centroid shift and outperforms cross-correlation under asymmetric coma (`Z(3, -1)`).
  - **Complete 2-block ADMM residual decay & independent spatial PGD comparison**: Verified both complete primal residual ($\sqrt{(\|X-Z\|_2^2 + \|\nabla X - W\|_2^2)/(3N)}$) and complete dual residual ($\|\rho_Z \Delta Z + \rho_W \nabla^T \Delta W\|_2 / \sqrt{N}$) strictly decrease across `10 → 30 → 60` iterations, that post-processed objective diagnostics accurately describe returned outputs, and that `bounded-tv-admm` agrees within `< 1%` on the interior reflect-padded TV objective against an independent spatial Projected Gradient Descent solver.
  - **Exact identity at `strength = 0`**: Verified `max|alg(src, strength=0) - src| === 0` across all 9 algorithms and `CompactInverseKernel.isIdentity === true` at `strength = 0`.
  - **Calibration, psychophysics & schema hygiene**: Verified exact residual defocus across both myopic (`+M_res`) and hyperopic/presbyopic (`-M_res`) calibration sweeps, **40/40 unique strictly 60-character** standardized reading sentences, 4AFC Landolt C exact binomial chance rate (`1.5625%` at ≥4/5 i.i.d. uniform draws) + ceiling/floor/incomplete censoring + display-limited `actualLogMar` scoring, published **Calabrèse et al. (2016, PMC5369600) ACC (`0.4–1.3 logMAR at 40 cm`)** gating vs. ClearSight's experimental speed index, and `localStorage` sanitization against malformed/NaN payloads.
- **22 / 22 independent pure-Python end-to-end cross-validation checks** (`scripts/cross_validate_reference.py`) pass:
  - 15/15 scalar optical & psychophysical equations match to `0.00e+00`.
  - Full 2D Fraunhofer wave-optics PSF (defocus + astigmatism + coma) matches to `7.21e-10` max pixel error (`Strehl err = 1.39e-17`, `capturedEnergy err = 6.11e-15`).
  - Full 2D reflect-padded convolution (`2.97e-08`) and exact adjoint (`6.73e-08`) match pixel-for-pixel.
  - Exact Euclidean reflect-box projection $\Pi_{\mathcal{C}}$ matches pure Python to `0.00e+00` (`tol 1e-12`).
  - Independent pure-Python interior-only PGD vs. TypeScript padded reflect-consistent `bounded-tv-admm` agrees within `0.66%` relative objective gap (`Init = 3.9859`, `Py-PGD = 3.2383`, `TS-ADMM = 3.2645`, reflecting the documented border-multiplicity difference between the padded reflect-consistent and interior-only objectives).
- **Live Browser & Hardware WebGL2 GPU Parity Verification** (`src/gpu/verifyWebglParity.ts`, verified in Chromium on Apple M1 Pro ANGLE Metal):
  - `strength = 0, blend = 1.0` GPU readback vs. source: **`0 / 255` max byte error** (exact identity, bypassing `softKnee`).
  - `blend = 0.0` GPU readback vs. source: **`0 / 255` max byte error**.
  - Asymmetric vertical coma (`c3m1 = 0.55`) GPU vs. CPU `runRealtimeFirPrecompensation`: **`1 / 255` max byte error** (mean `0.013 / 255`, vertical bar centroid difference `0.0000 px`).
  - Unclipped MNREAD sentence canvas on `390 px` narrow viewport at `+0.70 logMAR`: backing width `580 px` (`scroll = true`, `clipped = false`, rightmost text ink intact before margin).
  - Display-limited Landolt C at low PPD (`35 px/deg`, nominal `-0.15 logMAR`): `displayLimited = true`, scored at `0.31 actual logMAR`.
- **Automated CI** (`.github/workflows/ci.yml`) runs `npm ci`, `npm run build`, `npm test`, `python3 scripts/cross_validate_reference.py`, `npm run benchmark`, and `npm run test:e2e` on every PR and push.

### 3.2 Reproducible Multi-Stimulus Benchmark Results (`npm run benchmark`)

Averaged across **3 diverse stimulus archetypes** (High-Contrast Text & Digits, Multi-Axis Resolution Bars, and Continuous-Tone Natural Gradient/Texture) at `128×128` linear light under identical **Wave-Optics Polychromatic LCA** degradation (`110 PPI`, `65×65` max PSF support, PSF captured energy `99.7%–100.0%`, `reliable`):

#### Mild Myopia (−2.25 D at 70 cm | Residual M = +0.76 D | Blur = 10.5′ / 9.2 px | 1st OTF null = 8.3 cpd)
| Algorithm | PSNR (dB) | Retinal SSIM | CSF Fidelity | Edge Recovery | Contrast | Ringing | Clip % | CPU Time (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (Unmodified)** | 16.69 | 0.4538 | 0.2650 | 21.4% | 44.3% | 0.38% | 0.0% | 0.0 |
| **TV-ADMM (Montalto/HQS-inspired)** | **17.12** | 0.5300 | 0.2913 | 28.3% | 43.7% | 1.34% | 27.5% | 312.4 |
| **CSF-ADMM (ClearSight)** | 16.84 | 0.4937 | 0.2854 | 26.4% | 45.2% | 1.18% | 18.1% | 423.8 |
| **RT-FIR (15×15 Conv. Shader)** | 16.78 | 0.5291 | **0.2939** | 28.9% | 46.8% | 1.16% | 15.6% | 46.8 *(CPU ref)* |
| **Wiener-Clip** | 16.83 | **0.5451** | 0.2907 | 28.9% | 42.1% | 2.13% | 26.3% | 25.7 |
| **Unsharp Mask (Baseline)** | 16.73 | 0.4710 | 0.2763 | 24.5% | 45.1% | 0.21% | 37.6% | 4.6 |
| **High-Contrast (Baseline)** | 15.61 | 0.4579 | 0.2651 | 26.0% | 53.7% | 0.73% | 67.4% | 0.9 |
| **Ji-Inspired Tone-Map** | 16.12 | 0.5352 | 0.2585 | 30.4% | 41.0% | 4.83% | 0.0% | 28.2 |
| **Wiener-Lin (Alonso-inspired)** | 14.04 | 0.4984 | 0.2227 | 14.2% | 19.5% | 6.86% | 0.0% | 26.1 |

#### Regular Astigmatism (0.00 / −1.75 × 180° at 55 cm | Residual J₀ = −0.86 D | Blur = 11.8′ / 8.2 px | 1st OTF null = 6.5 cpd)
| Algorithm | PSNR (dB) | Retinal SSIM | CSF Fidelity | Edge Recovery | Contrast | Ringing | Clip % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (Unmodified)** | 17.27 | 0.4659 | 0.2886 | 24.0% | 45.9% | 0.28% | 0.0% |
| **TV-ADMM** | **17.70** | 0.5339 | 0.3117 | 29.9% | 44.8% | 1.28% | 21.9% |
| **CSF-ADMM** | 17.42 | 0.5146 | 0.3082 | 29.2% | 45.9% | 1.16% | 17.1% |
| **RT-FIR (15×15 Conv. Shader)** | 17.11 | 0.5065 | 0.3106 | **37.8%** | **54.4%** | 0.97% | 17.2% |
| **Wiener-Clip** | 17.30 | **0.5443** | **0.3134** | 29.7% | 42.6% | 2.11% | 22.6% |
| **Unsharp Mask (Baseline)** | 17.38 | 0.4835 | 0.2971 | 28.0% | 46.9% | 0.20% | 37.6% |

#### Moderate Myopia (−3.50 D at 60 cm | Residual M = +1.69 D | Blur = 24.4′ / 18.5 px | 1st OTF null = 3.2 cpd | Challenging)
| Algorithm | PSNR (dB) | Retinal SSIM | CSF Fidelity | Edge Recovery | Contrast | Ringing | Clip % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (Unmodified)** | 15.55 | 0.3955 | 0.2378 | 12.4% | 36.2% | 1.20% | 0.0% |
| **TV-ADMM** | **16.09** | 0.4253 | 0.2582 | **16.9%** | 38.2% | 1.81% | 23.4% |
| **CSF-ADMM** | 15.92 | 0.4194 | 0.2563 | 16.2% | 38.1% | 1.81% | 16.6% |
| **RT-FIR (15×15 Conv. Shader)** | 15.05 | 0.3923 | 0.2340 | 8.5% | 30.9% | 2.39% | 12.6% |
| **Unsharp Mask (Baseline)** | 15.51 | 0.3991 | 0.2366 | 13.1% | 35.9% | 0.92% | 37.6% |

*(Full 6-condition × 3-stimulus results including Presbyopia, Hyperopia, and Combined Myopic Astigmatism + Presbyopia + Coma/Spherical HOA are reproducible via `npm run benchmark`. Note that `Wiener-Clip` can score slightly higher in raw SSIM while roughly doubling ringing overshoot compared to bounded ADMM, underscoring why no single simulated metric captures visual comfort.)*

### Key Evidence-Driven Takeaways
1. **Bounded optimization consistently balances fidelity and ringing better than post-hoc tone mapping**: Both `TV-ADMM` and `CSF-ADMM` beat `Original`, `Unsharp Mask`, `High-Contrast`, `Wiener-Lin`, and `Ji-ToneMap` in PSNR/CSF-Fidelity while keeping ringing roughly half that of `Wiener-Clip` (`1.03–1.81%` vs. `1.79–2.85%`).
2. **Honest trade-off between `TV-ADMM` and `CSF-ADMM`**: Unweighted `TV-ADMM` achieves slightly higher raw pixel PSNR/SSIM (+0.005 to +0.036 SSIM), whereas `CSF-ADMM` achieves comparable Barten CSF fidelity with **~15–34% lower display clipping** and cleaner achromatic text appearance by damping polychromatic RGB fringing on grayscale strokes. Neither should be assumed superior for real human reading without human testing.
3. **Critical support boundary for real-time mobile shaders (`RT-FIR`)**: When the optical blur diameter fits inside the compact spatial kernel (`blurDiameterPx <= 15 px`, e.g., Mild Myopia, Hyperopia, Presbyopia at 40 cm, Regular Astigmatism, Combined), the 15×15 spatial convolution shader delivers strong edge recovery (`27.0%–44.5%` across the 3-stimulus average; desktop isolated draw `< 0.10 ms`, upload+draw `~0.10–0.40 ms` on Apple M1 Pro — not yet measured on Android mobile hardware). Once the blur circle exceeds kernel support (`18.5 px` in Moderate Myopia), `RT-FIR` degrades sharply (`8.5%` vs. `12.4%` Original), cleanly defining the architectural ceiling of single-pass compact spatial filters.
4. **Personalization beats generic sharpening most strongly on astigmatism**: Non-personalized `Unsharp Mask` cannot invert directional OTF asymmetry, trailing personalized filters by 2–10 percentage points in edge recovery on regular and combined astigmatism.
5. **Fundamental ceiling above ~1.5–2.0 D residual blur**: Once the first OTF zero crossing drops below ~4 cpd (inside the primary reading band), *every* 2D optical pre-compensation method yields diminishing returns (edge recovery stays ~16–17% vs. 12.4% unmodified). In that regime, magnification, bolder typography, positive polarity, or corrective lenses offer substantially greater real accessibility benefit.

---

## 4. Known Limitations & Open Questions

1. **No clinical human trial yet**: This initial prototype provides the psychophysical testing instruments (Landolt C + MNREAD + local export), but formal multi-participant uncorrected human studies across age/prescription cohorts remain future work.
2. **Semantic digit safety under aggressive boost**: Strong inversion near OTF nulls can distort closed loops (`6`, `8`, `9`, `0`) if headroom is too small or regularization too weak; real-world deployments should cap boost conservatively and prefer typographic enlargement on high-stakes numeric fields.
3. **Binocular anisometropia**: Single-screen 2D pre-compensation cannot simultaneously match divergent OD/OS optical states without stereoscopy or eye-specific optics.
4. **Head movement & viewing-distance drift**: Even a 10–15 cm shift changes vergence demand by 0.3–0.6 D; real-time mobile use will benefit from optional low-power viewing-distance estimation (e.g., front-camera face scale or ambient-light pupil proxy, kept strictly on-device).

---

## 5. HiDPI Physical-Scale Invariance, Extended-Range HDR & WebGPU Compute Verification

### 5.1 HiDPI Physical-Scale Invariance (`pixelScale = renderScale`)
Previews render at `devicePixelRatio`-snapped quarter-steps (`renderScale` in `[1, 2]`, e.g., `896×672` backing pixels inside exact `448×336` CSS pixel boxes) while scaling `displayPpi` by `renderScale` so angular spatial frequencies (cpd) stay physically invariant. To ensure pre-compensation regularizers do not drift with backing pixel density:

- **Bounded TV-ADMM / CSF-ADMM (`boundedAdmm.ts`, `webgpuOpticalEngine.ts`)**: For grid refinement factor $s = \text{pixelScale}$, the discrete $L_2$ data sum scales as $s^2$ while discrete total variation scales as $s$, so $\lambda_{\text{TV}}(s) = s \cdot \lambda_{\text{TV}}(1)$ and $\rho_W(s) = s^2 \cdot \rho_W(1)$ preserve the continuous variational objective (reducing bit-identically at $s = 1$).
- **Compact FIR (`realtimeKernel.ts`, `webglFilter.ts`, `webgpuOpticalEngine.ts`)**: Tap count scales via `resolveScaledFirSize(15, s)` (`15×15` at `1×`, `29×29` at `2×`, WebGL2 shader loop ceiling `31`), and discrete Laplacian smoothness scales by $s^2$.
- **Wiener / Ji Tone-Map / Unsharp Mask**: Discrete Laplacian `smoothGamma` scales by $s^2$; conventional unsharp-mask `unsharpSigmaPx` scales by $s$.
- **Canonical Metric Resolution (`evaluateCanonicalRetinalMetrics`)**: Both CPU and WebGPU backends resample HiDPI linear outputs to canonical CSS dimensions before computing SSIM, PSNR, Sobel gradient recovery, CSF-weighted error, and ringing overshoot, preventing resolution-induced metric divergence between CPU and GPU paths.

### 5.2 Extended-Range HDR (`[0, H]`), Honest Provenance & Non-Clamping Metrics
- **Upper Radiance Bounds & Provenance (`src/gpu/hdrDisplay.ts`)**: All 9 algorithms and retinal simulation generalize cleanly from `[0, 1]` to `[0, H]`. Because browsers cannot directly measure physical panel nits (and draft `hdrHeadroom` properties differ between log2 stops and linear multipliers across vendors), `readLinearScreenHeadroom` reads only `ScreenDetailed.highDynamicRangeHeadroom >= 1.0` and floors to `0.05×` steps (`clampHdrHeadroom(..., 'floor')`) so rounding never exceeds an OS-reported ceiling. Explicitly OS-reported `1.0×` headroom stays strictly at `1.0× SDR` (never falling back to the `2.0×` unverified estimate). When an HDR display does not expose numeric headroom, `resolveEffectiveHdrState` defaults conservatively to `2.0×` (`'unverified-estimate'`, never `8.0×`) and explicitly distinguishes `'sdr'`, `'os-reported'`, `'unverified-estimate'`, `'user-requested'`, and `'simulated-on-sdr'`.
- **Presentation Cascade & Runtime Fallback (`src/ui/components/HdrCanvas.tsx`)**: Tier-1 WebGPU `rgba16float` (`toneMapping: { mode: 'extended' }`, guarded by `pushErrorScope`/`popErrorScope` for async validation/OOM/internal errors) → Tier-2 WebGL2 `RGBA16F` (`alpha: true`, `EXT_color_buffer_float`/`half_float`, exact integer `int(gl_FragCoord.y)` row mapping verified to `0.0e+0` error by `verifyWebGl2HdrRowMapping()`) → Tier-3 SDR 2D canvas. Backend lifecycle generation refs prevent per-frame effect cleanups from dropping late `device.lost` or `webglcontextlost` callbacks, and falling back to `sdr-2d` clears both HDR presentation and SDR simulation flags so computed radiance strictly resets to `1.0×` SDR.
- **Unclamped Extended-Range Retinal Metrics (`src/metrics/metrics.ts`)**: `toPerceptualLuminance` and `computePerceptualPsnr` evaluate via unclamped `linearToExtendedSrgb` (bit-identical to IEC 61966-2-1 sRGB on `[0, 1]`, while honestly penalizing `> 1.0` HDR retinal overshoots in PSNR, SSIM, CSF error, and `ringingOvershootIndex` alongside `retinalPeakRadiance` and `retinalHdrFraction`).
- **Experimental Consistency**: Optical Lab benchmarks and mismatch sensitivity sweeps propagate and label the active `maxDisplayRadiance`, while Calibration tiles and Readability Lab trials standardize on `SDR 1.0× [0, 1]` (recorded as `dynamicRangeMode: 'sdr-1.0x'` in each frozen `TrialRunSnapshot`) with an explicit notice whenever HDR preview headroom is active.

### 5.3 WebGPU Compute Engine Parity & Unresolved Limitations
- **Verified Hardware Parity & Startup Self-Check Gate (`src/gpu/webgpuOpticalEngine.ts`)**: Before automatic WebGPU selection is enabled on any host, `WebGpuOpticalEngine.create()` rejects CPU-emulated software fallback adapters (`isSoftwareWebGpuAdapter`, e.g., SwiftShader/llvmpipe, which run 2D FFT ADMM shaders far slower than ClearSight's multi-worker CPU path) and runs a live `pushErrorScope`-guarded micro-parity check against the CPU reference (HDR `2.0×` CSF-ADMM + asymmetric coma RT-FIR), falling back to the CPU Web Worker if any pixel, linear HDR buffer, diagnostic, or async GPU error fails. Explicit parity verification (`runWebGpuParityVerification`, exercised in CI by Playwright's dedicated `webgpu-parity` project) permits software fallback adapters so all 13 automated browser parity checks (`CSF-ADMM SDR 1×`, `CSF-ADMM HDR 4×`, `CSF-ADMM HiDPI 2×`, `CSF-ADMM Strength 0 Identity`, `TV-ADMM SDR 1× + Diagnostics`, `RT-FIR Asymmetric Coma 1× & HiDPI 2×`, `Legibility ADMM ±0.125 D Ensemble 1×`, `Legibility ADMM HiDPI 2×`, `Legibility ADMM HDR 2× (low strength blend)`, `Legibility-RT Polychromatic ±0.25 D Ensemble 1×`, `Wiener-Clipped SDR 1×`, and `Fellow-Eye Anisometropia (Mismatched FFT)`) strictly execute and enforce all linear HDR and fellow-eye buffers, complete ADMM objectives/residuals, and finite outputs. When anisometropic fellow-eye padded FFT dimensions differ from the primary eye, fellow-eye retinal simulation transparently falls back to exact CPU reflect-padded convolution (`simulateRetinalImage`) rather than omitting output.
- **Documented Limitations**:
  1. Software in a browser cannot independently measure physical panel emission nits, ambient glare, or OS compositor tone-mapping knees above SDR white; HDR headroom values remain OS-reported, estimated, or user-requested ceilings rather than radiometrically verified emission.
  2. In-SRAM radix-2 WebGPU FFT is capped at `1024×1024` padded buffers (and subject to `device.limits.maxStorageBufferBindingSize`); extreme blur kernels exceeding `1024` padded FFT dimensions transparently fall back to the CPU Web Worker with an explicit fallback note.
  3. Simulated HDR PSNR/SSIM/CSF improvements do not establish clinical efficacy or real human reading speed gains without controlled uncorrected human trials.

---

## 6. Compensation Effectiveness Re-Evaluation (letter-acuity observer)

The pixel-fidelity benchmark above measures how closely the simulated retina matches the *original* image. It does not measure whether text is *legible*, and it never evaluates mismatch, in-focus ("with glasses") viewing or colour fringes. [COMPENSATION_EFFECTIVENESS.md](COMPENSATION_EFFECTIVENESS.md) re-evaluates every method with a validated 10-AFC Sloan letter-acuity observer. That study changes several conclusions above:

- **Takeaway 2 (chroma damping).** Damping removes only part of the fringes. CSF-ADMM still leaves p99 Oklab chroma of 0.03–0.15 on grey text, and the fringes are yellow and blue. The new `clearsight-legibility` default solves luminance only and is exactly achromatic.
- **Takeaway 3 (fixed-size FIR).** The fixed 15-tap FIR boundary is confirmed by the observer: acuity is ≥ 1.1 logMAR at 1.5 D. The new `legibility-realtime` tier therefore sizes its FIR from the blur footprint (15–29 taps).
- **Small gains.** These are explained by an unattainable target contrast and per-channel solving, not only by OTF nulls. The predicted human-relevant gains are modest: 0.05–0.15 logMAR at 1–1.5 D for the shipped design. They remain unverified in people.

## 7. Highest-Value Next Research Directions

1. **Controlled Uncorrected Human Reading Study**: Recruit myopic, hyperopic, presbyopic, and astigmatic participants using the ClearSight Readability Lab (blinded Landolt C + MNREAD) to measure true delta in Reading Acuity, Critical Print Size, Maximum Reading Speed, and visual fatigue vs. magnification and bold typography.
2. **Camera–Display Optical Bench Validation**: Photograph pre-compensated stimuli on real OLED/LCD smartphones through calibrated trial lenses and aperture stops to measure physical contrast, subpixel Pentile effects, and spectral LCA accuracy against simulation.
3. **Content-Aware Hybrid Accessibility Pipeline**: Combine semantic UI-tree awareness (e.g., Android `AccessibilityNodeInfo` text bounds + positive polarity + gentle bolding/spacing) with conservative real-time optical pre-compensation for icons/images/fixed-layout text.
4. **Multi-Scale / Distilled Mobile GPU Solvers**: Investigate 2-level pyramid GPU HQS/ADMM shaders or ultra-lightweight quantized neural filters (`< 100k` params, running in `< 4 ms` on mobile Adreno/Mali GPUs via Vulkan/NNAPI) to bridge the gap beyond 15 px blur diameters.
