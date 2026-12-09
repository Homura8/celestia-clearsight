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

### 3.1 Analytical & Software Verification (`npm test` + `scripts/cross_validate_reference.py`)
- **21 / 21 Vitest unit & physics tests pass** (`tests/optics.test.ts`, `tests/algorithms.test.ts`):
  - 1D/2D FFT matches naive $O(N^2)$ DFT and satisfies Parseval's theorem to `< 1e-10`.
  - IEC 61966-2-1 sRGB EOTF/OETF and HPE LMS cone transforms round-trip accurately.
  - Vertex distance conversion matches clinical standard values ($-6.00\text{ D} \to -5.597\text{ D}$; $+6.00\text{ D} \to +6.466\text{ D}$ at 12 mm).
  - Minus $\leftrightarrow$ plus cylinder transposition preserves meridian power and Thibos power vectors identically.
  - OSA/ANSI Z80.28 Zernike basis verified orthonormal across 2nd, 3rd, and 4th orders; wavefront curvature matches $\frac{1}{2}\Delta P(\theta)r^2$ to `< 1e-10`.
  - Diffraction-limited wave-optics MTF matches analytical circular-aperture MTF $\frac{2}{\pi}(\arccos u/u_c - \dots)$ with Strehl ratio `> 0.98`.
  - Defocused wave-optics first OTF zero crossing agrees with the analytical Hopkins/Bessel prediction ($u_0 \approx \frac{1.22}{D|\Delta P|}$) while confirming that Gaussian blur falsely reports zero phase reversal.
  - Astigmatic Sturm focal lines orient accurately at $180^\circ$, $90^\circ$, and $45^\circ$.
  - Duochrome LCA ordering verified: myopia blurs blue more than red; hyperopia/presbyopia blurs red more than blue.
  - Exact convolution adjoint identity $\langle K*x, y\rangle = \langle x, K^\top * y\rangle$ verified.
  - Every algorithm output verified strictly finite and physically bounded in `[0, 1]` across emmetropia (`0 D`), moderate error, extreme `-8 D / -2 D`, flat black, and flat white edge cases.
  - MNREAD Reading Acuity (RA), Maximum Reading Speed (MRS), Critical Print Size (CPS), and viewing-distance correction verified against University of Minnesota formulas.
- **15 / 15 independent Python cross-validation checks** (`scripts/cross_validate_reference.py`) matched TypeScript outputs to **`0.00e+00`** absolute error.
- **End-to-end live browser QA** verified all 5 workspaces, Web Worker computation, live WebGL2 GPU shader (`< 0.10 ms/frame`, 60+ fps capable on Apple Silicon Metal), desktop & `390×844` mobile responsive layouts, with **0 console or runtime errors**.

### 3.2 Reproducible Simulated Benchmark Results (`npm run benchmark`)

Evaluated on a standardized `128×128` linear-light composite stimulus (letter strokes, multi-frequency vertical/horizontal resolution bars, colored UI badge, and smooth gradient) under identical **Wave-Optics Polychromatic LCA** degradation (`110 PPI`, default algorithm parameters):

#### Mild Myopia (−2.25 D at 70 cm | Residual M = +0.76 D | Blur = 10.5′ / 9.2 px | 1st OTF null = 9.1 cpd | Favorable)
| Algorithm | PSNR (dB) | Retinal SSIM | CSF Fidelity | Edge Recovery | Contrast | Ringing | Clip % | CPU Time (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (Unmodified)** | 13.66 | 0.5162 | 0.1814 | 21.9% | 37.1% | 0.81% | 0.0% | 0.0 |
| **TV-ADMM (Montalto/HQS)** | **14.26** | **0.5838** | **0.2023** | **29.2%** | 40.0% | 2.06% | 29.2% | 267.1 |
| **CSF-ADMM (ClearSight)** | 14.06 | 0.5637 | 0.2012 | 28.8% | 39.7% | 2.16% | 23.5% | 323.9 |
| **RT-FIR (15×15 GPU Shader)** | 13.95 | 0.5567 | 0.1965 | 27.2% | 40.6% | 1.89% | 16.0% | 53.4 *(CPU ref)* |
| **Wiener-Clip** | 14.05 | 0.5789 | 0.1951 | 26.0% | 35.4% | 3.52% | 22.9% | 26.8 |
| **Unsharp Mask (Baseline)** | 13.58 | 0.5460 | 0.1819 | 24.7% | 42.0% | 0.51% | 43.3% | 6.9 |
| **High-Contrast (Baseline)** | 13.53 | 0.5259 | 0.1768 | 24.3% | 41.4% | 1.09% | 83.5% | 1.6 |
| **Ji Tone-Map** | 12.80 | 0.5258 | 0.1532 | 21.3% | 30.6% | 8.30% | 0.0% | 29.6 |
| **Wiener-Lin (Alonso/Huang)** | 11.76 | 0.4517 | 0.1353 | 6.8% | 8.3% | 10.23% | 0.0% | 28.3 |

#### Regular Astigmatism (0.00 / −1.75 × 180° at 55 cm | Residual J₀ = −0.86 D | Blur = 11.8′ / 8.2 px | 1st OTF null = 6.8 cpd)
| Algorithm | PSNR (dB) | Retinal SSIM | CSF Fidelity | Edge Recovery | Contrast | Ringing | Clip % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (Unmodified)** | 14.22 | 0.5450 | 0.2036 | 24.2% | 39.1% | 0.59% | 0.0% |
| **TV-ADMM (Montalto/HQS)** | **14.87** | **0.6058** | 0.2239 | 32.2% | 41.6% | 1.97% | 25.2% |
| **CSF-ADMM (ClearSight)** | 14.47 | 0.5897 | 0.2229 | 32.0% | 42.0% | 2.11% | 20.8% |
| **RT-FIR (15×15 GPU Shader)** | 14.47 | 0.5746 | **0.2246** | **38.8%** | **51.1%** | 1.85% | 21.2% |
| **Unsharp Mask (Baseline)** | 14.14 | 0.5702 | 0.2044 | 27.8% | 44.5% | 0.49% | 43.3% |

#### Moderate Myopia (−3.50 D at 60 cm | Residual M = +1.69 D | Blur = 24.4′ / 18.5 px | 1st OTF null = 3.5 cpd | Challenging)
| Algorithm | PSNR (dB) | Retinal SSIM | CSF Fidelity | Edge Recovery | Contrast | Ringing | Clip % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original (Unmodified)** | 12.77 | 0.3505 | 0.1668 | 10.9% | 26.9% | 2.53% | 0.0% |
| **TV-ADMM (Montalto/HQS)** | **13.29** | 0.3892 | **0.1804** | **15.3%** | **30.5%** | 3.34% | 35.6% |
| **CSF-ADMM (ClearSight)** | 13.16 | 0.3872 | 0.1793 | 14.4% | 27.9% | 3.68% | 29.1% |
| **RT-FIR (15×15 GPU Shader)** | 12.64 | 0.3781 | 0.1696 | 7.1% | 20.8% | 4.18% | 10.7% |
| **Unsharp Mask (Baseline)** | 12.69 | 0.3511 | 0.1658 | 11.4% | 30.0% | 2.10% | 43.3% |

*(Full 6-condition results including Presbyopia, Hyperopia, and Combined Myopic Astigmatism + Presbyopia + HOA are reproducible at any time via `npm run benchmark`.)*

### Key Evidence-Driven Takeaways
1. **Bounded optimization consistently outperforms post-hoc tone mapping**: Both `TV-ADMM` and `CSF-ADMM` outperform `Original`, `Unsharp Mask`, `High-Contrast`, `Wiener-Lin`, and `Ji-ToneMap` across all 6 tested refractive regimes.
2. **Honest trade-off between `TV-ADMM` and `CSF-ADMM`**: Unweighted `TV-ADMM` achieves slightly higher raw pixel PSNR/SSIM (+0.002 to +0.020 SSIM), whereas `CSF-ADMM` achieves comparable Barten CSF fidelity with **~15–20% lower display clipping** and cleaner achromatic text appearance by damping polychromatic RGB fringing on grayscale strokes. Neither should be assumed superior for real human reading without human testing.
3. **Critical support boundary for real-time mobile shaders (`RT-FIR`)**: When the optical blur diameter fits inside the compact spatial kernel (`blurDiameterPx <= 15 px`, e.g., Mild Myopia, Hyperopia, Presbyopia at 40 cm, Regular Astigmatism, Combined), the 15×15 GPU shader delivers strong edge recovery (25.6%–39.5%) at `< 0.10 ms/frame` on GPU. Once the blur circle exceeds kernel support (`18.5 px` in Moderate Myopia), `RT-FIR` degrades sharply (`7.1%` vs. `10.9%` Original), cleanly defining the architectural ceiling of single-pass compact spatial filters.
4. **Personalization beats generic sharpening most strongly on astigmatism**: Non-personalized `Unsharp Mask` cannot invert directional OTF asymmetry, trailing personalized filters by 4–11 percentage points in edge recovery on regular and combined astigmatism.
5. **Fundamental ceiling above ~1.5–2.0 D residual blur**: Once the first OTF zero crossing drops below ~4 cpd (inside the primary reading band), *every* 2D optical pre-compensation method yields diminishing returns (edge recovery stays ~14–15% vs. 11% unmodified). In that regime, magnification, bolder typography, positive polarity, or corrective lenses offer substantially greater real accessibility benefit.

---

## 4. Known Limitations & Open Questions

1. **No clinical human trial yet**: This initial prototype provides the psychophysical testing instruments (Landolt C + MNREAD + local export), but formal multi-participant uncorrected human studies across age/prescription cohorts remain future work.
2. **Semantic digit safety under aggressive boost**: Strong inversion near OTF nulls can distort closed loops (`6`, `8`, `9`, `0`) if headroom is too small or regularization too weak; real-world deployments should cap boost conservatively and prefer typographic enlargement on high-stakes numeric fields.
3. **Binocular anisometropia**: Single-screen 2D pre-compensation cannot simultaneously match divergent OD/OS optical states without stereoscopy or eye-specific optics.
4. **Head movement & viewing-distance drift**: Even a 10–15 cm shift changes vergence demand by 0.3–0.6 D; real-time mobile use will benefit from optional low-power viewing-distance estimation (e.g., front-camera face scale or ambient-light pupil proxy, kept strictly on-device).

---

## 5. Highest-Value Next Research Directions

1. **Controlled Uncorrected Human Reading Study**: Recruit myopic, hyperopic, presbyopic, and astigmatic participants using the ClearSight Readability Lab (blinded Landolt C + MNREAD) to measure true delta in Reading Acuity, Critical Print Size, Maximum Reading Speed, and visual fatigue vs. magnification and bold typography.
2. **Camera–Display Optical Bench Validation**: Photograph pre-compensated stimuli on real OLED/LCD smartphones through calibrated trial lenses and aperture stops to measure physical contrast, subpixel Pentile effects, and spectral LCA accuracy against simulation.
3. **Content-Aware Hybrid Accessibility Pipeline**: Combine semantic UI-tree awareness (e.g., Android `AccessibilityNodeInfo` text bounds + positive polarity + gentle bolding/spacing) with conservative real-time optical pre-compensation for icons/images/fixed-layout text.
4. **Multi-Scale / Distilled Mobile GPU Solvers**: Investigate 2-level pyramid GPU HQS/ADMM shaders or ultra-lightweight quantized neural filters (`< 100k` params, running in `< 4 ms` on mobile Adreno/Mali GPUs via Vulkan/NNAPI) to bridge the gap beyond 15 px blur diameters.
