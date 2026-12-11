# Celestia ClearSight

> **Experimental Accessibility Research Prototype:** Celestia ClearSight is an experimental computational vision accessibility application and optical research lab. It is **not** a medical device, does not diagnose or treat ocular conditions, and does **not** replace prescribed eyeglasses, contact lenses, or professional eye care. All prescriptions, screenshots, uploaded images, and reading-test records remain strictly local in your browser.

**Celestia ClearSight** investigates whether personalised, software-only optical pre-compensation on ordinary consumer displays can genuinely improve readability for people with refractive and focusing impairments—covering **myopia**, **hyperopia**, **presbyopia**, **regular astigmatism**, and their **combinations**—and honestly compares optical pre-compensation against conventional accessibility adaptations (magnification, bold/wider typography, positive polarity, high contrast, and unsharp masking) before investing in a real-time Android accessibility filter.

Designed around **Celestia Design Language v4.0** (*Frosted Observatory · Luminous Silk Glass*) adapted for pre-compensation legibility, ClearSight welcomes everyday visitors with an approachable **Consumer Experience** (plain-language focus presets, live 1:1 direct comparison, and interactive calibration) while preserving every advanced workspace, algorithm, and diagnostic inside the **ClearSight Optical Lab**.

---

## Quick Start (Reproducible Setup)

**Requirements:** Node.js ≥ 20 (tested on Node v26 / npm 12) and Python 3 (optional, for independent analytical cross-validation).

```bash
# 1. Install dependencies
npm install

# 2. Launch Celestia ClearSight (Consumer Experience + Optical Lab)
npm run dev

# 3. Run the analytical physics, scientific & letter-acuity observer regression unit tests (69 tests)
npm test

# 4. Run the independent Python end-to-end cross-validation (22 checks: equations, 2D PSF, conv/adjoint, reflect-box projection, PGD vs ADMM)
python3 scripts/cross_validate_reference.py

# 5. Typecheck and build production bundle
npm run build

# 6. Run the automated Playwright browser regression suite (9 tests: presets/state sync, comparison/curtain, physical canvas geometry, split view, calibration provenance, 390px mobile, WebGL2 GPU parity)
npm run test:e2e

# 7. Run the reproducible 3-stimulus × 6-condition optical (pixel-fidelity) benchmark across all 11 algorithms
npm run benchmark

# 8. Run the compensation-effectiveness study for one condition (simulated letter-acuity observer; see docs/COMPENSATION_EFFECTIVENESS.md)
npm run study:effectiveness -- desk-myopia-1.0 --quick
# (held-out validation: npm run study:effectiveness -- ho-desk-myopia-2.0 --heldout --quick)
```

---

## What ClearSight Optical Lab Includes

### 1. Physically Grounded Optical Engine (`src/optics/`)
- **Clinical Prescription & Accommodation (`prescription.ts`)**:
  - Minus- and plus-cylinder clinical transposition.
  - Independent per-meridian vertex-distance conversion ($F_c = F_s / (1 - d_v F_s)$) from spectacle plane to corneal/entrance-pupil plane.
  - Thibos power vectors $(M, J_0, J_{45})$ and blur strength $B = \sqrt{M^2 + J_0^2 + J_{45}^2}$.
  - Unified residual refractive error $\Delta P(\theta) = -F_c(\theta) + A - 1/z_d$ across myopia, hyperopia, presbyopia, and regular astigmatism, with Hofstetter age-based or manual accommodation, sustained-comfort lag modeling, and **binocular mismatch analysis** (OD vs. OS).
- **Wavefront Fourier Optics & Chromatic Modeling (`zernike.ts`, `chromatic.ts`, `psf.ts`, `fft.ts`)**:
  - Exact OSA/ANSI Z80.28 orthonormal Zernike polynomials (2nd-order defocus/astigmatism + extensible 3rd/4th-order coma, trefoil, and spherical aberration).
  - Polychromatic RGB Fraunhofer PSF incorporating **Thibos (1992) / Marimont & Wandell (1994) longitudinal chromatic aberration (LCA)**, optional **Stiles–Crawford cone apodization**, and automatic Nyquist phase-sampling checks.
  - Strictly **linear-light IEC 61966-2-1 sRGB EOTF/OETF** processing and Hunt–Pointer–Estevez LMS cone transforms.
  - Comparative PSF toggles (**Wave Polychromatic**, **Wave Monochromatic**, **Geometric Pillbox**, **Gaussian Approx**) to expose why Gaussian blur misses real ocular MTF zero crossings and phase reversals.
- **Human Visual System Modeling (`csf.ts`)**:
  - **Barten (1999/2003) Contrast Sensitivity Function** in cycles per degree (cpd) and **Watson–Yellott (2012) pupil diameter vs. luminance/age/polarity** model (capturing the positive-polarity pupil constriction advantage).

### 2. Pre-Compensation Algorithms & Fair Accessibility Baselines (`src/algorithms/`, `src/gpu/`)
All methods output physically valid display signals strictly in linear `[0, 1]` and are evaluated through the **exact same optical forward PSF**:
- **ClearSight Legibility (`clearsight-legibility`, default)**: Achromatic, contrast-targeted, defocus-robust bounded ADMM. It solves one luminance plane against the photopic luminance PSF, which is exact for grey output, so it adds **no colour fringes**. Its target is an attainable sharp letter on a dimmer page with text kept at true black (`α = 1 − 0.6·strength`). On dark backgrounds (dark mode) the target is polarity-aware: it lifts only the dark local background, by up to 20% of the freed range (capped so grey text keeps 4.5:1 contrast), so light text gets room for the dark halos it needs (simulated phone dark mode at +1 D: 0.33 → 0.31 logMAR, light pages unchanged; a 40% lift washed pages out), and it minimises expected error over a ±0.125 D defocus ensemble at no extra per-iteration cost. The simulated gain exists only when the viewing-distance setting is within about ±8% of where your eyes actually are, so the distance slider moves in 1 cm steps and the Focus Studio asks you to update it when you lean in (an experimental camera-free blind-spot measurement is available with `?distanceCheck=1`; see docs §13). It runs 8 iterations, costs ≈4× less CPU time than CSF-ADMM, and runs on the WebGPU compute engine with CPU-parity checks (≈26 ms per 448×300 reading preview on an M1 Pro; the Optical Lab's full preview adds ≈80 ms of fidelity metrics). Control baselines and five held-out conditions confirm the simulated gain comes from inverting the actual blur. It was chosen with a validated computational letter-acuity observer (see [docs/COMPENSATION_EFFECTIVENESS.md](docs/COMPENSATION_EFFECTIVENESS.md)).
- **ClearSight Legibility Real-Time (`legibility-realtime`)**: The same design in closed form, delivered as a blur-sized 15–29-tap single-pass FIR that is shared by R, G and B. It keeps text at true black like the ADMM tier, runs on the existing WebGL2 live shader and WebGPU FIR pipeline with GPU/CPU parity checks, and is markedly gentler than iterative solvers when viewed with glasses.
- **ClearSight CSF-Weighted Bounded ADMM (`csf-perceptual-admm`, previous default)**: Convex ADMM over the reflect-consistent box set $\mathcal{C} = \{ R x : x \in [0, 1]^{W \times H} \}$ using exact Euclidean projection $\Pi_{\mathcal{C}}$, complete 2-block primal/dual residuals, Barten CSF weighting, polychromatic LCA, linear headroom budgeting, TV ringing control, and post-solve achromatic text chroma damping.
- **Bounded TV-ADMM (`bounded-tv-admm`)**: Fast reflect-consistent Fourier ADMM adaptation inspired by Montalto et al. (2015) and PyOLimp HQS-PC (with solver & final-output objective and complete primal/dual residual tracking).
- **Real-Time Compact FIR Shader (`realtime-fir` + `src/gpu/webglFilter.ts`)**: 15×15 personalized CSF-regularized spatial **convolution** filter executing in a single linear-light **WebGL2 fragment shader pass** with exact identity bypass at `strength = 0`, an in-browser GPU-vs-CPU parity self-test, and isolated desktop draw / upload+draw microbenchmarks (effective only when blur diameter ≤ 15 px).
- **Wiener + Linear Rescaling (`wiener-affine`) & Hard Clipping (`wiener-clipped`)**: Alonso (2005) / Huang (2012)-inspired baselines exposing dynamic-range burst, contrast collapse, and clipping halos.
- **Mode-Anchored Tone-Mapped Deconvolution (`ji-tonemap`)**: Ji et al. (CVPR 2014)-inspired smooth tanh shoulder adaptation illustrating the contrast–ringing trade-off.
- **Conventional Accessibility Baselines**: Non-personalized **Unsharp Mask**, **High-Contrast Boost**, plus live **Bold + Wider Tracking**, **1.32× Magnified Typography**, and **Positive vs. Negative Polarity** comparisons.

### 3. Consumer Experience & Complete Optical Lab (`src/ui/`, `src/theme/`, `src/styles/`)
Built with **Celestia Design Language v4.0** (self-hosted `Quicksand` 400–700, warm editorial italic accents, adaptive Dawn/Day/Dusk/Night Light & Dark skies, first-class **High-Contrast mode**, `>= 12px` UI copy, `>= 44px` touch targets, and full `prefers-reduced-motion` / `prefers-reduced-transparency` / `prefers-contrast` / `forced-colors` fallbacks):
1. **Consumer Experience (`experience`)**: Approachable entry with plain-language blur presets ("Soft at arm's length", "Blurry phone up close", "Directional letter smear", "Strained near reading", "Combined focus & axis blur"), simple prescription sliders, fair side-by-side comparison against **Bold + Wider Letter Spacing**, **1.32× Larger Text**, and **Generic Unsharp Mask**, live 1:1 Direct View & Simulated Retinal Curtain, and honest optical-limit explanations.
2. **Screen & Eye Calibration (`tune`)**: ISO/IEC 7810 ID-1 credit-card physical PPI/PPD calibrator (85.60 mm long edge and smartphone-friendly 53.98 mm short edge with application-wide validity tracking across zoom, display/DPR changes, and manual PPI overrides), keyboard-accessible Astigmatism Clock-Dial with explicit test-cylinder slider, Duochrome red–green directional cue, and progressive off-thread 5-diopter sweep rendered with your exact active personalized filter pipeline.
3. **Uncorrected Readability Lab (`read test`)**: Counterbalanced, blinded **4AFC Landolt C** (5 i.i.d. uniform trials/level in 0.15 logMAR steps, censoring & display-limit scoring on actual rendered angular size, post-run comfort) and **MNREAD-Style Continuous Reading Assessment** (40 unique 60-character sentences, masked until off-thread filtered pixels paint, unclipped scrollable 1:1 `content-box` canvases, actual rendered x-height scoring, ClearSight Experimental Speed Index clearly separated from clinical Calabrèse 2016 ACC `0.4–1.3 logMAR at 40 cm`, and immutable per-run optical snapshots) with local JSON export.
4. **ClearSight Optical Lab (`optical lab` — Guided & Scientific Modes)**:
   - **Compare & WebGL2**: Retinal Simulation 4-Up (with optional Fellow-Eye binocular mismatch simulation), Direct Real-Eye Uncorrected Viewing (vs. Bold/Magnified baselines), Split Curtain, Live WebGL2 GPU mode, 5 procedural test stimuli (including high-risk dosages/digits & multilingual text), custom text, and 100%-local image upload.
   - **PSF, MTF & Benchmarks**: Linear/Log/RGB 2D PSF viewer, SVG MTF & Barten CSF plot with **First OTF Zero Crossing** marker, one-click all-algorithm comparison table, and **Parameter Mismatch Robustness Sweeps** (defocus ±0.75 D, distance ±15 cm, pupil ±1.5 mm).
   - **Science, Limits & Android**: Concise in-app reference of optical equations, physical limits, literature findings, and Android portability blueprint.

---

## Architecture & Repository Layout

```text
celestia-clearsight/
├── AGENTS.md            # Durable contributor & coding-agent guidance (scientific, a11y, Celestia v4.0 invariants)
├── public/fonts/        # Self-hosted Quicksand (400–700, SIL OFL) — zero external font CDNs
├── src/
│   ├── optics/          # Pure TS optical physics (Rx, vertex, power vectors, Zernike, LCA, CSF, FFT, PSF/MTF, calibration)
│   ├── algorithms/      # Linear-light convolution, ADMM solvers, Wiener, Ji, compact FIR, baselines
│   ├── gpu/             # WebGL2 single-pass linear-light real-time shader + GPU/CPU parity self-test
│   ├── metrics/         # Retinal PSNR/SSIM/CSF-error/Edge/Contrast/Ringing, mismatch sweeps, 4AFC & MNREAD scoring,
│   │                    #   10-AFC Sloan letter-acuity observer (letterAcuity.ts)
│   ├── stimuli/         # Procedural text/dosage, mobile UI, Sloan/Landolt C, Siemens Star, natural scene
│   ├── worker/          # Multi-worker pipeline (latest-wins preview + cancellable analysis/sweep + frozen trial worker)
│   ├── theme/           # Celestia v4.0 appearance controller (Light/Dark, Dawn/Day/Dusk/Night, High Contrast, motion)
│   ├── styles/          # Canonical Celestia v4.0 design tokens adapted for pre-compensation legibility
│   └── ui/components/   # Consumer Experience, Silk Glass nav/popover, Calibration, Readability Lab & Optical Lab
├── tests/
│   ├── optics.test.ts   # Analytical optics, preset integrity, worker scheduling & calibration provenance (26 tests)
│   ├── algorithms.test.ts # Algorithm physicality, convergence & psychophysics tests (22 tests)
│   ├── legibility.test.ts # Letter-acuity observer + Legibility ADMM/FFT/real-time tier & GPU-parity regression tests (17 tests)
│   ├── viewingDistance.test.ts # Blind-spot viewing-distance geometry, trial acceptance & feature flag (4 tests)
│   └── e2e/             # Automated Playwright browser regression suite (+ isolated WebGPU parity project)
├── android/             # Native Android app (Kotlin): engine/ (JVM optics + Legibility + observer, TS-parity tested)
│                        #   and app/ (live cross-app compensation, GLES 3.1 compute, Compose UI) — see docs/ANDROID.md
├── scripts/
│   ├── android/                     # Parity fixture exporters for the Android engine (TS reference -> JSON)
│   ├── cross_validate_reference.py  # Independent Python end-to-end verification (22 checks)
│   ├── run_benchmark.ts             # Reproducible 3-stimulus × 6-condition pixel-fidelity benchmark CLI
│   └── effectiveness/               # Letter-acuity effectiveness study, Phase 2 tier/timing scripts & committed results
└── docs/
    ├── RESEARCH_AND_VALIDATION.md   # Literature review, independent findings, benchmark tables & limits
    ├── COMPENSATION_EFFECTIVENESS.md # Effectiveness diagnosis, observer-based study, Phase 2 optimisation & human protocol
    ├── ANDROID.md                   # Native Android app: architecture, parity, measured performance, device validation, limits
    └── ANDROID_ARCHITECTURE.md      # Original (pre-implementation) rootless Android portability analysis
```

---

## Key Documentation

- **Contributor & Agent Architecture Guidance**: [AGENTS.md](AGENTS.md)
- **Scientific Analysis, Validation & Limitations**: [docs/RESEARCH_AND_VALIDATION.md](docs/RESEARCH_AND_VALIDATION.md)
- **Compensation Effectiveness & Optimisation Study**: [docs/COMPENSATION_EFFECTIVENESS.md](docs/COMPENSATION_EFFECTIVENESS.md)
- **Native Android App (live cross-app compensation)**: [docs/ANDROID.md](docs/ANDROID.md)
- **Original Android Portability Analysis**: [docs/ANDROID_ARCHITECTURE.md](docs/ANDROID_ARCHITECTURE.md)

---

## External Resources & Licensing Verification

- **Self-Hosted Typography**: `Quicksand` (`400–700`, **SIL Open Font License 1.1**, license text in `public/fonts/quicksand-OFL.txt`) is bundled locally with zero third-party CDN requests.
- **PyOLimp** (`pyolimp/pyolimp`, verified **MIT License**) and **ChromaCorrect** (`complight/ChromaCorrect`, verified **MIT License**) were inspected as scientific reference implementations and critically audited (see [docs/RESEARCH_AND_VALIDATION.md](docs/RESEARCH_AND_VALIDATION.md) for documented optical discrepancies discovered during review).
- All optical physics, FFT, solver, shader, metric, and UI code in Celestia ClearSight was authored independently from first principles with zero external optical or neural-weight dependencies.
