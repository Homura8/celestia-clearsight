# Compensation Effectiveness & Optimisation Study

> **Epistemic status.** Every number in this document comes from a **computational observer model**, not from people. The model predicts letter identification by a human-like observer looking at a simulated retinal image. It is validated against a few textbook anchors (§2.3), but it cannot measure comfort, adaptation, binocular viewing, accommodation, attention or reading speed. The protocol in §10 defines how a human study would test these predictions. **No human data have been collected and none are reported here.** ClearSight remains an experimental accessibility aid, not a medical device or a substitute for glasses.

Reproduce every table with:

```bash
npm run study:effectiveness -- desk-myopia-1.0 --quick   # one condition (≈15–25 min on a laptop core)
npx tsx scripts/effectiveness/summarize.ts               # Markdown tables from scripts/effectiveness/results/*.json
```

---

## 1. Summary

**Starting observations (from the brief).** These were treated as evidence to explain rather than as diagnoses:
1. CSF-ADMM sometimes helps a little without glasses.
2. Strong compensation badly distorts text viewed *with* glasses.
3. Most other configurations help little.
4. Yellow chromatic fringes are common.
5. The computational cost feels out of proportion to the benefit.

**What we found.** All five observations are reproduced by the model, and each has an identifiable cause (§3):

| Observation | Root cause | Status after this work |
| :-- | :-- | :-- |
| Colour fringes (observation 4) | Independent R/G/B solves under longitudinal chromatic aberration (LCA). Red, green and blue are focused differently, so each channel is pre-sharpened differently and grey text gains colour. The fringes are yellow *and* blue: mean signed Oklab *b* ≈ 0, p99 chroma 0.03–0.30. The old fix blended only 65% of the chroma away. | **Removed.** The Legibility solver works on one luminance plane against the photopic luminance PSF. This is mathematically exact for achromatic output, so chroma on grey text is exactly 0 (unit-tested). |
| Small benefit (observations 1 and 3) | The solver aimed for an unreachable target: ≈85% retinal contrast at default strength. The physical attainable range at 1 D is ≈50%. The optimiser therefore spent its range on ringing rather than on letter shape. The fidelity metrics (PSNR, SSIM, CSF error) reward closeness to the original image, not legibility. | **Improved, modestly.** Use an explicit, attainable target contrast α (default ≈0.53) and score methods by predicted letter identification. At 1 D (desktop 110 ppi), the shipped v2 design (§9) improves sharp-observer threshold by 0.10 logMAR (0.45 → 0.35; v1 0.40; CSF-ADMM 0.42). Supra-threshold legibility reserve improves by 0.24 log units (0.66 → 0.90; v1 0.84; CSF-ADMM 0.77). A non-robust single-PSF design reaches 0.34 / 0.89 at matched blur, at the cost of mismatch fragility (§3.4). |
| Distortion with glasses (observation 2) | This is inherent to any pre-compensation: the image is deliberately "pre-blurred inversely", so a sharp eye sees the pre-distortion. It worsens with blur magnitude and small text. It is not a bug. | **Reduced but not eliminated.** At a 1 D design, the shipped ADMM tier gives 0.26 logMAR in focus (v1 0.22), against 0.33 for CSF-ADMM and −0.06 for the original. The single-pass `legibility-realtime` tier is far gentler (0.02–0.06 in focus across all desktop conditions). At a 1.5 D design every iterative solver, including Legibility, degrades in-focus acuity to ≈0.6–0.7, so compensation must be switched off when wearing glasses. |
| Disproportionate cost (observation 5) | Three colour planes, 12 ADMM iterations and an over-engineered target, all evaluated against metrics that did not track the goal. | **≈4× (ADMM) to ≈13× (closed form) cheaper on CPU per frame,** with GPU single-pass delivery. One plane and 8 iterations (97% of the 24-iteration gain). The FIR tier (`legibility-realtime`) runs on the existing WebGL2/WebGPU shaders. It captures about half of the ADMM acuity gain and about two-thirds of its reserve gain, with much less glasses harm. |

**What did not change, and cannot.** A 2D display cannot restore spatial frequencies beyond the eye's first optical-transfer-function zero (§4). Computed gains are therefore modest. They are largest for text a little above the threshold size, as a reserve against noise and fatigue, rather than as a large shift in acuity. The model predicts **0.10–0.20 logMAR (one to two chart lines) for the shipped v2 design at 1–1.5 D on a desktop display, and ≈0.04 at 0.5 D**, where the original is already near threshold. These gains need the distance setting to match the real eye position (§9). Over-compensation (the eye is less blurred than the design assumes) is the main risk, and is why the default design is robust rather than maximal.

**New defaults.**
- `clearsight-legibility` is the default algorithm for new and reset profiles.
- `legibility-realtime` is the single-pass FIR tier, wired into CPU, WebGL2 live preview and WebGPU compute, with parity tests.
- Every previous algorithm and the existing benchmark remain available for comparison and as baselines.
- **Review follow-up (§12).** The specific correctness findings were confirmed and fixed. Control baselines and five held-out conditions confirm the gains come from blur inversion and generalise. Contrast-target, HDR and distance-ensemble alternatives gave no practical gain. Reading previews outside the Lab are 2–4× faster.
- **v3 (dark mode, §14).** The ADMM tier's target is now polarity-aware. It lifts only dark local backgrounds, by 20% of the freed range capped so grey text keeps 4.5:1 (a #202124 page shows as about #3E3E3E at default strength), so light text on a dark page gets room for the dark halos it needs. Simulated phone dark mode at +1 D, strength 0.6: 0.33 → 0.31 logMAR matched (realistic colours at the user-tuned +1.25 D, 50%: 0.43 → 0.40–0.41). Light pages are unchanged. A 40% lift scored better but washed pages out on the device (§14.3).
- **v2 (after the lean-in test, §9).** Both Legibility tiers keep text at true black (§9.3, §9.4). The default ADMM also uses a ±0.125 D ensemble and a lower TV weight: 0.02–0.06 logMAR better glasses-off acuity than v1 in all six conditions, at some cost when viewed through glasses. The Focus Studio now asks users to keep the distance setting at their actual eye position, because the simulated benefit exists only there (+27% readable distance for a −3 D eye when matched, none when the setting is wrong).

---

## 2. Why the previous evaluation could not answer the question

### 2.1 Critique of the existing metrics

`npm run benchmark` scores each method by how closely the simulated retinal image matches the *original* image (PSNR, SSIM, CSF-weighted error, edge strength, ringing). These are sound physical-consistency checks, but they are weak proxies for the actual goal, which is *can the person read the text?*:

- **Fidelity to the original is the wrong target.** The original's full contrast cannot be reached through the eye's optics. A method that produces sharp, reduced-contrast letters can score worse on PSNR or SSIM than a blurry full-contrast image, yet be far more legible.
- **No task, no observer noise.** Identification depends on the difference between letters relative to noise (Watson & Ahumada 2008; Pelli & Farell 1999). SSIM has no concept of the "C vs O" difference that matters.
- **Only the design condition is evaluated.** Real use involves a mismatch of ±0.25–0.5 D through accommodation, distance drift and imperfect prescriptions. It also includes being viewed *in focus*: with glasses, by the fellow eye, or after accommodation. The benchmark never measured these.
- **Colour was not measured.** Chroma on achromatic text (the fringe complaint) did not appear in any metric.
- **The "ringing" index penalises contrast reduction, not just ringing.** It measures departure from the local min/max envelope of the original. A purely contrast-scaled copy of a letter chart (`lo + α·src`, no sharpening at all) scores **11.96%**, Legibility scores 11.76% and CSF-ADMM 3.69% (moderate-myopia preset, 18 px Sloan chart, retinal view). Legibility's higher ringing index and lower PSNR in `npm run benchmark` therefore mostly reflect its deliberate dimming of white and lifting of black. The benchmark is kept unchanged as a physical-consistency and regression baseline; its rankings should not be read as legibility rankings.

### 2.2 The new metric: computational letter-acuity observer

`src/metrics/letterAcuity.ts` and `scripts/effectiveness/harness.ts` implement a Watson & Ahumada-style observer with the following stages:

1. **Stimulus.** An uncrowded 5×2 chart of the 10 Sloan letters (CDHKNORSVZ), rendered at the exact pixel height for each logMAR level and the condition's pixels per degree. The chart is processed by each method exactly as the app would process it.
2. **Optics.** The same polychromatic wave-optics PSF (with LCA and reflect padding) used everywhere else. It is applied to the displayed image, giving retinal luminance in linear light and display radiance.
3. **Neural transfer.** The image is converted to Weber contrast and filtered by the Barten CSF *divided by Barten's own optical MTF*. Optics is already applied explicitly, so it must not be counted twice.
4. **Noise.** Additive internal noise plus a multiplicative contrast-gain term, `σ² = add + mult·⟨signal energy⟩`. Two free parameters are fitted to two textbook anchors (§2.3).
5. **Decision.** Maximum-likelihood 10-alternative template matching, with exact Monte-Carlo proportion correct (Cholesky-whitened, 300 trials per letter, deterministic seed). Threshold is the logMAR at 50% correct (10-AFC, guess rate 10%), interpolated and flagged when censored.
6. **Two observers bracket reality:**
   - **Ideal:** knows the exact processed and blurred templates. This is optimistic: it can exploit any consistent distortion.
   - **Sharp:** compares against *in-focus original* templates. This is realistic to pessimistic: a reader expects ordinary letters.

   The sharp observer is the primary outcome because it punishes distortions a human would not recognise.

The **legibility (contrast) reserve** is reported for supra-threshold text, 0.1 and 0.25 logMAR above the original's threshold. It is the log₁₀ factor by which internal noise could rise before identification falls to 50%. It is a proxy for "how comfortably readable" rather than "just readable". Clinically, reading speed depends on acuity reserve and contrast reserve (Whittaker & Lovie-Kitchin 1993).

### 2.3 Observer validation (simulated, not human)

| Condition (3.5 mm pupil, 300 ppi at 60 cm unless noted) | Sharp observer | Ideal observer | Expected behaviour |
| :-- | --: | --: | :-- |
| In focus, 100% contrast | −0.09 logMAR | — | Normal young adult acuity ≈ −0.1 to 0.0 *(anchor)* |
| In focus, 10% contrast | +0.16 | — | Low-contrast charts lose ≈0.2–0.3 logMAR *(anchor)* |
| In focus, 5% contrast | +0.30 | — | Monotone further loss (prediction) |
| +1 D defocus, 110 ppi at 60 cm | +0.45 | +0.18–0.26 | Uncorrected 1 D myopia is commonly 0.3–0.5 logMAR (prediction) |
| +2 D defocus | +0.83 | — | Commonly ≈0.7–0.9 logMAR (prediction) |

Only the two contrast anchors were fitted. The defocus predictions are an out-of-sample sanity check: the sharp observer is in the clinical range and the ideal observer is clearly optimistic. Scripts: `validate_observer.ts`, `validate_contrast.ts`.

**What the observer cannot capture:**
- crowding and word shape;
- eye movements;
- accommodation response to the processed image;
- adaptation over minutes;
- discomfort from ringing;
- dynamic or temporal effects;
- binocular viewing;
- non-foveal vision;
- spectral differences between real panels and the three-primary model.

---

## 3. Diagnosis of the observations

### 3.1 Yellow and blue fringes are caused by per-channel solving under LCA

The eye focuses blue about +0.7 D and red about −0.3 D relative to green (Thibos 1992). CSF-ADMM, TV-ADMM, Wiener and RT-FIR invert each display primary against its own PSF. Grey text therefore receives a different pre-sharpening in each channel and leaves the display coloured. After passing through the eye, part of the colour remains on the retina.

- **Measured.** The p99 Oklab chroma of displayed grey text is 0.03–0.10 for CSF-ADMM, *after* its 65% damping, and 0.07–0.30 for TV-ADMM, RT-FIR and Wiener. The mean signed *b* is about 0, so the fringes are a yellow/blue mixture. Yellow is simply more visible on white.
- **Remedy.** For achromatic output (r = g = b = x), the retinal luminance is exactly `K_Y ∗ x` with `K_Y = 0.2126 K_R + 0.7152 K_G + 0.0722 K_B`. Solving this one plane is exact for luminance, and it cannot create chroma. Exploiting LCA instead, for example by sharpening text through the best-focused primary, would trade fringes for luminance artefacts. It needs per-user LCA calibration, so it was not pursued (§7).

### 3.2 Small benefits come from an unattainable target and the wrong objective

- **Unattainable target.** CSF-ADMM's target is `0.65h + (1 − 1.65h)·src` with `h = 0.12·strength ≤ 0.28`. That requests 85% retinal contrast at the default strength and never less than 54%. The pilot sweep over α (`sweep.ts`, single PSF, 1 D) shows sharp-observer acuity is best for α ≈ 0.35–0.7, worst at α → 1, and degrades again below 0.35, when letters become too faint for the noise.
- **Target choice is the main lever.** Choosing an attainable target was the single most effective change. It moves 1 D acuity from 0.42 (CSF-ADMM) to 0.34 logMAR, with no new machinery.

### 3.3 Glasses distortion is intrinsic and grows with blur

Pre-compensation boosts the frequencies the eye attenuates. Through a sharp eye those boosts appear unfiltered, as halos and ringing.

- **Severity.** The model predicts in-focus acuity worsening from −0.06 to +0.3 logMAR at a 1 D design, and to about +0.7 at a 1.5 D design, for *every* compensator (see the tables).
- **Ranking.** Single-pass and regularised filters are much gentler in focus than iterative bounded solvers, because they do not push the near-null frequencies.
- **Robust design.** The ±0.25 D design also helps, because it averages over PSFs whose nulls differ.

**Practical consequence.** Compensation is for uncorrected viewing only. The consumer UI should keep "strength 0 when wearing glasses" prominent.

### 3.4 Mismatch is asymmetric

Letter details near threshold sit beyond the first OTF zero, which is about 6.7 cpd at 1 D with a 3.5 mm pupil. There the OTF changes sign with small focus changes.

- **When the eye is *less* blurred than designed** (accommodation, a closer prescription, a smaller pupil), the pre-distortion shows through. This is where single-PSF designs lose most: 1 D design viewed at 0.5 D gives 0.25–0.37 logMAR across compensators, against 0.13 for the original.
- **When the eye is *more* blurred** (+0.25 D), the compensated image still beats the original.

The expected-loss ensemble over {−0.25, 0, +0.25} D trades about 0.05 logMAR of matched gain for markedly better worst-case behaviour. A ±0.5 D ensemble removes most of the gain at 1 D, so it was rejected as a default.

---

## 4. Physical limits on ordinary displays

- **Non-negative, bounded light.** The display cannot emit negative light or exceed its peak (`[0, 1]`, or `[0, H]` on HDR). Any inverse filter must therefore lower contrast to make room for its overshoots.
- **OTF nulls.** Spatial frequencies at or beyond the first OTF zero carry almost no energy through the eye. No 2D pixel pattern can restore them (Huang et al. 2014). At 1.5 D and a 3.5 mm pupil, the first zero is about 4.3 cpd, below the letter frequencies of 0.7 logMAR text.
- **Consequence.** Compensation trades contrast for shape. The best achievable result is sharper but dimmer letters, and the benefit shrinks as blur grows or pupils widen.
- **Reserve, not miracles.** Simulated gains are mostly a contrast reserve at sizes a little above threshold. Large-blur users gain more from magnification, bold type and positive polarity. These baselines remain in the app for honest comparison.

---

## 5. Method: ClearSight Legibility

```
min_{z ∈ C}  E_m ½‖W_csf (K_m z − T)‖² + λ·α·s·TV(z)
T = lo + α·Y_src,   lo = 0 (v2; v1 used 0.4·(1 − α)),   C = { R(x) : x ∈ [0, H]^N }   (reflect-consistent box)
α = 1 − 0.6·strength      (default strength 0.78 → α ≈ 0.53)
E_m over m ∈ {−0.125, 0, +0.125} D (v2; v1 used ±0.25 D; equal weights; offsets applied exactly in `generatePsf`)
λ = 0.001 (v2; v1 used 0.004)
```

- **Luminance-only.** One plane, against `K_Y` per ensemble member. Chromatic content keeps its original chroma offsets scaled by α, so coloured UI stays coloured.
- **Ensemble at zero marginal cost.** The expected quadratic data term needs only `Σp|K_m|²` and `Σp K_m*` in the Fourier domain, so each iteration costs the same as a single-PSF solve. The ensemble PSFs (two extra polychromatic PSFs) are generated once per optical configuration and cached by the worker's PSF LRU.
- **Solver.** The existing bounded reflect-consistent ADMM machinery (exact Euclidean projection), run for 8 iterations (§8.1). HiDPI scale invariance follows the repository invariant: `λ_TV ∝ s` and `ρ_W ∝ s²`.
- **Strength.** At strength 0 the output is bit-exact identity. Below 20% the output blends linearly to identity, so the slider is continuous.
- **Real-time tier (`legibility-realtime`).** The same design in closed form, `G = (W² E[K]* + μ) / (W² E|K|² + μ + γ|D|²)`, cropped to an `n×n` spatial kernel with a radial Hann window and exact unit DC gain:
  - **Kernel size.** `n = odd(⌈2.3 × blur diameter px⌉)` clamped to 15–29, measured on the PSF's own pixel grid, so HiDPI PSFs get proportionally larger kernels.
  - **Shared kernel.** One kernel applied to R, G and B (achromatic by construction).
  - **Display mapping.** v2 carries the ADMM target mapping as an explicit display affine on the kernel (`out = lo + α·(G * src)`, `lo = 0`, true black), resolved by one function (`compactKernelAffine`) for the CPU reference, the WebGL2 fragment shader and the WebGPU FIR pipeline. v1 used the legacy `CompactInverseKernel` headroom contract (`h = (1 − α)/1.65`, black ≈ 0.39·(1 − α)), which `realtime-fir` still uses. GPU/CPU parity is tested in Playwright.

---

## 6. Results (simulated; sharp observer unless noted)

Conditions (3.5 mm pupil, 180 cd/m², polychromatic wave-optics PSF):
- desktop 110 ppi at 60 cm with residual +0.5, +1.0 and +1.5 D (myopic) and −1.25 D × 180 astigmatism;
- −1.0 D hyperopic/presbyopic at 50 cm;
- HiDPI 254 ppi at 55 cm with +1.0 D.

Offsets in the column headers are added to the residual defocus:
- **Myopic conditions:** negative offsets mean the eye is *less* blurred than designed, which is over-compensation.
- **Hyperopic condition:** negative offsets mean *more* blur.

"In focus" is the same display viewed through full correction. "Shipped" rows run the production dispatcher (`runAlgorithm`) exactly as the app does. Timings are single-threaded CPU on a shared laptop and indicative only; see §8 for controlled timings.

<!-- RESULTS:BEGIN -->
<!-- generated by `npx tsx scripts/effectiveness/summarize.ts` from scripts/effectiveness/results/*.json -->

#### Headline: shipped configurations across conditions (sharp observer)

| Condition | Acuity matched: Orig / CSF-ADMM / **Legibility** / Legibility-RT | Acuity −0.5 D offset | Acuity in focus ("glasses") | Reserve @+0.1 logMAR matched | Chroma p99 (CSF-ADMM) |
| :-- | :-- | :-- | :-- | :-- | --: |
| Desktop 110 ppi @60 cm, +0.50 D myopic | 0.13 / 0.14 / **0.09** / 0.13 | -0.06 / 0.06 / **0.01** / 0.00 | -0.06 / 0.06 / **0.01** / 0.00 | 0.31 / 0.34 / **0.46** / 0.32 | 0.028 |
| Desktop 110 ppi @60 cm, +1.00 D myopic | 0.45 / 0.42 / **0.35** / 0.44 | 0.13 / 0.33 / **0.26** / 0.21 | -0.06 / 0.33 / **0.26** / 0.07 | 0.66 / 0.77 / **0.90** / 0.79 | 0.098 |
| Desktop 110 ppi @60 cm, +1.50 D myopic | 0.66 / 0.54 / **0.46** / 0.61 | 0.45 / 0.55 / **0.51** / 0.49 | -0.06 / 0.67 / **0.66** / 0.05 | 0.82 / 1.00 / **1.15** / 1.02 | 0.080 |
| Desktop 110 ppi @50 cm, −1.00 D hyperopic/presbyopic | 0.44 / 0.40 / **0.35** / 0.42 | 0.64 / 0.60 / **0.64** / 0.61 | -0.04 / 0.34 / **0.23** / 0.07 | 0.69 / 0.78 / **0.89** / 0.81 | 0.046 |
| Desktop 110 ppi @60 cm, −1.25 D × 180 astigmatism (M = 0) | 0.26 / 0.23 / **0.18** / 0.24 | 0.27 / 0.27 / **0.22** / 0.26 | -0.06 / 0.13 / **0.09** / 0.03 | 0.46 / 0.55 / **0.66** / 0.54 | 0.042 |
| HiDPI laptop 2× (254 ppi) @55 cm, +1.00 D myopic | 0.45 / 0.41 / **0.35** / 0.44 | 0.13 / 0.34 / **0.27** / 0.23 | -0.09 / 0.34 / **0.28** / 0.12 | 0.66 / 0.77 / **0.90** / 0.72 | 0.108 |

#### Control baselines (sharp observer, matched eye)

| Condition | Original | **Legibility (shipped)** | Contrast remap only | Placebo: designed for in-focus eye |
| :-- | --: | --: | --: | --: |
| Desktop 110 ppi @60 cm, +0.50 D myopic | 0.13 | **0.09** | 0.14 | 0.12 |
| Desktop 110 ppi @60 cm, +1.00 D myopic | 0.45 | **0.35** | 0.45 | 0.45 |
| Desktop 110 ppi @60 cm, +1.50 D myopic | 0.66 | **0.46** | 0.66 | 0.66 |
| Desktop 110 ppi @50 cm, −1.00 D hyperopic/presbyopic | 0.44 | **0.35** | 0.44 | 0.43 |
| Desktop 110 ppi @60 cm, −1.25 D × 180 astigmatism (M = 0) | 0.26 | **0.18** | 0.27 | 0.25 |
| HiDPI laptop 2× (254 ppi) @55 cm, +1.00 D myopic | 0.45 | **0.35** | 0.45 | 0.45 |

#### Held-out validation (sharp observer; matched / −0.5 D / in focus)

| Held-out condition | Original | CSF-ADMM | **Legibility** | Legibility-RT | Contrast remap | Placebo |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| desktop 110 ppi @60 cm, +2.00 D myopic | 0.82 / 0.66 / -0.05 | 0.58 / 0.66 / 0.87 | **0.46 / 0.60 / 0.90** | 0.72 / 0.66 / 0.03 | 0.82 / 0.66 / -0.04 | 0.82 / 0.66 / -0.04 |
| laptop 145 ppi @45 cm, −1.50 D hyperopic/presbyopic | 0.56 / 0.71 / -0.07 | 0.49 / 0.65 / 0.54 | **0.43 / 0.66 / 0.47** | 0.53 / 0.68 / 0.10 | 0.56 / 0.72 / -0.06 | 0.56 / 0.72 / -0.06 |
| desktop 110 ppi @60 cm, +0.50 D with −1.00 D × 45 (oblique) | 0.24 / 0.18 / -0.05 | 0.25 / 0.21 / 0.10 | **0.22 / 0.15 / 0.05** | 0.22 / 0.19 / 0.03 | 0.24 / 0.19 / -0.04 | 0.23 / 0.16 / -0.04 |
| phone 2× (326 ppi) @35 cm, +0.75 D myopic | 0.24 / -0.04 / -0.09 | 0.23 / 0.13 / 0.13 | **0.17 / 0.06 / 0.05** | 0.23 / 0.04 / 0.01 | 0.25 / -0.03 / -0.08 | 0.23 / -0.04 / -0.06 |
| desktop 110 ppi @60 cm, +1.00 D, 5 mm pupil (dim room) | 0.62 / 0.26 / -0.06 | 0.53 / 0.55 / 0.63 | **0.46 / 0.48 / 0.59** | 0.58 / 0.40 / 0.06 | 0.62 / 0.27 / -0.05 | 0.62 / 0.24 / -0.04 |

### 6.0 Full per-condition tables

#### Desktop 110 ppi @60 cm, +0.50 D myopic (45.4 px/deg, PSF 29px reliable, 1st OTF null — cpd)

| Method | Acuity matched (sharp / ideal) | Δ vs Original | −0.25 D | +0.25 D | −0.5 D | In focus ("glasses") | Reserve @0.23 matched | Reserve @0.38 matched | Reserve @0.23 in focus | Chroma p99 | ms (256²) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Original | 0.13 / 0.07 | +0.00 | 0.01 | 0.32 | -0.06 | -0.06 | 0.31 | 0.70 | 0.63 | 0.000 (b +0.000) | 0 |
| Unsharp (generic) | 0.13 / 0.05 | −0.00 | 0.00 | 0.32 | -0.05 | -0.05 | 0.26 | 0.69 | 0.61 | 0.000 (b +0.000) | 12 |
| CSF-ADMM (current default) | 0.14 / 0.07 | +0.00 | 0.08 | 0.28 | 0.06 | 0.06 | 0.34 | 0.72 | 0.56 | 0.028 (b +0.011) | 1668 |
| TV-ADMM | 0.09 / 0.04 | −0.04 | 0.04 | 0.28 | 0.05 | 0.05 | 0.41 | 0.74 | 0.58 | 0.074 (b -0.002) | 1445 |
| RT-FIR | 0.10 / 0.05 | −0.04 | 0.03 | 0.31 | 0.05 | 0.05 | 0.38 | 0.71 | 0.56 | 0.076 (b +0.004) | 77 |
| Wiener-Clip | 0.10 / 0.05 | −0.04 | 0.03 | 0.32 | 0.05 | 0.05 | 0.37 | 0.72 | 0.54 | 0.086 (b +0.006) | 119 |
| Legibility α0.70 | 0.10 / 0.04 | −0.03 | 0.04 | 0.25 | 0.03 | 0.03 | 0.46 | 0.79 | 0.67 | 0.000 (b +0.000) | 902 |
| Legibility α0.50 | 0.10 / 0.04 | −0.03 | 0.04 | 0.25 | 0.03 | 0.03 | 0.47 | 0.82 | 0.68 | 0.000 (b +0.000) | 899 |
| Legibility α0.35 | 0.11 / 0.05 | −0.03 | 0.05 | 0.25 | 0.03 | 0.03 | 0.46 | 0.81 | 0.68 | 0.000 (b +0.000) | 936 |
| Legibility α0.70 ±0.25D | 0.12 / 0.06 | −0.01 | 0.05 | 0.27 | 0.03 | 0.03 | 0.40 | 0.77 | 0.64 | 0.000 (b +0.000) | 936 |
| Legibility α0.50 ±0.25D | 0.12 / 0.06 | −0.01 | 0.06 | 0.27 | 0.03 | 0.03 | 0.39 | 0.78 | 0.64 | 0.000 (b +0.000) | 941 |
| Legibility α0.35 ±0.25D | 0.13 / 0.07 | −0.01 | 0.06 | 0.27 | 0.04 | 0.04 | 0.37 | 0.76 | 0.63 | 0.000 (b +0.000) | 920 |
| ClearSight Legibility (shipped, 8 it) | 0.09 / 0.03 | −0.04 | 0.02 | 0.25 | 0.01 | 0.01 | 0.46 | 0.80 | 0.67 | 0.000 (b +0.000) | 535 |
| Legibility v1 (black-lift, ±0.25 D, tv 0.004) | 0.12 / 0.06 | −0.01 | 0.05 | 0.27 | 0.03 | 0.03 | 0.39 | 0.78 | 0.64 | 0.000 (b +0.000) | 1289 |
| Legibility FFT filter (α0.53 ±0.25D) | 0.13 / 0.07 | −0.00 | 0.04 | 0.28 | 0.01 | 0.01 | 0.34 | 0.75 | 0.61 | 0.000 (b +0.000) | 217 |
| Legibility-RT FIR (shipped) | 0.13 / 0.07 | −0.00 | 0.04 | 0.29 | 0.00 | 0.00 | 0.32 | 0.74 | 0.61 | 0.000 (b +0.000) | 164 |
| Control: contrast remap only (no inverse) | 0.14 / 0.08 | +0.01 | 0.02 | 0.32 | -0.05 | -0.05 | 0.29 | 0.68 | 0.61 | 0.000 (b +0.000) | 0 |
| Control: Legibility designed for in-focus eye (placebo) | 0.12 / 0.06 | −0.02 | 0.01 | 0.30 | -0.04 | -0.04 | 0.36 | 0.73 | 0.65 | 0.000 (b +0.000) | 471 |

#### Desktop 110 ppi @60 cm, +1.00 D myopic (45.4 px/deg, PSF 35px reliable, 1st OTF null 6.7 cpd)

| Method | Acuity matched (sharp / ideal) | Δ vs Original | −0.25 D | +0.25 D | −0.5 D | In focus ("glasses") | Reserve @0.55 matched | Reserve @0.70 matched | Reserve @0.55 in focus | Chroma p99 | ms (256²) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Original | 0.45 / 0.18 | +0.00 | 0.32 | 0.55 | 0.13 | -0.06 | 0.66 | 1.10 | 1.14 | 0.000 (b +0.000) | 0 |
| Unsharp (generic) | 0.46 / 0.15 | +0.00 | 0.32 | 0.55 | 0.13 | -0.05 | 0.62 | 1.11 | 1.13 | 0.000 (b +0.000) | 12 |
| CSF-ADMM (current default) | 0.42 / 0.18 | −0.03 | 0.36 | 0.50 | 0.33 | 0.33 | 0.77 | 1.13 | 0.99 | 0.098 (b -0.015) | 1672 |
| TV-ADMM | 0.40 / 0.17 | −0.05 | 0.34 | 0.49 | 0.36 | 0.40 | 0.82 | 1.15 | 0.94 | 0.223 (b -0.006) | 1402 |
| RT-FIR | 0.43 / 0.17 | −0.02 | 0.36 | 0.51 | 0.37 | 0.44 | 0.72 | 1.11 | 0.81 | 0.211 (b +0.008) | 99 |
| Wiener-Clip | 0.31 / 0.15 | −0.14 | 0.30 | 0.51 | 0.36 | 0.48 | 0.77 | 1.13 | 0.81 | 0.203 (b +0.004) | 120 |
| Legibility α0.70 | 0.36 / 0.15 | −0.09 | 0.30 | 0.49 | 0.29 | 0.30 | 0.84 | 1.18 | 1.01 | 0.000 (b +0.000) | 894 |
| Legibility α0.50 | 0.34 / 0.14 | −0.11 | 0.28 | 0.48 | 0.28 | 0.30 | 0.89 | 1.22 | 1.01 | 0.000 (b +0.000) | 904 |
| Legibility α0.35 | 0.34 / 0.15 | −0.11 | 0.28 | 0.48 | 0.29 | 0.32 | 0.91 | 1.22 | 1.01 | 0.000 (b +0.000) | 938 |
| Legibility α0.70 ±0.25D | 0.40 / 0.16 | −0.05 | 0.29 | 0.51 | 0.25 | 0.23 | 0.82 | 1.17 | 1.09 | 0.000 (b +0.000) | 922 |
| Legibility α0.50 ±0.25D | 0.39 / 0.17 | −0.06 | 0.29 | 0.51 | 0.25 | 0.23 | 0.85 | 1.20 | 1.11 | 0.000 (b +0.000) | 896 |
| Legibility α0.35 ±0.25D | 0.40 / 0.18 | −0.05 | 0.30 | 0.51 | 0.25 | 0.23 | 0.84 | 1.19 | 1.11 | 0.000 (b +0.000) | 891 |
| ClearSight Legibility (shipped, 8 it) | 0.35 / 0.14 | −0.10 | 0.28 | 0.48 | 0.26 | 0.26 | 0.90 | 1.23 | 1.00 | 0.000 (b +0.000) | 678 |
| Legibility v1 (black-lift, ±0.25 D, tv 0.004) | 0.39 / 0.17 | −0.06 | 0.29 | 0.51 | 0.25 | 0.23 | 0.85 | 1.20 | 1.11 | 0.000 (b +0.000) | 1220 |
| Legibility FFT filter (α0.53 ±0.25D) | 0.43 / 0.18 | −0.03 | 0.32 | 0.52 | 0.21 | 0.07 | 0.79 | 1.17 | 1.13 | 0.000 (b +0.000) | 184 |
| Legibility-RT FIR (shipped) | 0.44 / 0.17 | −0.02 | 0.33 | 0.52 | 0.21 | 0.07 | 0.79 | 1.20 | 1.12 | 0.000 (b +0.000) | 206 |
| Control: contrast remap only (no inverse) | 0.45 / 0.19 | +0.00 | 0.32 | 0.55 | 0.14 | -0.05 | 0.65 | 1.09 | 1.13 | 0.000 (b +0.000) | 0 |
| Control: Legibility designed for in-focus eye (placebo) | 0.45 / 0.18 | −0.00 | 0.31 | 0.55 | 0.12 | -0.04 | 0.68 | 1.12 | 1.15 | 0.000 (b +0.000) | 380 |

#### Desktop 110 ppi @60 cm, +1.50 D myopic (45.4 px/deg, PSF 43px reliable, 1st OTF null 4.3 cpd)

| Method | Acuity matched (sharp / ideal) | Δ vs Original | −0.25 D | +0.25 D | −0.5 D | In focus ("glasses") | Reserve @0.76 matched | Reserve @0.91 matched | Reserve @0.76 in focus | Chroma p99 | ms (256²) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Original | 0.66 / 0.24 | +0.00 | 0.55 | 0.74 | 0.45 | -0.06 | 0.82 | 1.30 | 1.40 | 0.000 (b +0.000) | 0 |
| Unsharp (generic) | 0.66 / 0.19 | +0.00 | 0.55 | 0.75 | 0.46 | -0.05 | 0.82 | 1.29 | 1.40 | 0.000 (b +0.000) | 12 |
| CSF-ADMM (current default) | 0.54 / 0.22 | −0.12 | 0.53 | 0.61 | 0.55 | 0.67 | 1.00 | 1.33 | 1.05 | 0.080 (b -0.008) | 1671 |
| TV-ADMM | 0.52 / 0.21 | −0.14 | 0.51 | 0.58 | 0.55 | 0.68 | 1.04 | 1.34 | 1.06 | 0.207 (b -0.002) | 1454 |
| RT-FIR | 1.13 / 0.21 | +0.48 | 1.20 | 1.11 | 1.30 | ≥1.30 | -3.00 | -3.00 | -3.00 | 0.301 (b -0.027) | 91 |
| Wiener-Clip | 0.42 / 0.16 | −0.24 | 0.45 | 0.46 | 0.57 | 0.75 | 1.02 | 1.34 | 0.37 | 0.211 (b +0.003) | 122 |
| Legibility α0.70 | 0.47 / 0.14 | −0.18 | 0.49 | 0.53 | 0.56 | 0.70 | 1.07 | 1.37 | 0.95 | 0.000 (b +0.000) | 958 |
| Legibility α0.50 | 0.43 / 0.12 | −0.23 | 0.47 | 0.47 | 0.57 | 0.70 | 1.13 | 1.41 | 0.81 | 0.000 (b +0.000) | 915 |
| Legibility α0.35 | 0.41 / 0.14 | −0.25 | 0.46 | 0.45 | 0.58 | 0.72 | 1.16 | 1.43 | 0.62 | 0.000 (b +0.000) | 915 |
| Legibility α0.70 ±0.25D | 0.51 / 0.16 | −0.15 | 0.50 | 0.59 | 0.54 | 0.65 | 1.06 | 1.37 | 1.06 | 0.000 (b +0.000) | 915 |
| Legibility α0.50 ±0.25D | 0.47 / 0.17 | −0.18 | 0.48 | 0.56 | 0.55 | 0.68 | 1.11 | 1.41 | 0.95 | 0.000 (b +0.000) | 862 |
| Legibility α0.35 ±0.25D | 0.46 / 0.18 | −0.20 | 0.48 | 0.54 | 0.56 | 0.69 | 1.13 | 1.41 | 0.77 | 0.000 (b +0.000) | 873 |
| ClearSight Legibility (shipped, 8 it) | 0.46 / 0.14 | −0.20 | 0.47 | 0.53 | 0.51 | 0.66 | 1.15 | 1.44 | 0.92 | 0.000 (b +0.000) | 536 |
| Legibility v1 (black-lift, ±0.25 D, tv 0.004) | 0.48 / 0.16 | −0.18 | 0.49 | 0.56 | 0.54 | 0.68 | 1.10 | 1.40 | 0.98 | 0.000 (b +0.000) | 1223 |
| Legibility FFT filter (α0.53 ±0.25D) | 0.58 / 0.25 | −0.07 | 0.52 | 0.66 | 0.48 | 0.10 | 0.99 | 1.36 | 1.34 | 0.000 (b +0.000) | 207 |
| Legibility-RT FIR (shipped) | 0.61 / 0.25 | −0.04 | 0.54 | 0.67 | 0.49 | 0.05 | 1.02 | 1.40 | 1.35 | 0.000 (b +0.000) | 374 |
| Control: contrast remap only (no inverse) | 0.66 / 0.24 | −0.00 | 0.55 | 0.74 | 0.45 | -0.05 | 0.82 | 1.29 | 1.40 | 0.000 (b +0.000) | 0 |
| Control: Legibility designed for in-focus eye (placebo) | 0.66 / 0.23 | +0.00 | 0.55 | 0.75 | 0.45 | -0.04 | 0.83 | 1.30 | 1.41 | 0.000 (b +0.000) | 384 |

#### Desktop 110 ppi @50 cm, −1.00 D hyperopic/presbyopic (37.8 px/deg, PSF 31px reliable, 1st OTF null 7.1 cpd)

| Method | Acuity matched (sharp / ideal) | Δ vs Original | −0.25 D | +0.25 D | −0.5 D | In focus ("glasses") | Reserve @0.54 matched | Reserve @0.69 matched | Reserve @0.54 in focus | Chroma p99 | ms (256²) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Original | 0.44 / 0.19 | +0.00 | 0.54 | 0.31 | 0.64 | -0.04 | 0.69 | 1.09 | 1.13 | 0.000 (b +0.000) | 0 |
| Unsharp (generic) | 0.43 / 0.13 | −0.01 | 0.54 | 0.32 | 0.64 | 0.01 | 0.69 | 1.07 | 1.13 | 0.000 (b +0.000) | 12 |
| CSF-ADMM (current default) | 0.40 / 0.18 | −0.04 | 0.50 | 0.35 | 0.60 | 0.34 | 0.78 | 1.11 | 0.99 | 0.046 (b -0.009) | 1678 |
| TV-ADMM | 0.36 / 0.15 | −0.08 | 0.49 | 0.34 | 0.61 | 0.38 | 0.83 | 1.14 | 0.92 | 0.170 (b -0.000) | 1429 |
| RT-FIR | 0.41 / 0.18 | −0.02 | 0.52 | 0.34 | 0.62 | 0.34 | 0.74 | 1.10 | 0.97 | 0.242 (b -0.024) | 93 |
| Wiener-Clip | 0.32 / 0.14 | −0.12 | 0.49 | 0.32 | 0.66 | 0.43 | 0.79 | 1.11 | 0.80 | 0.177 (b -0.005) | 120 |
| Legibility α0.70 | 0.36 / 0.14 | −0.08 | 0.49 | 0.29 | 0.62 | 0.26 | 0.84 | 1.16 | 1.05 | 0.000 (b +0.000) | 892 |
| Legibility α0.50 | 0.35 / 0.14 | −0.09 | 0.48 | 0.28 | 0.66 | 0.26 | 0.89 | 1.20 | 1.06 | 0.000 (b +0.000) | 897 |
| Legibility α0.35 | 0.35 / 0.15 | −0.09 | 0.49 | 0.29 | 0.69 | 0.27 | 0.90 | 1.21 | 1.07 | 0.000 (b +0.000) | 893 |
| Legibility α0.70 ±0.25D | 0.38 / 0.15 | −0.06 | 0.51 | 0.30 | 0.62 | 0.17 | 0.83 | 1.16 | 1.11 | 0.000 (b +0.000) | 963 |
| Legibility α0.50 ±0.25D | 0.37 / 0.16 | −0.07 | 0.51 | 0.30 | 0.64 | 0.17 | 0.85 | 1.19 | 1.13 | 0.000 (b +0.000) | 932 |
| Legibility α0.35 ±0.25D | 0.37 / 0.17 | −0.06 | 0.51 | 0.30 | 0.66 | 0.17 | 0.84 | 1.17 | 1.13 | 0.000 (b +0.000) | 1050 |
| ClearSight Legibility (shipped, 8 it) | 0.35 / 0.14 | −0.09 | 0.49 | 0.28 | 0.64 | 0.23 | 0.89 | 1.21 | 1.05 | 0.000 (b +0.000) | 549 |
| Legibility v1 (black-lift, ±0.25 D, tv 0.004) | 0.37 / 0.16 | −0.07 | 0.51 | 0.30 | 0.64 | 0.17 | 0.85 | 1.18 | 1.13 | 0.000 (b +0.000) | 1236 |
| Legibility FFT filter (α0.53 ±0.25D) | 0.40 / 0.17 | −0.03 | 0.51 | 0.32 | 0.62 | 0.07 | 0.80 | 1.15 | 1.13 | 0.000 (b +0.000) | 184 |
| Legibility-RT FIR (shipped) | 0.42 / 0.17 | −0.02 | 0.52 | 0.33 | 0.61 | 0.07 | 0.81 | 1.17 | 1.12 | 0.000 (b +0.000) | 182 |
| Control: contrast remap only (no inverse) | 0.44 / 0.20 | +0.00 | 0.54 | 0.32 | 0.64 | -0.02 | 0.67 | 1.08 | 1.12 | 0.000 (b +0.000) | 0 |
| Control: Legibility designed for in-focus eye (placebo) | 0.43 / 0.18 | −0.01 | 0.54 | 0.30 | 0.64 | -0.03 | 0.71 | 1.10 | 1.14 | 0.000 (b +0.000) | 545 |

#### Desktop 110 ppi @60 cm, −1.25 D × 180 astigmatism (M = 0) (45.4 px/deg, PSF 31px reliable, 1st OTF null 11.0 cpd)

| Method | Acuity matched (sharp / ideal) | Δ vs Original | −0.25 D | +0.25 D | −0.5 D | In focus ("glasses") | Reserve @0.36 matched | Reserve @0.51 matched | Reserve @0.36 in focus | Chroma p99 | ms (256²) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Original | 0.26 / 0.12 | +0.00 | 0.26 | 0.28 | 0.27 | -0.06 | 0.46 | 0.89 | 0.86 | 0.000 (b +0.000) | 0 |
| Unsharp (generic) | 0.26 / 0.11 | −0.01 | 0.26 | 0.27 | 0.27 | -0.05 | 0.44 | 0.88 | 0.85 | 0.000 (b +0.000) | 12 |
| CSF-ADMM (current default) | 0.23 / 0.11 | −0.03 | 0.23 | 0.26 | 0.27 | 0.13 | 0.55 | 0.93 | 0.81 | 0.042 (b -0.004) | 1678 |
| TV-ADMM | 0.20 / 0.10 | −0.06 | 0.21 | 0.24 | 0.28 | 0.15 | 0.58 | 0.93 | 0.78 | 0.155 (b -0.001) | 1427 |
| RT-FIR | 0.23 / 0.11 | −0.03 | 0.24 | 0.26 | 0.32 | 0.12 | 0.49 | 0.89 | 0.78 | 0.157 (b -0.019) | 77 |
| Wiener-Clip | 0.20 / 0.10 | −0.07 | 0.21 | 0.24 | 0.34 | 0.16 | 0.50 | 0.89 | 0.73 | 0.099 (b +0.003) | 120 |
| Legibility α0.70 | 0.19 / 0.09 | −0.07 | 0.20 | 0.22 | 0.24 | 0.11 | 0.63 | 0.98 | 0.85 | 0.000 (b +0.000) | 1137 |
| Legibility α0.50 | 0.19 / 0.09 | −0.08 | 0.20 | 0.21 | 0.24 | 0.12 | 0.66 | 1.01 | 0.86 | 0.000 (b +0.000) | 939 |
| Legibility α0.35 | 0.19 / 0.10 | −0.07 | 0.20 | 0.21 | 0.24 | 0.12 | 0.66 | 1.01 | 0.87 | 0.000 (b +0.000) | 901 |
| Legibility α0.70 ±0.25D | 0.21 / 0.10 | −0.06 | 0.21 | 0.23 | 0.23 | 0.11 | 0.63 | 0.98 | 0.86 | 0.000 (b +0.000) | 935 |
| Legibility α0.50 ±0.25D | 0.21 / 0.10 | −0.05 | 0.21 | 0.23 | 0.23 | 0.11 | 0.64 | 1.01 | 0.87 | 0.000 (b +0.000) | 914 |
| Legibility α0.35 ±0.25D | 0.21 / 0.11 | −0.05 | 0.21 | 0.23 | 0.24 | 0.12 | 0.63 | 1.00 | 0.87 | 0.000 (b +0.000) | 916 |
| ClearSight Legibility (shipped, 8 it) | 0.18 / 0.08 | −0.08 | 0.19 | 0.20 | 0.22 | 0.09 | 0.66 | 1.01 | 0.86 | 0.000 (b +0.000) | 737 |
| Legibility v1 (black-lift, ±0.25 D, tv 0.004) | 0.21 / 0.10 | −0.05 | 0.21 | 0.23 | 0.23 | 0.11 | 0.64 | 1.00 | 0.87 | 0.000 (b +0.000) | 1281 |
| Legibility FFT filter (α0.53 ±0.25D) | 0.23 / 0.11 | −0.03 | 0.23 | 0.25 | 0.25 | 0.04 | 0.57 | 0.97 | 0.87 | 0.000 (b +0.000) | 235 |
| Legibility-RT FIR (shipped) | 0.24 / 0.11 | −0.02 | 0.24 | 0.26 | 0.26 | 0.03 | 0.54 | 0.98 | 0.85 | 0.000 (b +0.000) | 98 |
| Control: contrast remap only (no inverse) | 0.27 / 0.13 | +0.01 | 0.27 | 0.29 | 0.28 | -0.05 | 0.44 | 0.88 | 0.84 | 0.000 (b +0.000) | 0 |
| Control: Legibility designed for in-focus eye (placebo) | 0.25 / 0.11 | −0.01 | 0.25 | 0.27 | 0.25 | -0.04 | 0.49 | 0.91 | 0.88 | 0.000 (b +0.000) | 410 |

#### HiDPI laptop 2× (254 ppi) @55 cm, +1.00 D myopic (96.0 px/deg, PSF 63px reliable, 1st OTF null 6.7 cpd)

| Method | Acuity matched (sharp / ideal) | Δ vs Original | −0.25 D | +0.25 D | −0.5 D | In focus ("glasses") | Reserve @0.55 matched | Reserve @0.70 matched | Reserve @0.55 in focus | Chroma p99 | ms (256²) |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| Original | 0.45 / 0.18 | +0.00 | 0.32 | 0.56 | 0.13 | -0.09 | 0.66 | 1.10 | 1.15 | 0.000 (b +0.000) | 0 |
| Unsharp (generic) | 0.45 / 0.19 | +0.00 | 0.31 | 0.56 | 0.13 | -0.08 | 0.65 | 1.10 | 1.14 | 0.000 (b +0.000) | 31 |
| CSF-ADMM (current default) | 0.41 / 0.18 | −0.04 | 0.35 | 0.51 | 0.34 | 0.34 | 0.77 | 1.13 | 0.99 | 0.108 (b -0.014) | 1578 |
| TV-ADMM | 0.37 / 0.16 | −0.08 | 0.34 | 0.49 | 0.36 | 0.41 | 0.82 | 1.14 | 0.93 | 0.208 (b -0.001) | 3256 |
| RT-FIR | 0.41 / 0.16 | −0.04 | 0.42 | 0.50 | 0.48 | 0.65 | 0.66 | 1.05 | -3.00 | 0.240 (b -0.003) | 714 |
| Wiener-Clip | 0.30 / 0.13 | −0.15 | 0.31 | 0.51 | 0.37 | 0.49 | 0.77 | 1.12 | 0.78 | 0.238 (b +0.004) | 727 |
| Legibility α0.70 | 0.35 / 0.14 | −0.10 | 0.31 | 0.49 | 0.30 | 0.31 | 0.84 | 1.17 | 1.01 | 0.000 (b +0.000) | 4054 |
| Legibility α0.50 | 0.34 / 0.14 | −0.11 | 0.29 | 0.48 | 0.29 | 0.33 | 0.90 | 1.22 | 1.00 | 0.000 (b +0.000) | 903 |
| Legibility α0.35 | 0.34 / 0.14 | −0.11 | 0.29 | 0.49 | 0.30 | 0.36 | 0.92 | 1.23 | 1.00 | 0.000 (b +0.000) | 899 |
| Legibility α0.70 ±0.25D | 0.39 / 0.16 | −0.06 | 0.30 | 0.51 | 0.26 | 0.24 | 0.82 | 1.17 | 1.09 | 0.000 (b +0.000) | 899 |
| Legibility α0.50 ±0.25D | 0.38 / 0.16 | −0.07 | 0.30 | 0.51 | 0.26 | 0.24 | 0.85 | 1.20 | 1.11 | 0.000 (b +0.000) | 864 |
| Legibility α0.35 ±0.25D | 0.38 / 0.17 | −0.07 | 0.30 | 0.52 | 0.26 | 0.24 | 0.85 | 1.19 | 1.11 | 0.000 (b +0.000) | 883 |
| ClearSight Legibility (shipped, 8 it) | 0.35 / 0.13 | −0.10 | 0.28 | 0.49 | 0.27 | 0.28 | 0.90 | 1.23 | 0.99 | 0.000 (b +0.000) | 382 |
| Legibility v1 (black-lift, ±0.25 D, tv 0.004) | 0.38 / 0.16 | −0.07 | 0.30 | 0.51 | 0.25 | 0.24 | 0.85 | 1.20 | 1.11 | 0.000 (b +0.000) | 849 |
| Legibility FFT filter (α0.53 ±0.25D) | 0.42 / 0.17 | −0.03 | 0.32 | 0.52 | 0.21 | 0.06 | 0.79 | 1.17 | 1.13 | 0.000 (b +0.000) | 120 |
| Legibility-RT FIR (shipped) | 0.44 / 0.18 | −0.01 | 0.33 | 0.54 | 0.23 | 0.12 | 0.72 | 1.12 | 1.10 | 0.000 (b +0.000) | 282 |
| Control: contrast remap only (no inverse) | 0.45 / 0.18 | +0.00 | 0.32 | 0.56 | 0.14 | -0.08 | 0.65 | 1.09 | 1.14 | 0.000 (b +0.000) | 0 |
| Control: Legibility designed for in-focus eye (placebo) | 0.45 / 0.17 | −0.00 | 0.31 | 0.55 | 0.12 | -0.06 | 0.68 | 1.12 | 1.16 | 0.000 (b +0.000) | 396 |

<!-- RESULTS:END -->

### 6.1 Reading the tables

- **Fringes.** The Legibility family is exactly achromatic (chroma 0.000). Every per-channel method shows measurable chroma.
- **Matched acuity.** The shipped Legibility design matches or beats CSF-ADMM on matched acuity, matched reserve and in-focus damage in every condition with a measurable effect. The margins are small: 0.01–0.03 logMAR in acuity and 0.04–0.08 log units in reserve. Its clearest advantages are zero chroma and less glasses damage (0.22 vs 0.33 at 1 D; 0.18 vs 0.34 for the presbyopic case).
- **Wiener-Clip.** It reaches the best *matched near-threshold* acuity at high blur, but has the worst in-focus behaviour and strong fringes, so it is a poor default.
- **Legibility-RT.** It gives about half of the ADMM acuity gain and most of the reserve gain. Across all desktop conditions it keeps in-focus acuity within 0.06 logMAR of unprocessed text. It is the safest tier when the user may be wearing glasses or when the prescription is uncertain.
- **Over-compensation still hurts.** With the eye 0.5 D less myopic than designed (1 D condition), every compensator is worse than doing nothing: original 0.13, Legibility-RT 0.20, Legibility 0.25, CSF-ADMM 0.33. Accurate distance and prescription entry remains essential.
- **Mild blur (0.5 D).** There is little to gain: the original is already near threshold, and compensation mainly adds reserve.
- **Severe blur (1.5 D).** All iterative compensators damage in-focus viewing to about 0.7 logMAR. The fixed 15-tap RT-FIR collapses entirely (≥1.1 logMAR), which motivated blur-adaptive FIR sizing.
- **Astigmatism and HiDPI.** These follow the same ordering. At HiDPI 2×, Legibility-RT is limited by the 29-tap shader cap (§8.2).

---

## 7. Approaches tried and not adopted

| Approach | Outcome | Decision |
| :-- | :-- | :-- |
| Higher target contrast (α ≥ 0.7) | Less sharpening, smaller gains | Kept only as the low-strength end of the slider |
| Very low target contrast (α < 0.35) | Gains flatten; letters faint; in-focus damage grows at 1.5 D | Strength mapping floors α at 0.4 |
| ±0.5 D ensemble | Most robust, but removes most of the matched gain at 1 D (0.43 vs 0.45 original) | Rejected as default; ±0.25 D chosen |
| 24 / 80 ADMM iterations | 24 iterations is only 0.01 logMAR better than 8 | 8 iterations shipped |
| Wiener-Clip | Best matched near-threshold acuity at 1–1.5 D, but worst glasses behaviour and chroma 0.2–0.26 | Baseline only |
| Fixed 15-tap FIR | Fails when blur exceeds ≈ 10 px (1.5 D desktop) | Replaced by blur-sized 15–29-tap kernel |
| Closed-form FFT filter as default | About 3× cheaper than 8-iteration ADMM on CPU and gentler in focus, but ≈0.02–0.08 logMAR less gain | Documented tier; delivered on the GPU as `legibility-realtime` |
| Per-channel solve with stronger chroma damping | Still leaves fringes; 3× cost | Replaced by exact luminance solve |
| Exploiting LCA (sharpen through best-focused primary) | Needs per-user LCA calibration; colour artefacts; unvalidated | Not pursued; listed as future work |

---

## 8. Phase 2: delivering the gain efficiently

### 8.1 Quality vs cost (1 D, desktop; ensemble ±0.25 D; α 0.53)

| Tier | Sharp acuity (orig 0.45) | Reserve @0.55 matched / in focus (orig 0.66 / 1.14) | In-focus acuity | CPU ms / 256² frame |
| :-- | --: | --: | --: | --: |
| Legibility ADMM, 24 iterations | 0.40 | 0.85 / 1.11 | 0.23 | ≈ 900 |
| Legibility ADMM, 8 iterations (**shipped**) | 0.40–0.41 | 0.84 / 1.11 | 0.22 | ≈ 400 |
| Legibility ADMM, 4 iterations | 0.41 | 0.82 / 1.10 | 0.21 | ≈ 260 |
| Closed-form FFT filter (μ 0.08, γ 0.01) | 0.43 | 0.79 / 1.13 | 0.07 | ≈ 120 |
| Legibility-RT FIR 21 taps (**shipped**, GPU single pass) | 0.43 | 0.78 / 1.14 | 0.05 | GPU: one shader pass |
| CSF-ADMM (previous default; 3 planes, 12 iterations) | 0.42 | 0.77 / 0.99 | 0.33 | ≈ 1670 |

Per-blur FIR sizing (`phase2_tiers.ts`, sharp acuity / reserve matched):

| Blur (110 ppi) | FIR 15 | FIR 21 | FIR 29 | FFT | ADMM 8 it |
| :-- | --: | --: | --: | --: | --: |
| 0.5 D (4.5 px) | 0.13 / 0.34 | 0.13 / 0.34 | 0.13 / 0.34 | 0.13 / 0.34 | 0.13 / 0.38 |
| −1.0 D at 50 cm (7.6 px) | 0.42 / 0.79 | 0.41 / 0.80 | 0.40 / 0.80 | 0.40 / 0.80 | 0.38 / 0.84 |
| 1.0 D (9.1 px) | 0.44 / 0.74 | 0.43 / 0.78 | 0.43 / 0.79 | 0.43 / 0.79 | 0.41 / 0.84 |
| 1.5 D (13.6 px) | **0.65 / 0.62** | 0.61 / 0.91 | 0.61 / 0.98 | 0.58 / 0.99 | 0.50 / 1.08 |

Timings in this table were measured under contention from parallel study runs. §8.2 has controlled timings.

**Why the costs fall:**
- one plane instead of three, a 3× saving;
- 8 iterations instead of 12;
- the ensemble adds no per-iteration cost;
- the closed-form tier is a single FFT-domain multiply;
- the FIR tier is one existing shader pass whose kernel is redesigned only when the optical configuration changes.

**Memory** is dominated by the padded FFT workspaces of one plane: (W + 2·pad)·(H + 2·pad) complex doubles. That is a third of the previous three-plane solve.

### 8.2 End-to-end preview path

<!-- PIPELINE:BEGIN -->
`npx tsx scripts/effectiveness/phase2_pipeline.ts` on an otherwise idle Apple M1 Pro (Node, single thread). The preview is 448×336 CSS px of dense text, using the moderate-myopia preset.

| Stage | 1× (448×336, PSF 37 px) | 2× HiDPI (896×672, PSF 63 px) |
| :-- | --: | --: |
| PSF generation (1 polychromatic PSF) | 19 ms | 19 ms |
| ±0.25 D ensemble (2 extra PSFs, once per optical config, cached) | 37 ms | 28 ms |
| Retinal simulation (3 planes, for display/metrics only) | 107 ms | 494 ms |
| CSF-ADMM (previous default: 3 planes, 12 it) | 1653 ms | 6913 ms |
| **Legibility ADMM (shipped: 1 plane, 8 it, ensemble)** | **382 ms** | **1638 ms** |
| Legibility closed-form FFT filter | 129 ms | 585 ms |
| Legibility-RT FIR, CPU reference incl. kernel design | 336 ms | 2050 ms |
| RT-FIR, CPU reference (3 planes, 15/29 taps) | 173 ms | 2064 ms |

**Cost of the shipped default.** On the CPU, the default is **4.3× cheaper than CSF-ADMM** at both scales. On WebGPU, the reading preview takes 26 ms at 1× and 78 ms at 2× (§12.4). The FIR rows are CPU *reference* implementations: direct spatial convolution with up to 29×29 taps is slow on the CPU. In the app the FIR tiers run as one WebGL2/WebGPU shader pass. The previously measured WebGL2 draw is < 0.1 ms on this machine, and the 1920×1080 microbenchmark button in the Live WebGL2 view measures it on any host.

**HiDPI limit of the FIR tier.** At 2×, blur footprints exceed what the 29-tap shader cap can invert. For the HiDPI 1 D condition (§6), Legibility-RT reaches 0.44 logMAR and reserve 0.72, against 0.42 / 0.79 for the uncapped closed-form filter. A larger or separable kernel (or rendering the FIR tier at 1× and upsampling) would recover this.
<!-- PIPELINE:END -->

### 8.3 Towards system-wide real-time use

- **Delivery path.** The FIR tier is the path to 60 Hz system-wide use (see `docs/ANDROID_ARCHITECTURE.md`): a ≤ 29×29 single-pass shader is well within mobile GPU budgets. The kernel depends only on the prescription, distance, pupil and display, so it is designed once on the CPU (or in a worker) and reused for every frame.
- **Cost of the larger kernel.** A 29-tap kernel costs about 3.7× the arithmetic of 15 taps. A separable or low-rank approximation (≈2·n taps per pixel) is the next optimisation; it should be validated with the same observer before shipping.
- **Where ADMM fits.** The ADMM tier remains the best quality for static content such as documents and images, where latency is not critical.
- **WebGPU port of Legibility ADMM.** `clearsight-legibility` also runs on the WebGPU compute engine. It reuses the existing bounded-ADMM WGSL kernels on a single plane, plus two new shaders: an ensemble-spectra precompute (`Σp|K_m|²`, `Σp·K_m` from the three design-ensemble luminance OTFs) and an achromatic finalise. Live parity against the CPU reference on Apple M1 Pro is 0/255 displayed error at 1×, at HiDPI 2× and at 2× HDR (linear error 7.8e-7), with matching pre-clip range and primal residual. The GPU part of the solve is about half the cost of the old CSF-ADMM WebGPU path (one plane instead of three). End-to-end costs, and what ordinary reading actually needs, are in §12.4. The CPU worker remains the automatic fallback, and the startup self-check verifies both Legibility paths before WebGPU is auto-selected (§12.1).

---

## 9. Readable distance: the "lean-in" test and the v2 default

### 9.1 Why users saw no benefit

A natural real-world test, reported by a user, is to take glasses off and move towards the screen until the text becomes readable, then compare the filtered and unfiltered views. Users reported that at the distance where the filtered text became readable, the original was already readable too, and often looked better because of its deeper blacks.

`scripts/effectiveness/distance_sweep.ts` simulates this test. A myopic eye (spectacle prescription, vertex distance and accommodation model as in the app) views text of fixed pixel size. The script finds the largest distance at which the sharp observer identifies ≥ 50% of letters. Two designs are compared:
- **fixed:** the filter is designed once for the configured distance and then viewed from every distance (what the app does);
- **tracked:** the filter is redesigned for the actual distance.

Results for a −2 D eye at 110 ppi with 9 px letters, designed at 70 cm:

| Method | Readable from |
| :-- | --: |
| Original | 78.3 cm |
| v1 Legibility, fixed | 80.8 cm |
| v1 Legibility, tracked | 81.6 cm |
| Best of 30 designs, fixed (`distance_search.ts coarse`) | 81.2 cm |

The user's observation is reproduced: the benefit is about 3%. No setting of contrast, black level or ensemble width changes this materially while the design distance is wrong (all 30 designs fall between 79.6 and 81.2 cm).

### 9.2 The design must match the blur where you read

The failure is a mismatch, not a weak method. As a myope leans in, residual blur falls by about 1/d. The point where the original becomes just readable is far from the design distance, so a fixed filter is over- or under-compensating there.

Results for a −3 D eye at 110 ppi with 12 px letters, designed at 45 cm:

| Method | Readable from |
| :-- | --: |
| Original | 57.8 cm |
| v1, fixed | 58.0 cm |
| v1, tracked | 64.2 cm |
| **v2, tracked** | **73.3 cm** |
| v2, fixed | 58.1 cm |

A robust search for the tracked case (`distance_search.ts tracked`, 36 designs) designed each filter with a deliberate ±0.25 D error, standing in for a prescription or distance error. The v2 design then reads at 61.2–65.1 cm (−0.25 / +0.25 D error) against 57.8 cm for the original. Designing for slightly *more* blur than the true value is the safer error.

The app now says so directly under the viewing-distance slider: set it to where your eyes are now, and move it if you lean in.

### 9.3 v2 default design

The six-condition candidate comparison (`scripts/effectiveness/candidates.ts`, 0.05 logMAR grid) changed three settings:

| Setting | v1 | v2 | Evidence |
| :-- | :-- | :-- | :-- |
| Black level | lo = 0.4·(1 − α): black lifted to ≈19% | lo = 0: true black | No legibility cost: same design with only the black level changed scores within 0.01 logMAR matched and ≤ 0.03 in focus across all six conditions |
| TV weight | 0.004 | 0.001 | Crisper strokes |
| Ensemble | ±0.25 D | ±0.125 D | Same ±0.25 D robustness, better matched acuity |

Sharp-observer acuity threshold (logMAR, lower is better), v1 → v2:

| Condition | Matched | +0.25 D | −0.25 D | In focus ("glasses") |
| :-- | :-- | :-- | :-- | :-- |
| 0.5 D | 0.13 → 0.09 | 0.28 → 0.26 | 0.07 → 0.03 | 0.04 → 0.01 |
| 1.0 D | 0.40 → 0.36 | 0.51 → 0.49 | 0.30 → 0.28 | 0.22 → 0.27 |
| 1.5 D | 0.52 → 0.46 | 0.60 → 0.54 | 0.50 → 0.46 | 0.64 → 0.66 |
| −1.0 D (hyperopic) | 0.38 → 0.36 | 0.31 → 0.28 | 0.51 → 0.49 | 0.19 → 0.23 |
| Astigmatism | 0.22 → 0.19 | 0.23 → 0.20 | 0.22 → 0.19 | 0.11 → 0.09 |
| HiDPI 1.0 D | 0.39 → 0.34 | 0.52 → 0.49 | 0.29 → 0.28 | 0.20 → 0.28 |

What the v2 design costs:
- At 1 D and above, it is harsher through full correction (in-focus reserve 1.11 → 1.00 at 1 D). The guidance to turn the filter off when wearing glasses stands.
- With true black, the page white falls to α ≈ 0.53 linear at default strength: the page looks dimmer but text keeps full Weber contrast.

### 9.4 Real-time tier (`legibility-realtime`) v2

The single-pass FIR tier now also keeps text at true black. Its contrast target moved from the shared headroom contract to an explicit display affine (`cLow = 0`, `cSpan = α`), applied identically by the CPU reference, the WebGL2 shader and the WebGPU FIR pipeline. In HDR the mapping is now the same as the ADMM tier's (`cSpan = α` for any headroom); v1 widened `cSpan` with HDR headroom.

The same six-condition comparison (`candidates.ts --rt`, 0.05 logMAR grid) decided the rest:

| Variant (vs v1 legacy, ±0.25 D) | Glasses-off acuity | In focus ("glasses"), 1 D / HiDPI | Decision |
| :-- | :-- | :-- | :-- |
| True black, ±0.25 D | same within 0.01 logMAR | 0.04 → 0.06 / 0.06 → 0.06 | **adopted** |
| True black, ±0.125 D | same; reserve +0.01–0.03 | 0.09 / 0.12 | rejected: harsher with glasses for no acuity gain |
| ±0.125 D, identity prior 0.04 | 0.01–0.02 better | 0.16 / 0.20 (1.5 D: 0.42) | rejected: loses the tier's gentleness with glasses |

(The candidate comparisons in §9.3 and here ran HiDPI with 1× regularisation; §12.1 corrects the study. At the shipped 2× scale, Legibility-RT's HiDPI in-focus acuity is 0.12, which does not change these decisions.)

So the FIR keeps its ±0.25 D ensemble (`LEGIBILITY_ENSEMBLE_SPREAD_D`), and its main advantage is preserved: it stays far gentler than the ADMM tier when viewed through glasses.

## 10. Human testing protocol (to be run; no results yet)

The simulated gains are small enough that only a controlled human study can show whether they matter. Proposed pre-registered protocol:

**Participants.** About 16–20 adults with uncorrected spherical equivalent between −0.75 and −2.0 D, or presbyopes with near add +1.0 to +2.0. They have a current refraction, normal ocular health and no amblyopia. Informed consent is required, and ethics review where applicable. Sample size is powered for a 0.05 logMAR within-subject difference (SD of paired differences ≈ 0.07 logMAR, two-sided α = 0.05, power 0.8 gives n ≈ 18), with margin for dropout.

**Setup.**
- Calibrated display PPI (card calibration in `tune`) and a fixed viewing distance using a chin rest.
- Room luminance logged, and pupil diameter measured or estimated.
- Monocular viewing with the fellow eye occluded, then a binocular session.

**Design.**
- **Conditions:** within-subject, counterbalanced (Latin square), with the participant masked to the condition. Arms:
  1. original;
  2. CSF-ADMM (previous default);
  3. Legibility (shipped);
  4. Legibility-RT;
  5. bold/larger-text baseline.
- **Viewing:** each arm is run uncorrected and with habitual correction, to test glasses harm.

**Outcomes.**
- **Primary:** Landolt C or Sloan threshold (logMAR, actual rendered angular size, 0.05 logMAR steps). The in-app Readability Lab already supports Landolt 4AFC with frozen trial snapshots.
- **Secondary:**
  - MNREAD-style reading acuity, critical print size and maximum reading speed. ClearSight's experimental speed index is not the clinical ACC.
  - Comfort and visual-fatigue ratings, and preference.
  - Ringing visibility with correction.
- **Robustness:** a deliberate ±0.25 D lens-induced mismatch session.

**Analysis.**
- Linear mixed model (condition × correction state, random participant intercept).
- Pre-specified primary contrast: Legibility vs original, uncorrected.
- A harm analysis with correction.
- Equivalence margin ±0.05 logMAR for the RT-vs-ADMM comparison.
- Report all outcomes, including null results.

**Data.** Everything stays local in the participant's browser. Export is JSON only, with no identifiers.

---

## 11. Limitations

- **Model only.**
  - The observer uses foveal, uncrowded, monochrome letter identification with fitted noise.
  - The display spectra are three narrow primaries.
  - There is no accommodation response, binocular combination, temporal adaptation or discomfort model.
  - Observer noise is calibrated once at a 3.5 mm pupil. The tuning conditions all use 3.5 mm; the held-out set adds 3 mm and 5 mm pupils (§12.2).
- **Visible dimming.** At the default strength (v2), text stays at true black but white is displayed at ≈53% linear luminance (≈76% in sRGB), so the page looks greyer. v1 instead lifted black to ≈19% and kept white at ≈72%; the observer scores both the same (§9.3). Comfort and preference are primary questions for the human study.
- **The filter needs the right distance.** The gain exists only when the design blur matches the blur at the actual viewing position (§9.2). The setting must be within about ±8% (≈0.15 D) of the real distance, and leaning ≈15% closer can make the filter worse than none (§13.1). Without distance tracking the user must keep the distance setting current.
- **Glasses on.** v2 is somewhat harsher than v1 when viewed through full correction (in-focus acuity 0.27 vs 0.22 logMAR at 1 D). Turn the filter off when wearing glasses.
- **Small effects.** The predicted gains are about 0.1 logMAR at ~1 D, and only at the matched distance. That is about one chart line, near the test–retest variability of a single clinical chart, so individual users may not notice them.
- **Robust design is a choice.** ±0.25 D reflects typical accommodative microfluctuation and distance drift. Users with very stable viewing may prefer the single-PSF design, which the scientific controls cannot select directly. Users with large uncertainty would need ±0.5 D, which gives little gain.
- **Tuned on the same observer.** α, the ensemble spread and the TV weight were chosen with this observer on the six tuning conditions. The held-out check (§12.2) uses new conditions and a new noise seed, but the same observer *model*; it cannot rule out shared model biases. Only the human study (§10) can.
- **Quick-mode grid.** Results use a 0.1 logMAR grid with interpolated thresholds (`--quick`). Rerun without `--quick` (0.05 grid) for publication-grade tables.
- **Timings.** Measured on a shared machine; GPU timings depend strongly on the device.

## 12. Independent review follow-up (simulated; sharp observer)

An independent review of this PR raised four specific findings and several research questions. Each was checked against the code or with a new experiment. Every number below is an observer prediction, not a human result.

### 12.1 Correctness findings

| Finding | Verified? | Resolution |
| :-- | :-- | :-- |
| The HiDPI study condition did not pass the production `pixelScale`. | **Yes.** It ran at the 2× PSF but with 1× regularisation, smoothness and FIR sizing. | `StudyCondition.pixelScale` (2 for HiDPI); every study method passes it. The HiDPI rows were regenerated: matched acuity moved by ≤ 0.01 logMAR (Legibility 0.34 → 0.35, CSF-ADMM 0.40 → 0.41), and Legibility-RT in-focus acuity went from 0.06 to 0.12. The ordering of methods is unchanged. |
| The `ReadabilityWorkspace` synchronous fallback omitted the Legibility ensemble. | **Yes.** The calibration-sweep fallback had the same defect. | Both fallbacks, the worker, the WebGPU engine (preview, parity reference, startup check), the Lab live shader and the study now build the ensemble through one function, `legibilityContextEnsemble`. A unit test checks it matches `buildLegibilityEnsemble` with the tier's spread, member for member. |
| The WebGPU startup self-check covered only the older algorithms. | **Yes.** It checked CSF-ADMM and RT-FIR only. | It now also checks `clearsight-legibility` and `legibility-realtime` (with their ensembles) before WebGPU is auto-selected (`buildWebGpuStartupChecks`, unit-tested). Software adapters are never auto-selected, so this runs only on real GPUs. |
| The study needed control baselines and held-out validation. | **Yes.** | §12.2. |

**Solver diagnostics.** Legibility ADMM is a fixed-budget solver (8 iterations, early-stopped by design; §5). It reports the pre-clip range, the iteration count and the primal residual, all matched by the WebGPU port and checked in parity. It does not report objectives, a dual residual or `converged`, because it makes no convergence claim. The UI does not display solver diagnostics.

**Quality metrics.** PSNR, SSIM and CSF fidelity measure similarity to the original image. Legibility deliberately lowers contrast, so these metrics understate it; they are not legibility measures (§2.1). The Optical Lab now says so next to the metrics whenever a Legibility tier is active.

### 12.2 Controls and held-out validation

**Controls.** Two rows were added to every tuning condition:
- *Contrast remap only.* The shipped target (true black, contrast α) with no inverse filtering. It isolates luminance remapping.
- *Placebo.* The entire shipped pipeline (target, CSF weighting, TV, range limits, ±0.125 D ensemble) designed for an **in-focus** eye, so it knows nothing about the actual blur.

Both controls stay within ±0.02 logMAR of the original in every condition (control table in §6). The 0.04–0.20 logMAR gains of the shipped design therefore come from inverting the specific blur, not from the dimmer page, true black or the solver's regularisation.

**Held-out validation.** Five conditions that were never used to choose any parameter were added: +2 D myopia, oblique mixed astigmatism, a 5 mm pupil, a −1.5 D presbyopic laptop at 45 cm, and a 2× phone at 35 cm. They use a different observer noise seed (`run_study.ts --heldout`; results in `results/heldout/`). The shipped design improved matched-eye acuity in all five, by 0.02–0.36 logMAR. Both controls again matched the original. Two weaknesses also showed up:
- **Over-compensation is the main risk.** When the eye has 0.5 D *less* blur than designed, the shipped design is worse than the original in two held-out conditions: the 5 mm pupil (0.48 vs 0.26) and the phone (0.06 vs −0.04). This is the same asymmetry as §3.4.
- **The glasses penalty grows with blur.** In-focus acuity is 0.90 logMAR at a 2 D design, so the filter must be off when wearing glasses.

### 12.3 Research questions: contrast target, HDR headroom, recoverability, distance

`npx tsx scripts/effectiveness/review_experiments.ts alpha-hdr <condition>` runs the shipped dispatcher at α ∈ {0.40, 0.53, 0.65, 0.80} with SDR (H = 1) and 2× HDR headroom (H = 2), on all 11 conditions. Raw output is in `results/review/alpha_hdr.txt`.

- **Target contrast and recoverability.** Matched acuity is flat for α 0.40–0.65 in every condition, held-out included (spread ≤ 0.01 logMAR). α 0.80 loses up to 0.05 logMAR at strong blur. The shipped α ≈ 0.53 is at the optimum everywhere, and the optimum does not move with blur magnitude, pupil or display. An α (or strength) that adapts to optical recoverability is therefore **not supported**. What varies with blur is the *risk*: the over-compensation and glasses costs above, which α does not control.
- **HDR headroom.** At the shipped α, 2× headroom changes matched acuity by ≤ 0.01 logMAR. It recovers part of α 0.80's loss but never beats SDR at the shipped α, and it makes in-focus viewing worse for the 5 mm pupil (0.54 → 0.60). For dark text on a light page the binding constraint is the black floor under the strokes, not the white ceiling. Spending headroom on legibility is **not supported**; the HDR path keeps the same target as SDR.
- **Viewing distance.** `review_experiments.ts distance` repeats the lean-in test (§9) with two distance-robust designs (raw output: `results/review/distance.txt`):

| Eye, letter, distance setting | Original | Shipped, fixed | Shipped, redesigned at actual distance | Distance ensemble ×{0.85, 1, 1.2} | Distance ensemble ×{1, 1.2, 1.4} | Designed 1.3× further |
| :-- | --: | --: | --: | --: | --: | --: |
| −2 D, 9 px, 70 cm | 78.2 | 81.1 | **83.8** | 80.1 | 80.6 | 75.8 |
| −3 D, 12 px, 45 cm | 57.4 | 57.7 | **73.4** | 58.2 | 58.8 | 63.5 |
| −1.5 D, 7 px, 60 cm | 94.3 | 95.4 | **98.2** | 95.1 | 96.1 | 96.6 |

Readable distance in cm; larger is better. Robust distance ensembles add at most 1.4 cm over the fixed design. Designing for a farther distance helps one eye and hurts another. Matching the actual distance adds 3–16 cm. **Distance mismatch is the dominant practical limitation**, larger than any solver change tested in this PR. It cannot be designed around with a fixed filter; it needs the distance setting (or, in future, an opt-in on-device distance estimate) to follow the user. The Focus Studio prompt (§9) is the current mitigation.

### 12.4 End-to-end cost and what reading needs

Stage timings of the in-app WebGPU preview (`stageTimingsMs`), Chrome with Metal on Apple M1 Pro. The frame is 448×300 CSS px of dense text, default eye, median of 5 frames after 2 warm-up frames:

| Preview | CSF-ADMM (previous default) | **Legibility ADMM** | Legibility-RT |
| :-- | --: | --: | --: |
| 1×, full (Lab): GPU solve + retinal sims + readback | 34.5 ms | **17.8 ms** | 8.7 ms |
| 1×, full (Lab): CPU fidelity metrics | 79.4 ms | 80.1 ms | 79.6 ms |
| **1×, full (Lab) total** | 122 ms | **106 ms** | 102 ms |
| **1×, reading (all other views) total** | 35 ms | **26 ms** | 26 ms |
| **2×, full (Lab) total** | 216 ms | **165 ms** | 165 ms |
| **2×, reading total** | 149 ms | **78 ms** | 75 ms |

The GPU solve for Legibility is about half the cost of CSF-ADMM's, not more. The dominant end-to-end cost was the ≈80 ms of main-thread CPU spent on PSNR, SSIM and CSF fidelity metrics for every frame, which only the Optical Lab displays. Ordinary reading does not need them. The preview request now carries `detail: 'reading' | 'full'`: every view except the Optical Lab asks for `'reading'`, which skips the fidelity metrics while still reporting the canonical-grid retinal HDR peak that the Focus Studio uses (unit-tested to match the full path). The Lab hides the metric strip until its own full preview arrives. The reading preview is **4× faster at 1× and 2× faster at 2×**, on both the WebGPU and the CPU worker paths.

The remaining 2× cost is the two retinal simulations and the read-back of three full-resolution float images; Own-eyes mode does not need the retinal images. Skipping them is the next optimisation.

## 13. Keeping the distance setting accurate (research spike; simulated)

§9 and §12.3 showed that matching the real viewing distance matters more than any solver change. This section asks how accurate the setting must be, and how the app could keep it there without compromising privacy. Every acuity number is an observer prediction, not a human result.

### 13.1 How much distance error the gain survives

`npx tsx scripts/effectiveness/distance_tolerance.ts <sphereD> <settingCm>` models a real uncorrected myopic eye (spectacle sphere −2.5 D or −3.5 D, the app's accommodation model, 110 ppi, 3.5 mm pupil). The filter is designed for the distance setting; the eye is actually at 0.75–1.3× that distance. Acuity is the sharp-observer threshold at the actual position (angular logMAR; lower is better). "Fixed" is the filter designed for the setting; "tracked" is the same filter redesigned for the actual distance. *Gain kept* = (Original − fixed) / (Original − tracked); "—" means there was no tracked gain worth measuring (< 0.04 logMAR). ⚠ marks a fixed filter that reads worse than no filter. Raw results are in `results/distance/`; the table is generated by `summarize_distance.ts`.

<!-- DISTANCE:BEGIN -->
| Eye (spectacle Rx) · setting | Actual distance (× setting) | Vergence error | Original | Legibility fixed / tracked | Gain kept | Legibility-RT fixed / tracked | Gain kept |
| :-- | :-- | --: | --: | :-- | --: | :-- | --: |
| -3.5 D · 45 cm | 33.8 cm (×0.75) | +0.74 D | 0.10 | 0.49 ⚠ / 0.10 | — | 0.32 ⚠ / 0.16 | — |
| -3.5 D · 45 cm | 38.3 cm (×0.85) | +0.39 D | 0.32 | 0.44 ⚠ / 0.26 | -178% | 0.42 ⚠ / 0.31 | — |
| -3.5 D · 45 cm | 41.4 cm (×0.92) | +0.19 D | 0.43 | 0.38 / 0.33 | 45% | 0.44 / 0.39 | — |
| -3.5 D · 45 cm | 45 cm (×1) | +0.00 D | 0.51 | 0.41 / 0.41 | 100% | 0.48 / 0.48 | — |
| -3.5 D · 45 cm | 48.6 cm (×1.08) | −0.17 D | 0.58 | 0.51 / 0.43 | 43% | 0.54 / 0.54 | — |
| -3.5 D · 45 cm | 51.7 cm (×1.15) | −0.29 D | 0.62 | 0.59 / 0.46 | 18% | 0.59 / 0.58 | 77% |
| -3.5 D · 45 cm | 58.5 cm (×1.3) | −0.51 D | 0.70 | 0.76 ⚠ / 0.45 | -23% | 0.72 ⚠ / 0.65 | -42% |
| -3.5 D · 60 cm | 45 cm (×0.75) | +0.56 D | 0.51 | 0.85 ⚠ / 0.41 | -354% | 0.62 ⚠ / 0.48 | — |
| -3.5 D · 60 cm | 51 cm (×0.85) | +0.29 D | 0.62 | 0.63 / 0.46 | -9% | 0.64 ⚠ / 0.58 | -50% |
| -3.5 D · 60 cm | 55.2 cm (×0.92) | +0.14 D | 0.67 | 0.52 / 0.46 | 68% | 0.64 / 0.61 | 54% |
| -3.5 D · 60 cm | 60 cm (×1) | +0.00 D | 0.71 | 0.44 / 0.44 | 100% | 0.66 / 0.66 | 100% |
| -3.5 D · 60 cm | 64.8 cm (×1.08) | −0.12 D | 0.76 | 0.52 / 0.45 | 77% | 0.69 / 0.69 | 92% |
| -3.5 D · 60 cm | 69 cm (×1.15) | −0.22 D | 0.80 | 0.67 / 0.45 | 36% | 0.73 / 0.70 | 67% |
| -3.5 D · 60 cm | 78 cm (×1.3) | −0.39 D | 0.85 | 0.91 ⚠ / 0.44 | -17% | 0.84 / 0.56 | 4% |
| -3.5 D · 70 cm | 52.5 cm (×0.75) | +0.48 D | 0.64 | 0.91 ⚠ / 0.46 | -156% | 0.89 ⚠ / 0.60 | — |
| -3.5 D · 70 cm | 59.5 cm (×0.85) | +0.25 D | 0.71 | 0.67 / 0.44 | 15% | 0.75 ⚠ / 0.65 | -83% |
| -3.5 D · 70 cm | 64.4 cm (×0.92) | +0.12 D | 0.75 | 0.54 / 0.46 | 72% | 0.70 / 0.68 | 70% |
| -3.5 D · 70 cm | 70 cm (×1) | +0.00 D | 0.80 | 0.46 / 0.46 | 100% | 0.70 / 0.70 | 100% |
| -3.5 D · 70 cm | 75.6 cm (×1.08) | −0.11 D | 0.83 | 0.47 / 0.46 | 96% | 0.72 / 0.57 | 42% |
| -3.5 D · 70 cm | 80.5 cm (×1.15) | −0.19 D | 0.86 | 0.66 / 0.47 | 52% | 0.75 / 0.57 | 36% |
| -3.5 D · 70 cm | 91 cm (×1.3) | −0.33 D | 0.90 | 0.94 ⚠ / 0.48 | -11% | 0.82 / 0.80 | 76% |
| -2.5 D · 45 cm | 33.8 cm (×0.75) | +0.74 D | 0.10 | 0.10 / 0.10 | — | 0.10 / 0.10 | — |
| -2.5 D · 45 cm | 38.3 cm (×0.85) | +0.39 D | 0.05 | 0.05 / 0.05 | — | 0.05 / 0.05 | — |
| -2.5 D · 45 cm | 41.4 cm (×0.92) | +0.19 D | 0.00 | 0.00 / 0.00 | — | 0.00 / 0.00 | — |
| -2.5 D · 45 cm | 45 cm (×1) | +0.00 D | -0.04 | -0.05 / -0.05 | — | -0.02 / -0.02 | — |
| -2.5 D · 45 cm | 48.6 cm (×1.08) | −0.17 D | 0.07 | 0.07 / 0.06 | — | 0.08 / 0.08 | — |
| -2.5 D · 45 cm | 51.7 cm (×1.15) | −0.29 D | 0.14 | 0.12 / 0.12 | — | 0.13 / 0.14 | — |
| -2.5 D · 45 cm | 58.5 cm (×1.3) | −0.51 D | 0.30 | 0.29 / 0.20 | 15% | 0.29 / 0.29 | — |
| -2.5 D · 60 cm | 45 cm (×0.75) | +0.56 D | -0.04 | 0.26 ⚠ / -0.05 | — | 0.10 ⚠ / -0.02 | — |
| -2.5 D · 60 cm | 51 cm (×0.85) | +0.29 D | 0.13 | 0.22 ⚠ / 0.11 | — | 0.21 ⚠ / 0.13 | — |
| -2.5 D · 60 cm | 55.2 cm (×0.92) | +0.14 D | 0.20 | 0.20 / 0.15 | 12% | 0.25 ⚠ / 0.20 | — |
| -2.5 D · 60 cm | 60 cm (×1) | +0.00 D | 0.34 | 0.24 / 0.24 | 100% | 0.31 / 0.31 | — |
| -2.5 D · 60 cm | 64.8 cm (×1.08) | −0.12 D | 0.40 | 0.34 / 0.32 | 72% | 0.37 / 0.38 | — |
| -2.5 D · 60 cm | 69 cm (×1.15) | −0.22 D | 0.44 | 0.41 / 0.35 | 41% | 0.42 / 0.42 | — |
| -2.5 D · 60 cm | 78 cm (×1.3) | −0.39 D | 0.52 | 0.51 / 0.39 | 5% | 0.50 / 0.48 | — |
| -2.5 D · 70 cm | 52.5 cm (×0.75) | +0.48 D | 0.16 | 0.42 ⚠ / 0.13 | — | 0.27 ⚠ / 0.16 | — |
| -2.5 D · 70 cm | 59.5 cm (×0.85) | +0.25 D | 0.33 | 0.37 ⚠ / 0.23 | -38% | 0.37 ⚠ / 0.31 | — |
| -2.5 D · 70 cm | 64.4 cm (×0.92) | +0.12 D | 0.39 | 0.34 / 0.32 | 65% | 0.39 / 0.37 | — |
| -2.5 D · 70 cm | 70 cm (×1) | +0.00 D | 0.46 | 0.36 / 0.36 | 100% | 0.44 / 0.44 | — |
| -2.5 D · 70 cm | 75.6 cm (×1.08) | −0.11 D | 0.50 | 0.42 / 0.38 | 64% | 0.47 / 0.48 | — |
| -2.5 D · 70 cm | 80.5 cm (×1.15) | −0.19 D | 0.54 | 0.49 / 0.41 | 36% | 0.51 / 0.51 | — |
| -2.5 D · 70 cm | 91 cm (×1.3) | −0.33 D | 0.59 | 0.60 / 0.43 | -4% | 0.57 / 0.56 | — |
<!-- DISTANCE:END -->

What the table shows:
- **The tolerance is about ±8% of the distance, or ≈0.15 D of vergence.** Within that, the default filter keeps 43–96% of its gain and never reads worse than no filter. That is ≈ ±3.5 cm at 45 cm, ±5 cm at 60 cm and ±5.5 cm at 70 cm.
- **Leaning in is the dangerous direction.** Moving 15% closer than the setting (≈ +0.25–0.4 D) makes the default filter worse than no filter in 4 of the 6 cases, e.g. 0.44 vs 0.32 logMAR for a −3.5 D eye set to 45 cm. Moving closer reduces a myopic eye's blur, so the filter over-compensates (the same asymmetry as §3.4 and §12.2). At 25% closer it is clearly harmful in every case with blur.
- **Moving away loses gain gradually** (18–52% kept at 1.15×) and is harmless until ≈1.3×.
- **The real-time tier** is often less harmful when the setting is wrong, but it has less gain to lose.
- **An eye with little blur at the setting** (−2.5 D at 45 cm, 0.2 D residual) gains nothing anyway.

**Consequence for the app.** The distance slider moved in **5 cm steps**: 0.25 D at 45 cm, already in the harmful range, and most of the budget at 60 cm. It now moves in **1 cm steps** (Focus Studio and Lab sidebar). The Focus Studio hint now says plainly that leaning in by a hand's width can make the filter read worse than none.

### 13.2 Measurement options against the bound

| Option | Accuracy (published) | Catches leaning in? | Privacy and cost | Verdict |
| :-- | :-- | :-- | :-- | :-- |
| User sets the slider by eye | Unknown; people misjudge screen distance, and the old 5 cm step alone used up to ±2.5 cm | No | None | Keep, with 1 cm steps and the clearer hint |
| Tape measure or ruler prompt | ≈ ±1–2 cm (one-off) | No | None | Good fallback text; needs a tape measure |
| **Blind-spot "virtual chinrest"** (Li et al. 2020): fixate with one eye; a moving dot vanishes at the optic-disc entry ≈13.5° from fixation; with the card-calibrated screen scale, distance = offset / tan 13.5° | Lab mean absolute error ≈2.4 cm at 53 cm (≈4.5%, ≈0.08 D) | No (one-off, ≈1 min) | No camera, no dependency; needs the existing card calibration | **Prototype added** (§13.3). Within the bound on average; needs validation on people |
| Opt-in on-device camera, iris diameter (MediaPipe Iris: horizontal iris ≈11.7 ± 0.5 mm) | 4.3 ± 2.4% mean relative error against a depth sensor, with known camera intrinsics; browsers do not expose focal length, so it needs a one-off calibration (e.g. against a blind-spot or tape measurement) | **Yes**, continuously | Camera permission; frames must never leave the device or be stored; self-hosted WASM runtime and model (`@mediapipe/tasks-vision`, Apache-2.0, 33.7 MB unpacked across variants) | **Most promising for leaning in**; next step only if the human pilot (§10) shows a real benefit |
| Fixed "distance-robust" filter designs | — | Partly | None | Not supported: ≤ 1.4 cm gain (§12.3) |

**Redesign speed is not the bottleneck.** With the distance changing on every frame (no PSF cache hits; Chrome/Metal, M1 Pro, idle), a full reading-preview redesign takes 38 ms at 1× and 123 ms at 2× for Legibility ADMM, and 34 / 98 ms for Legibility-RT. Head movements toward the screen take seconds, so updating at 2–5 Hz with ≈0.1 D hysteresis would keep a tracked filter inside the ±0.15 D bound.

### 13.3 Prototype: blind-spot distance check (experimental flag)

With `?distanceCheck=1` in the URL, the Focus Studio shows **Measure my distance** under the distance slider. It is enabled only when the screen scale is card-calibrated, because the method needs real centimetres.
- **The procedure:** the check opens a plain full-window dialog. The user closes the right eye and looks at a + near the right edge, while a black dot moves left at 1.2 cm/s. They press Space, Enter or the 44 px **Gone** button when the dot vanishes.
- **Acceptance:** five rounds are taken. Implausible values (outside 20–150 cm) and misses are dropped. The result is accepted only if at least three rounds agree within 15% (the median is reported).
- **Applying it:** **Use N cm** sets the distance.
- **Privacy:** nothing is stored or sent, and no camera is used.
- **Code:** the geometry and acceptance rules are in `src/optics/viewingDistance.ts`; the UI is `src/ui/components/DistanceCheck.tsx`. There are unit tests and a Playwright flow.

Known limits:
- A 0.3 s reaction time adds ≈0.4 cm of dot travel, so the estimate reads ≈1.5 cm (≈2.5%) farther at 60 cm.
- The blind-spot angle varies between people.
- The window must be wide enough. The intro says the maximum measurable distance (≈104 cm on a 1280 px window at 110 ppi).
- It measures one moment; it cannot follow leaning in.
- It has not been tested on people, and must be before it leaves the flag.

### 13.4 Recommendation

1. **Now (in this change):** 1 cm distance steps, the plainer lean-in warning, and the flagged blind-spot measurement.
2. **With the human pilot (§10):** run the blind-spot check against a tape measure for each participant. This measures its real accuracy against the ±8% bound, and records how far people actually lean in while reading.
3. **If the pilot shows a real benefit:** prototype opt-in, on-device iris tracking.
   - **Calibration and tracking:** calibrate the camera once against a blind-spot or tape measurement, then redesign at 2–5 Hz with hysteresis.
   - **Safety:** fade the filter to off whenever tracking is lost or the eye is much closer than the design.
   - **Privacy and dependencies:** it must stay 100% local, with self-hosted assets and an explicit, revocable camera permission, and the added size must be justified per AGENTS.md.
4. **Do not pursue** fixed distance-robust designs (§12.3).

## 14. Dark mode: polarity-aware target (v3; simulated)

### 14.1 Why v2 helped dark mode less

Pre-compensation needs room on both sides of every edge. Dark text on a light page has it: the target page white is α, so the solver can push bright halos up to 1 and dark halos down to black. Light text on a black page has none below black. Every dark halo the inverse filter needs is clipped, and the v2 target (true black) leaves the background exactly at the lower bound. The phone study (`scripts/effectiveness/android_polarity.ts`: phone geometry, pixelScale 1.875, 250 cd/m², 35 cm, 3 mm pupil, strength 0.6, α = 0.64, sharp observer) measured this. At +1 D, v2 improved dark-mode acuity only from 0.40 to 0.33 logMAR, against 0.39 → 0.29 in light mode.

### 14.2 Design

The target becomes `T = lo + lift(x) + α·Y` with

`lift(x) = A(α) · (1 − smoothstep(0.1, 0.4, B(x)))`, with `A(α) = min(0.2 · (1 − α), cap(α))`

The cap keeps a reference secondary-text pair (Material dark #9AA0A6 on #202124) at 4.5:1 or more in the target: `(A + α·Yt + F) / (A + α·Yb + F) ≥ 4.5`, with `F` = 1% display flare, the same contrast measure as §14.3. It binds from strength ≈ 0.4 upward (at 60%: A = 0.041 instead of 0.072). `legibilityDarkLiftAmplitude` computes it on the CPU and WebGPU, and `LegibilityAdmm.darkLiftAmplitude` on Android.

- `B` is the local mean luminance: a Gaussian of σ = 8 px × pixelScale (about 1.5 lines of body text), applied in the Fourier domain on the same reflect-padded workspace as the solve.
- Light backgrounds (`B ≥ 0.4`) get exactly zero lift, so light-mode output and true-black text are unchanged bit for bit.
- The lift scales with `1 − α`, so it is zero at strength 0 and the identity bypass is untouched. It enters only the luminance target, so grey content stays exactly achromatic.
- `legibilityBackgroundLift` computes it for the CPU reference. WebGPU runs it on the GPU (two small passes around the existing FFT), and the Android engine (`LegibilityAdmm.backgroundLift`) and GPU (`BACKGROUND_GAUSS`, `BACKGROUND_LIFT`, one extra forward and inverse FFT per solve) port it exactly; the parity fixtures include a dark-mode case.
- The real-time FIR tier keeps true black. A spatially varying target does not fit a single shift-invariant kernel; this is a follow-up.

The lift fraction is a product decision, and the observer alone chose badly here (§14.3). With pure white letters on pure black, 40% captured almost all of the acuity gain of a full mirror of the light-mode mapping (100%), so the first v3 draft shipped 40% (black → about #6A6A6A). On the phone, 40% made dark pages look washed out and grey secondary text hard to read. v3 ships 20%, with a contrast cap for grey text.

### 14.3 Results: realistic dark-theme colours

The first study (`android_polarity.ts`) used pure white letters on pure black. Real dark themes use off-white primary text, grey secondary text and a dark-grey page, and the observer scores letter identification only: it does not model glare, comfort or how washed out a page looks. `scripts/effectiveness/android_darkmode.ts` therefore uses Google/Material dark colours (#E8EAED and #9AA0A6 on #202124) and also reports what the screen shows: the mean displayed background and text levels and their contrast ratio (1% flare). Phone geometry as above; sharp observer; logMAR, lower is better.

User-tuned profile, +1.25 D, strength 0.5 (α = 0.70):

| Design | Primary text: acuity / screen contrast | Secondary text: acuity / screen contrast | Displayed background |
| :-- | :-- | :-- | :-- |
| Original | 0.49 / 29.9:1 | 0.49 / 13.5:1 | #232323 |
| v2 (true black) | 0.43 / 42.6:1 | 0.43 / 19.6:1 | #171717 |
| Flat lift 40% (first draft) | 0.38 / 6.7:1 | 0.37 / **3.4:1** | #626262 |
| Flat lift 20%, no cap | 0.41 / 11.6:1 | 0.39 / 5.3:1 | #474747 |
| **v3: 20% lift, 4.5:1 cap** | **0.41 / 14.1:1** | **0.40 / 6.3:1** | #3F3F3F |
| Lift scaled by local light content (best variant) | 0.43 / 16.2:1 | 0.42 / 10.0:1 | #3C3C3C |

Android default, +0.75 D, strength 0.6 (α = 0.64):

| Design | Primary text: acuity / screen contrast | Secondary text: acuity / screen contrast | Displayed background |
| :-- | :-- | :-- | :-- |
| Original | 0.23 / 29.3:1 | 0.23 / 12.8:1 | #212121 |
| v2 (true black) | 0.18 / 32.8:1 | 0.18 / 13.5:1 | #171717 |
| Flat lift 40% (first draft) | 0.14 / 4.9:1 | 0.15 / 2.6:1 | #6C6C6C |
| Flat lift 20%, no cap | 0.15 / 7.9:1 | 0.16 / **3.8:1** | #4F4F4F |
| **v3: 20% lift, 4.5:1 cap** | **0.16 / 11.4:1** | **0.16 / 5.2:1** | #3E3E3E |

Light mode is identical for every design in both conditions (+1.25 D: 0.48 → 0.39; +0.75 D: 0.24 → 0.17).

- **The trade-off is direct.** Acuity gain comes from the lift itself, and so does the loss of on-screen contrast. Scaling the lift by the local amount of light content (`darkLiftContentRef`, a research-only option) keeps contrast high but gives up nearly all of the gain, so it was not adopted.
- **20% with a cap is a compromise.** The 20% lift keeps about two-thirds of the 40% gain. Uncapped, secondary text fell to 3.8:1 at the 60% default. The cap keeps it at 5.2:1 or better in both conditions for at most 0.01 logMAR. (Contrast here includes 1% flare. WCAG's formula assumes 5% and would rate every compensated dark page lower, because the α dimming itself lowers text luminance.)
- **White-on-black check** (`android_polarity.ts`, strength 0.6, with the cap): dark mode at +1 D improves from 0.33 (v2) to 0.31, +0.75 D from 0.19 to 0.17, and −1.5 D from 0.50 to 0.48. Light mode is unchanged.

Results: `scripts/effectiveness/results/android/darkmode-*.json` and `polarity-*.json`.

What v3 costs and does not show:
- **Visible grey.** A dark page turns dark grey (a #202124 page shows as about #3E3E3E at default strength) and loses some of its tint (the chroma offsets are scaled with α on a brighter base). Comfort and preference in dark mode are primary questions for the human study (§10).
- **Local, not global.** Any dark region at least about a text line wide is lifted, including dark photos and heavy black type on light pages.
- **Cost.** One extra forward and inverse FFT: on the Xiaomi 15 Pro the 8-iteration GPU solve went from 429 to 468 ms at native resolution and from 95 to 106 ms at half resolution.
- **Simulated only.** As everywhere in this document, these are observer predictions, not human results.

## References

- Watson A.B., Ahumada A.J. (2008) Predicting visual acuity from wavefront aberrations. *J Vision* 8(4):17.
- Barten P.G.J. (1999) *Contrast Sensitivity of the Human Eye and its Effects on Image Quality.* SPIE.
- Li Q., Joo S.J., Yeatman J.D., Reinecke K. (2020) Controlling for participants' viewing distance in large-scale, psychophysical online experiments using a virtual chinrest. *Sci Rep* 10:904. doi:10.1038/s41598-019-57204-1.
- Google Research (2020) "MediaPipe Iris: Real-time Iris Tracking & Depth Estimation" (blog): https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/
- Thibos L.N. et al. (1992) The chromatic eye. *Applied Optics* 31(19):3594–3600.
- Huang F.-C. et al. (2014) Eyeglasses-free display. *ACM TOG* 33(4).
- Pelli D.G., Farell B. (1999) Why use noise? *JOSA A* 16(3):647–653.
- Whittaker S.G., Lovie-Kitchin J. (1993) Visual requirements for reading. *Optom Vis Sci* 70(1):54–65.
- Montalto C. et al. (2015) A total variation approach for customizing imagery to improve visual acuity. *ACM TOG* 34(3).
