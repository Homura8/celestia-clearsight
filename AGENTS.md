# Celestia ClearSight — Agent Instructions

Durable guidance for coding agents working in this repository. Keep decisions evidence-driven, independently verified, and aligned with ClearSight's scientific and accessibility mission.

## 1. Read before modifying

Before any non-trivial change, inspect the relevant code and docs:

- `README.md` for architecture layout and local verification commands;
- `docs/RESEARCH_AND_VALIDATION.md` for optical equations, literature audit findings, benchmark baselines, and documented model assumptions;
- `docs/COMPENSATION_EFFECTIVENESS.md` for the letter-acuity observer, effectiveness diagnoses, the Legibility design rationale, Phase 2 quality/cost trade-offs, and the human-testing protocol;
- `docs/ANDROID.md` for the native Android app (engine parity contract, capture architecture, measured performance, device validation) and `docs/ANDROID_ARCHITECTURE.md` for the original portability analysis;
- `src/styles/tokens.css` (and canonical `Homura8/celestiaglow` `DESIGN_LANGUAGE.md`) for the Celestia Design Language v4.0 visual system;
- `package.json`, `.github/workflows/ci.yml`, `tests/`, and `scripts/` before changing builds, solvers, or verification workflows.

## 2. Authority order

When guidance conflicts, prefer:

1. explicit current user request;
2. recorded repository decisions and scientific documentation;
3. independent analytical checks, unit tests, and reproducible browser behaviour;
4. established repository architecture;
5. existing reviewed implementation;
6. model preference.

Confidence is not evidence. Verify claims against code, equations, or live execution.

## 3. Scientific & clinical integrity invariants

- **Non-medical positioning:** ClearSight is an experimental computational vision accessibility aid, never a medical device, diagnostic instrument, or replacement for prescribed eyewear. Perceptual calibration tunes an experimental filter—never present it as clinical refraction.
- **Reading vs. Lab previews:** only the Optical Lab requests `detail: 'full'` previews (PSNR/SSIM/CSF fidelity metrics); every other view requests `'reading'`, whose fidelity fields are NaN and must never be displayed.
- **Simulated vs. human evidence:** Never equate simulated retinal PSNR/SSIM/CSF improvements with verified human reading speed, acuity, or visual comfort.
- **Physical optical consistency (`src/optics/`, `src/algorithms/`, `src/gpu/`):**
  - Process optical simulation and pre-compensation strictly in **linear display light** (IEC 61966-2-1 EOTF/OETF) bounded in `[0, H]` (`H = 1.0` for SDR; `H > 1.0` only when extended-range HDR is explicitly enabled/simulated).
  - Never conflate unverified headroom estimates, user-requested ceilings, or SDR-screen simulations with OS-reported or physically measured panel emission (`resolveEffectiveHdrState` defaults conservatively to `2.0×` when OS numeric headroom is unknown and ignores unit-ambiguous draft `hdrHeadroom`; only `ScreenDetailed.highDynamicRangeHeadroom >= 1.0` counts as `'os-reported'`).
  - Keep `HdrCanvas` runtime fallback (`webgpu-hdr` → `webgl2-hdr` with `alpha: true` + `EXT_color_buffer_float`/`half_float` and exact `int(gl_FragCoord.y)` row mapping → `sdr-2d`) strictly coupled to app state so a presentation fallback resets computed radiance to `1.0×` SDR.
  - Apply **identical optical degradation** (same reflect-padded PSF) when comparing unmodified and compensated retinal views, and evaluate perceptual metrics using unclamped `linearToExtendedSrgb` on a shared canonical CSS pixel grid (`evaluateCanonicalRetinalMetrics`) so CPU and WebGPU backends report identical metrics and cannot hide HDR retinal overshoots behind SDR clamping.
  - Preserve physical-scale invariance (`pixelScale = renderScale`) across HiDPI backing resolutions: scale ADMM `lambdaTv` by `s` and `rhoW` by `s^2`, Fourier smoothness `smoothGamma` by `s^2`, compact FIR taps via `resolveScaledFirSize(15, s)` (up to `29×29`), and unsharp-mask `unsharpSigmaPx` by `s`.
  - Keep CPU (`realtimeKernel.ts`), WebGL2 GPU (`webglFilter.ts`), and WebGPU compute (`webgpuOpticalEngine.ts`) filtering as exact **2D spatial convolution** (`-dx, -dy`), with bit-exact identity bypass (`isIdentity`) at `strength = 0`, finite-value guards, and CPU-matching solver diagnostics (`preClipMin/Max`, ADMM objectives, complete 2-block primal/dual residuals, `converged`).
  - Preserve exact symmetric PSF subpixel integration, HOA-inclusive Nyquist phase-step checks, pre-renormalization captured-energy/reliability reporting, and exact Euclidean projection (`projectReflectBoxInPlace`) in bounded ADMM.
  - Judge compensation changes by **predicted legibility, not pixel fidelity**. Use the computational letter-acuity observer (`src/metrics/letterAcuity.ts`, `scripts/effectiveness/`) and report all of: matched, ±0.25/±0.5 D mismatch, in-focus ("with glasses") acuity and reserve, and achromatic-text chroma. Never present observer predictions as human results.
  - Keep `clearsight-legibility` / `legibility-realtime` **exactly achromatic** on grey content: solve one luminance plane against `psf.luminancePsf`, and use one shared FIR for R, G and B. Keep the strength → target-contrast mapping (`α = 1 − 0.6·strength`, identity at 0) identical across CPU, WebGL2 and WebGPU. Build design ensembles on every execution path (worker, WebGPU, UI fallbacks, Lab live shader, study scripts) with `legibilityContextEnsemble(id, config, maxKernel, psf)` (±0.125 D for the ADMM tier, ±0.25 D for the real-time FIR) at the same pixel scale as the centre PSF; keep both Legibility tiers in the WebGPU startup self-check (`buildWebGpuStartupChecks`); run effectiveness studies at the shipped `pixelScale` and keep the control baselines and `--heldout` conditions (never tune on them); and keep Legibility text at true black (`LEGIBILITY_LOWER_HEADROOM_FRACTION = 0`) on CPU, WebGL2 and WebGPU; the ADMM tier's polarity-aware target lifts only dark local backgrounds (`legibilityBackgroundLift`, `LEGIBILITY_DARK_BACKGROUND_LIFT = 0.2` of `1 − α`, capped by `legibilityDarkLiftAmplitude` so reference grey text keeps `LEGIBILITY_DARK_LIFT_MIN_CONTRAST = 4.5`:1, exactly zero on light backgrounds; judge any change with realistic dark-theme colours in `android_darkmode.ts`, including grey secondary text and on-screen contrast, not just white on black), ported exactly to WebGPU (`WGSL_LEG_BG_GAUSS`/`WGSL_LEG_BG_LIFT`, with an unclamped target pass) and to the Android engine and GPU, and covered by dark-page cases in every parity suite; the real-time tier carries its target as an explicit `CompactInverseKernel.affine`, always resolved through `compactKernelAffine`. Size the real-time FIR with `resolveLegibilityFirSize` (≤ 29 taps).
  - Propagate `degraded` / `unreliable` PSF model reliability honestly from the **active preview PSF** (`result.previewPsf ?? psf`) wherever metrics, rankings, or stimuli are shown.
- **Psychophysical & physical-scale invariants (`src/stimuli/`, `src/metrics/`, `src/ui/`):**
  - Never let CSS borders or `border-box` shrink calibrated 1:1 CSS pixel canvases or Split Curtain stages (`box-sizing: content-box; border: 0` on calibrated `<canvas>` elements; wrap `.split-stage` inside `.physical-canvas-frame` so narrow 390px viewports scroll cleanly at exact 1:1 scale without page overflow).
  - Never clip reading sentences to viewport width; expand backing canvas width inside scrollable 1:1 containers.
  - Score Landolt C and MNREAD trials on **actual rendered angular `actualLogMar`**, flag display-limited or censored runs explicitly, freeze an immutable `TrialRunSnapshot` (config + matching PSF + params + starting physical calibration provenance + explicit `dynamicRangeMode: 'sdr-1.0x'`) at run start, flag mid-run scale/zoom changes, block both pointer and keyboard responses while off-thread stimulus filtering is in flight, and keep ClearSight's `experimentalSpeedIndex` distinct from published Calabrèse (2016, PMC5369600) ACC (`0.4–1.3 logMAR at 40 cm`).
  - Keep experimental dynamic-range provenance explicit across workspaces: Diagnostics (benchmarks + mismatch sensitivity sweeps) track and propagate active `maxDisplayRadiance`, while Calibration sweeps and Readability trials standardize on `SDR [0, 1]` and display an explicit notice whenever HDR preview headroom is active.
  - Require verified `calibratedPpi` provenance for `'calibrated'` scale status (treat legacy metadata without `calibratedPpi` as unverified) and block saving calibration while zoomed or when the card reference exceeds the viewport.
  - Keep calibration sweep previews, per-tile readiness locks, reliability checks, labels, and applied states 100% consistent across all tiles including `0.00 D`; never allow selecting stale tiles under updated labels, and derive consumer preset selection/labels from live shared `OpticalConfig` rather than stale local component state.

- **Android (`android/`):**
  - Keep the Kotlin engine (`android/engine`) numerically equivalent to the TypeScript reference. After changing `src/optics/`, `src/algorithms/` or `src/metrics/letterAcuity.ts`, regenerate the fixtures (`npx tsx scripts/android/export_parity_fixtures.ts`, `npx tsx scripts/android/export_observer_fixture.ts`) and keep `./gradlew :engine:test` passing; CI fails if committed fixtures are stale. GPU kernels must keep passing the on-device `GpuParityCheck`.
  - Never add `android.permission.INTERNET`, analytics, or backups of vision settings. Capture only through Android's own MediaProjection consent with a visible foreground notification and Stop action; never draw over solid-black (protected) frames; keep the recursion guard's start-up probe so entire-screen sharing stops before anything visible is drawn.
  - Judge Android defaults and tiers with the observer at the phone geometry (`scripts/effectiveness/android_*.ts`), including a sharp-sighted viewer, because live compensation is visible to everyone looking at the screen. Keep readability-guard outputs labelled as simulated predictions.
  - Do not use instrumentation (`connectedAndroidTest`) on a device where the user relies on the accessibility service: it force-stops the app and disables the service. Use the in-process debug `GpuSelfTestReceiver` instead.

## 4. Design philosophy & accessibility first

- **Celestia Design Language v4.0 (*Frosted Observatory · Luminous Silk Glass*):** Soft pastel light sky and deep plum-indigo dark sky shifted calmly by local sky phase, paired with self-hosted `Quicksand` (`400–700`) and selective warm editorial italic (`--font-serif`).
- **Accessible before compensation:** ClearSight serves people with blurred or strained vision *before* any filter runs. Prioritise AAA-grade body/muted/accent contrast (`>= 7:1` where feasible; first-class High-Contrast mode discoverable in one tap), generous readable UI typography (`>= 14px` everyday controls/prose, `>= 13px` secondary captions — stricter than general `12px` floors), `>= 44px` touch targets and `22px` range thumbs, proper WAI-ARIA landmarks/nav (`aria-current="page"`, roving `ArrowLeft`/`ArrowRight` on true `tablist`s), low-scroll mobile preview+control proximity, and full fallbacks for `prefers-reduced-motion`, `prefers-reduced-transparency`, `prefers-contrast: more`, and `forced-colors: active`.
- **Progressive disclosure without removal:** Keep the default consumer experience calm, approachable, and immediately useful even for visitors who do not know their prescription, while preserving every scientific workspace, algorithm, and control inside the Optical Lab.
- **Honest restraint:** Avoid generic SaaS templates, marketing clichés, tilted mockups, or decorative effects competing with optical stimuli. Never place decorative blur over calibrated optical canvases.

## 5. Architecture, privacy & performance

- **100% local & private:** Never add analytics, telemetry, external font CDNs, or hidden network requests. Prescriptions, uploaded images, calibration metadata, and readability logs remain strictly in local browser state/storage (`sanitizeStoredProfile` validates all stored JSON).
- **Responsive off-thread & GPU compute:** Keep expensive optical work off the main thread in `src/worker/` using multi-worker isolation (`previewWorker` latest-wins, `analysisWorker` cancellable, and lazy `trialWorker` with `cancelTrialJobs()` on run cancel/reset/unmount) and optional WebGPU compute (`src/gpu/webgpuOpticalEngine.ts`) using bounded single-slot latest-wins scheduling (`LatestWinsAsyncQueue`), device-loss/storage-limit guards, and automatic CPU fallback. Never re-probe `navigator.gpu.requestAdapter()` repeatedly once startup detection returns `null` (reset only on real `device.lost`).
- **Safari & ProMotion discipline:** Scope `@property` root transitions to `:root.sky-transitioning` during explicit theme changes only; avoid large `filter: blur(...)` fixed backgrounds (use soft radial gradients); keep Silk Glass `backdrop-filter` radii modest (`16px` cards, `20px` nav/popovers).
- **Minimal dependencies:** Justify any new dependency against browser/Node built-ins, bundle size, licence, and privacy impact. Self-host runtime assets (such as `public/fonts/`).

## 6. Verification & regression prevention

Never claim numerical or browser behaviour works without actually running the checks. Before declaring work complete, run:

```bash
npm run build
npm test
python3 scripts/cross_validate_reference.py
npm run test:e2e
```

For changes under `android/` (or to the TypeScript code its fixtures come from), also run `cd android && ./gradlew :engine:test :app:lintDebug :app:assembleDebug` (JDK 21), and on a physical device the debug GPU self-test (see `docs/ANDROID.md`).

Run `npm run benchmark` when optical physics or pre-compensation algorithms change, and for compensation changes also run at least `npm run study:effectiveness -- desk-myopia-1.0 --quick` (commit the updated `scripts/effectiveness/results/*.json` when results change). Add focused regression tests (unit, Python reference, or Playwright E2E) whenever fixing a real defect, and keep test names/assertions honest about what is verified.

## 7. Git & pull request workflow

- Never commit directly to `main`; always work on a dedicated feature branch.
- This repository uses standard Git **SHA-1** object format (migrated from SHA-256 for Cloudflare Pages native Git integration; legacy SHA-256 history and original PR #1–#2 discussions are preserved in `Homura8/celestia-clearsight-legacy`).
- Keep diffs focused, never commit `dist/`, secrets, or temporary scratch files, and update `README.md` / `docs/` whenever behaviour, commands, or verification counts change.
- For visual changes, new UI features, or showcases, upload representative screenshots to the pull request so reviewers can quickly see what changed. Use GitHub CLI's built-in `--attach` flag (`gh pr create --attach`, `gh pr edit --attach`, or `gh pr comment --attach`, e.g. `--attach './path/to/shot.png#Descriptive alt text'`, or reference the local path inside `--body-file` for automatic inline rewriting), and keep temporary screenshot files out of git commits.
- Open or update a pull request targeting `main` with clear summary, verification results, and remaining limitations. **Never merge pull requests**; approval and merging remain with the repository owner.
