# Celestia ClearSight — Agent Instructions

Durable guidance for coding agents working in this repository. Keep decisions evidence-driven, independently verified, and aligned with ClearSight's scientific and accessibility mission.

## 1. Read before modifying

Before any non-trivial change, inspect the relevant code and docs:

- `README.md` for architecture layout and local verification commands;
- `docs/RESEARCH_AND_VALIDATION.md` for optical equations, literature audit findings, benchmark baselines, and documented model assumptions;
- `docs/ANDROID_ARCHITECTURE.md` for future rootless Android portability constraints;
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
- **Simulated vs. human evidence:** Never equate simulated retinal PSNR/SSIM/CSF improvements with verified human reading speed, acuity, or visual comfort.
- **Physical optical consistency (`src/optics/`, `src/algorithms/`):**
  - Process optical simulation and pre-compensation strictly in **linear display light** (IEC 61966-2-1 EOTF/OETF) bounded in `[0, 1]`.
  - Apply **identical optical degradation** (same reflect-padded PSF) when comparing unmodified and compensated retinal views.
  - Keep CPU (`realtimeKernel.ts`) and WebGL2 GPU (`webglFilter.ts`) FIR filtering as exact **2D spatial convolution** (`-dx, -dy`), with bit-exact identity bypass (`isIdentity`) at `strength = 0`.
  - Preserve exact symmetric PSF subpixel integration, HOA-inclusive Nyquist phase-step checks, pre-renormalization captured-energy/reliability reporting, and exact Euclidean projection (`projectReflectBoxInPlace`) in bounded ADMM.
  - Propagate `degraded` / `unreliable` PSF model reliability honestly wherever metrics, rankings, or stimuli are shown.
- **Psychophysical & physical-scale invariants (`src/stimuli/`, `src/metrics/`, `src/ui/`):**
  - Never let CSS borders or `border-box` shrink calibrated 1:1 CSS pixel canvases (`box-sizing: content-box; border: 0` on calibrated `<canvas>` elements; put framing on outer wrappers).
  - Never clip reading sentences to viewport width; expand backing canvas width inside scrollable 1:1 containers.
  - Score Landolt C and MNREAD trials on **actual rendered angular `actualLogMar`**, flag display-limited or censored runs explicitly, freeze an immutable `TrialRunSnapshot` (config + matching PSF + params + starting physical calibration provenance) at run start, flag mid-run scale/zoom changes, block both pointer and keyboard responses while off-thread stimulus filtering is in flight, and keep ClearSight's `experimentalSpeedIndex` distinct from published Calabrèse (2016, PMC5369600) ACC (`0.4–1.3 logMAR at 40 cm`).
  - Require verified `calibratedPpi` provenance for `'calibrated'` scale status (treat legacy metadata without `calibratedPpi` as unverified) and block saving calibration while zoomed or when the card reference exceeds the viewport.
  - Keep calibration sweep previews, per-tile readiness locks, reliability checks, labels, and applied states 100% consistent across all tiles including `0.00 D`; never allow selecting stale tiles under updated labels, and derive consumer preset selection/labels from live shared `OpticalConfig` rather than stale local component state.

## 4. Design philosophy & accessibility first

- **Celestia Design Language v4.0 (*Frosted Observatory · Luminous Silk Glass*):** Soft pastel light sky and deep plum-indigo dark sky shifted calmly by local sky phase, paired with self-hosted `Quicksand` (`400–700`) and selective warm editorial italic (`--font-serif`).
- **Accessible before compensation:** ClearSight serves people with blurred or strained vision *before* any filter runs. Prioritise AAA-grade body/muted/accent contrast (`>= 7:1` where feasible; first-class High-Contrast mode discoverable in one tap), generous readable UI typography (`>= 14px` everyday controls/prose, `>= 13px` secondary captions — stricter than general `12px` floors), `>= 44px` touch targets and `22px` range thumbs, proper WAI-ARIA landmarks/nav (`aria-current="page"`, roving `ArrowLeft`/`ArrowRight` on true `tablist`s), low-scroll mobile preview+control proximity, and full fallbacks for `prefers-reduced-motion`, `prefers-reduced-transparency`, `prefers-contrast: more`, and `forced-colors: active`.
- **Progressive disclosure without removal:** Keep the default consumer experience calm, approachable, and immediately useful even for visitors who do not know their prescription, while preserving every scientific workspace, algorithm, and control inside the Optical Lab.
- **Honest restraint:** Avoid generic SaaS templates, marketing clichés, tilted mockups, or decorative effects competing with optical stimuli. Never place decorative blur over calibrated optical canvases.

## 5. Architecture, privacy & performance

- **100% local & private:** Never add analytics, telemetry, external font CDNs, or hidden network requests. Prescriptions, uploaded images, calibration metadata, and readability logs remain strictly in local browser state/storage (`sanitizeStoredProfile` validates all stored JSON).
- **Responsive off-thread compute:** Keep expensive optical work (live frames, benchmarks, mismatch sweeps, progressive calibration 5-patch sweeps, and readability trial filtering) off the main thread in `src/worker/` using multi-worker isolation (`previewWorker` latest-wins, `analysisWorker` cancellable, and lazy `trialWorker` with `cancelTrialJobs()` on run cancel/reset/unmount) so desktop and mobile UIs stay responsive and cancelled work never queues ahead of new trials.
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

Run `npm run benchmark` when optical physics or pre-compensation algorithms change. Add focused regression tests (unit, Python reference, or Playwright E2E) whenever fixing a real defect, and keep test names/assertions honest about what is verified.

## 7. Git & pull request workflow

- Never commit directly to `main`; always work on a dedicated feature branch.
- This repository uses standard Git **SHA-1** object format (migrated from SHA-256 for Cloudflare Pages native Git integration; legacy SHA-256 history and original PR #1–#2 discussions are preserved in `Homura8/celestia-clearsight-legacy`).
- Keep diffs focused, never commit `dist/`, secrets, or temporary scratch files, and update `README.md` / `docs/` whenever behaviour, commands, or verification counts change.
- For visual changes, new UI features, or showcases, upload representative screenshots to the pull request so reviewers can quickly see what changed. Use GitHub CLI's built-in `--attach` flag (`gh pr create --attach`, `gh pr edit --attach`, or `gh pr comment --attach`, e.g. `--attach './path/to/shot.png#Descriptive alt text'`, or reference the local path inside `--body-file` for automatic inline rewriting), and keep temporary screenshot files out of git commits.
- Open or update a pull request targeting `main` with clear summary, verification results, and remaining limitations. **Never merge pull requests**; approval and merging remain with the repository owner.
