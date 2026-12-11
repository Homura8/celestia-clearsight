# ClearSight for Android (native proof of concept)

ClearSight for Android is an **experimental computational vision accessibility aid**: not a medical device, not a diagnostic instrument, and not a substitute for prescribed eyewear. It brings the web engine's optical model and the Legibility compensation to a native app that can compensate **other installed apps** on stock, rootless Android. All processing is local, and the app has no `INTERNET` permission.

Everything below was measured on one physical device: a Xiaomi 15 Pro (Snapdragon 8 Elite, Adreno 830, 1440×3200 at 521.8 ppi, density 3.75, HyperOS on Android 17). Other devices have not been validated.

## 1. Layout

```
android/
  engine/   Pure Kotlin/JVM engine (no Android dependencies), unit-tested against the TypeScript reference
    optics/      PSF (Zernike, polychromatic wave optics), prescription and accommodation, CSF, FFT, calibration
    algorithms/  Legibility v3 bounded ADMM (polarity-aware target), Legibility-RT FIR, retinal simulation, padded workspaces
    pipeline/    DesignContext (pixelScale/maxKernel contract), compensators and plans, CPU reference executors
    metrics/     Letter-acuity observer port and the readability guard
  app/      Android app (minSdk 34, target 37)
    capture/     MediaProjection capture service, accessibility overlay service, window-hole tracker
    gpu/         GLES 3.1 compute: shared-memory FFT, GPU Legibility ADMM and FIR, decode/encode, recursion guard
    settings/    Vision profile, persisted settings, readability guard runner
    ui/          Jetpack Compose UI in the Celestia Design Language v4.0
  app/src/debug/ In-process GPU parity self-test and benchmark (debug builds only)
scripts/android/ Parity fixture exporters (TypeScript reference -> JSON fixtures)
scripts/effectiveness/android_*.ts  Phone-geometry observer studies (results in results/android/)
```

## 2. Build, install and test

```bash
cd android
export JAVA_HOME=$(/usr/libexec/java_home -v 21)     # Gradle 9.9 needs JDK 21; sources target 17
./gradlew :engine:test                               # engine unit + TypeScript parity tests (JVM)
./gradlew :app:assembleDebug :app:assembleRelease    # APKs in app/build/outputs/apk/
./gradlew :app:lintDebug
adb install -r -t app/build/outputs/apk/debug/app-debug.apk
```

Regenerate the parity fixtures after changing the TypeScript optics, the algorithms or the observer:

```bash
npx tsx scripts/android/export_parity_fixtures.ts    # optics.json, legibility.json
npx tsx scripts/android/export_observer_fixture.ts   # observer.json
```

On-device GPU parity check: install the debug APK, then run the check in-process (instrumentation would force-stop the app, which disables its accessibility service):

```bash
adb shell am broadcast -n dev.celestia.clearsight/.gpu.GpuSelfTestReceiver -a dev.celestia.clearsight.GPUTEST
adb logcat -s ClearSightGpuTest
```

GitHub Actions (`.github/workflows/android.yml`) checks that the committed fixtures match the TypeScript reference. It also runs the engine tests and lint, builds both APKs, and uploads them as the `clearsight-android-<sha>` artifact. Release APKs are signed with the debug key: they are proof-of-concept builds, not store releases.

## 3. Numerical consistency with the reference

| Check | Tolerance | Where |
|---|---|---|
| PSF, residual refraction and MTF for 14 configurations | 1e-9 (luminance PSF 1e-7) | `OpticsParityTest` |
| Legibility ADMM (v3) and Legibility-RT images, 6 cases (HiDPI, HDR ×2, low strength, phone, phone dark mode) | ≤ 2e-6 | `LegibilityParityTest` |
| Strength 0 is an exact identity; grey input stays exactly achromatic | exact | `LegibilityParityTest` |
| GPU ADMM against the TS reference (on device) | max 3–6e-7, primal residual and pre-clip range within 1e-5 | `GpuParityCheck` |
| GPU FIR (Legibility-RT) against the TS reference (on device) | max ≤ 1.1e-6 | `GpuParityCheck` |
| Letter-acuity observer: RNG bit-identical; chart checksum; neural signal energy; proportion correct | 1e-15; 1e-3; 1e-4 relative; 0.01 | `ObserverParityTest` |

The engine processes in linear display light bounded to `[0, H]` (SDR, `H = 1`). It follows the web preview contract: `displayPpi(1x) × pixelScale`, `maxKernel = min(129, round(65·s) | 1)`, ±0.125 D ADMM ensemble, `α = 1 − 0.6·strength`, true-black text, 8 ADMM iterations. Display frames are decoded with the exact sRGB EOTF (a 256-entry LUT) and re-encoded with the OETF.

## 4. Live compensation of other apps

### Capture options measured on the device

| Path | Includes ClearSight's own overlay? | Rate | Decision |
|---|---|---|---|
| MediaProjection, entire screen | **Yes**: feedback loop (120 fps self-triggering, colour runaway) | display rate | Detected and stopped automatically |
| MediaProjection, single app (Android 14+) | No | on content change | **Live mode (default)** |
| `AccessibilityService.takeScreenshot(display)` | Yes | about 3/s (error 3 if faster) | Not used |
| `takeScreenshotOfWindow` (Android 14+) | No | about 3/s | Planned "follow any app" mode |

### Pipeline

1. The user grants single-app MediaProjection through Android's own consent dialog. ClearSight shows a foreground-service notification with a Stop action for as long as it captures.
2. Frames arrive as an external OES texture, decoded to linear-light RGBA32F on the GPU.
3. **Settle, then solve.** While content moves (scrolling, animation), the overlay is transparent and the app shows untouched, with no lag or smearing. Solving starts 150 ms after the content settles. The GPU Legibility ADMM runs one iteration per GL-thread slice, so it can be cancelled as soon as content changes again. The compensated frame appears about 0.7 s after settling in Quality mode, or about 0.3 s in Performance mode. A thumbnail diff ignores changes below 3% of the screen, such as scrollbar fades and blinking cursors, and keeps the result visible. Frames re-posted pixel-identical are ignored entirely.
4. The compensated frame is drawn into a `TYPE_ACCESSIBILITY_OVERLAY` window. This is the only rootless overlay type that is opaque yet passes every touch through to the app underneath.
5. **Window holes.** The overlay is cut away over the keyboard, the system bars and other apps' windows, tracked through accessibility window events, so they are never covered by a stale picture.
6. **Bypass.** The accessibility button toggles compensation instantly; the in-app switch does the same.

The real-time tier (Legibility-RT) is not used in live mode. On the phone it read as a mild blur and cost frame rate (§6 explains why), so moving content stays untouched.

### Recursion guard

If the user picks "Entire screen", the capture would include the overlay itself. The overlay draws an invisible marker in the camera cut-out, a region apps do not use. A 300 ms start-up probe checks every frame for that marker before anything visible is drawn. If the marker comes back, capture stops before the screen is tinted, and the app explains why: the marker is detected within about 160 ms. After start-up the check continues on every frame. Two hits are required while probing and three afterwards.

### Protected content and termination

Apps that set `FLAG_SECURE` (banking, DRM video) deliver solid black frames to MediaProjection. Before each solve, the pipeline counts non-black texels in the frame's thumbnail on the GPU (a 4-byte readback). A solid black frame is never drawn over: the overlay stays transparent, the real app shows unchanged, and the Live tab explains why. A genuinely all-black screen is treated the same way, which is harmless because compensating pure black changes nothing.

When sharing ends outside ClearSight (Android's "Stop sharing" control, the shared app closing, or a system policy), the service stops, removes the overlay, and the Live tab says sharing ended. ClearSight's own Stop action and the recursion guard are not reported as external stops. Force-stopping the app disables its accessibility service, which Android requires the user to re-enable.

## 5. Performance (Adreno 830, GLES 3.1 compute)

| Stage | Native 1440×3200 (FFT grid 2048×4096) | Half 720×1600 (1024×2048) |
|---|---|---|
| Legibility v3 ADMM, 8 iterations (GPU) | **468 ms** (429 ms for v2 without the dark-background estimate; 725 ms before the transposed-FFT layout) | **106 ms** (v2 95 ms; 146 ms before) |
| Legibility-RT FIR 29×29 (GPU) | 117 ms | 30 ms |
| End-to-end live solve (decode + ADMM + encode, measured in the app) | about 0.5–0.7 s | about 0.2 s |
| Readability check (CPU observer, release build) | about 1.5–4 s per profile, in the background | |

What made the GPU path fast enough:

- **Transposed frequency layout.** A 2D FFT is a row pass, a tiled 32×32 transpose, and another row pass. The strided column pass took 27 ms per pass, against 8.9 ms for a row pass.
- **Fused loads.** The `ADMM_B`, `SOLVE` and `REAL_PLANE` load variants avoid extra full-screen passes.
- **Coefficients on the GPU.** ADMM coefficients are built on the GPU, and the reflect padding uses a CSR projection table.
- **Plain FIR.** The direct `texelFetch` FIR beat a shared-memory tiled FIR on Adreno (117 ms against 314 ms), so the simpler kernel ships.

Quality mode solves at native resolution; Performance mode solves at half resolution. The Android scale study (`scripts/effectiveness/android_scale.ts`, phone +1 D, 35 cm, 3 mm pupil, sharp observer) finds half resolution predicts almost the same legibility:

| Method | Acuity (logMAR) | Reserve at 0.48 |
|---|---|---|
| Original | 0.38 | 0.62 |
| Half-resolution round trip only | 0.39 | 0.61 |
| Legibility ADMM, native | 0.29 | 0.82 |
| Legibility ADMM, half resolution | 0.31 | 0.81 |
| Legibility-RT, native (29 taps) | 0.40 | 0.57 |
| Legibility-RT, half resolution | 0.36 | 0.72 |

At 522 ppi the blur footprint (about 69 px) is far wider than the 29-tap FIR cap, so the truncated real-time filter does not help at native resolution. This matches what was seen on the phone.

## 6. Defaults and personalisation

Live compensation is seen by everyone who looks at the phone, including people whose eyes are already sharp. The default profile was chosen with the observer (`scripts/effectiveness/android_defaults.ts`, results in `results/android/defaults.json`) to help the matched reader without making text unreadable for a sharp-sighted one:

| Design residual | Original → Legibility acuity (matched) | Sharp-sighted reader | Reserve (matched) |
|---|---|---|---|
| +0.5 D, strength 0.3–0.78 | 0.09 → 0.06 | −0.09 → −0.01 | small |
| **+0.75 D, strength 0.6 (shipped default)** | 0.24 → 0.18 | −0.09 → 0.06–0.07 | 0.45 → 0.61 |

A visual check on light-mode Chrome agreed (`PreviewTool`): +0.75 D at 60% reads bold and clean, while at +1.0 D letter bowls begin to close for clear eyes.

The Vision tab offers two ways to set up a profile:

- **Describe the blur:** choose Nearsighted or Farsighted · reading, and set the blur at the reading distance (0–3 D). Positive residual means the eye is focused nearer than the screen.
- **Glasses prescription:** enter the sphere and age. The optical model derives the residual without glasses, using the comfortable (≈55%) accommodation rule for sustained near work, and the app shows the derived blur in plain words.

Cylinder, axis, strength and reading distance (20–70 cm) are adjustable. Calibration values are experimental filter settings, not a prescription.

## 7. Readability guard

Compensation cannot restore detail beyond the eye's optical cut-off. When text is too small for the blur, a stronger filter only distorts it. The readability guard (`engine/metrics/Readability.kt`) predicts this with the letter-acuity observer, ported from `src/metrics/letterAcuity.ts` and the effectiveness harness:

- **Text size.** 16 sp body text at the phone's current font size, including Android 14's non-linear scaling. It is converted to logMAR with the MNREAD convention: an x-height of 5 arcmin is logMAR 0.
- **Thresholds.** It computes sharp-observer thresholds for the original, for the filtered screen seen with the design blur, and for the filtered screen seen in focus (a sharp-sighted viewer, or the user wearing glasses).
- **Comfort criterion.** Comfortable reading needs about twice the threshold size: an acuity reserve of 0.3 log units (Whittaker & Lovie-Kitchin 1993).
- **Verdicts.** Comfortable (≥ 0.3), Readable but a little small (0.12–0.3), Near the limit (0–0.12), and Too small to fix (< 0). When needed it recommends the smallest Android font-size step that reaches comfortable reading, with a shortcut to the font-size settings.
- **Flags.** It also flags settings where the filter is not predicted to help, and text that sharp-sighted viewers will find hard to read.
- **Runtime.** The observer runs at half the native density (within 0.02 logMAR of native, per the scale study) on a background thread, with an adaptive, parallel size scan. Results are cached per profile and font size.

All guard outputs are simulated predictions, and the app says so.

## 8. Privacy and safety

- No `INTERNET` permission, no analytics, no telemetry. Captured frames stay on the GPU.
- Backups and device transfer are disabled (`allowBackup=false` and `dataExtractionRules` exclude everything), so vision settings never leave the phone.
- Capture always goes through Android's own consent dialog and runs under a visible foreground notification with a Stop action. The accessibility service only reads window positions, to align the overlay and step aside for the keyboard and system panels.
- The debug-only probe receivers require the `DUMP` permission, which only the shell and system hold. Release builds do not register them.

## 9. Physical-device validation (Xiaomi 15 Pro, Android 17)

| Behaviour | Result |
|---|---|
| Single-app live compensation of Chrome, light pages | Works; touches pass through; compensated view returns after scrolling settles |
| Keyboard (Gboard) and system bars | Uncovered by window holes; a short delay when the keyboard first appears |
| Entire-screen sharing chosen by mistake | Stopped by the start-up probe before anything visible is drawn, with an explanation |
| Flicker after scrolling (scrollbar fade) | Fixed by the minor-change thumbnail diff (confirmed in device logs) |
| Accessibility button bypass | Works |
| Sharing stopped from Android's status-bar chip | Overlay removed; Live tab reports that sharing ended |
| Protected (`FLAG_SECURE`) app | Black-frame detection implemented; **not yet exercised on the device** (Chrome Incognito tabs are a convenient test case) |
| On-device GPU parity self-test | Pass |
| Readability guard | About 4 s (debug) or 1.5 s (release) per profile; verdicts consistent with the JVM tests |

## 10. Known limitations and next steps

- **Dark mode.** Live compensation (Quality and Performance both run the ADMM) lifts dark local backgrounds by 20% of the freed range so light text gets room for the dark halos it needs ([COMPENSATION_EFFECTIVENESS.md §14](COMPENSATION_EFFECTIVENESS.md#14-dark-mode-polarity-aware-target-v3-simulated); +1 D: 0.33 → 0.31 logMAR in the phone study). Dark pages look dark grey (a #202124 page shows as about #3E3E3E at 60% strength). A 40% lift washed pages out on the device and was dropped, and the lift is capped so grey secondary text keeps at least 4.5:1 (5.2:1 at the default in the study). The real-time FIR tier, not used for live capture, still keeps true black.
- **One app at a time.** Live mode follows the one app the user shares. A "follow any app" reading mode (`takeScreenshotOfWindow`, about 3 frames/s) is planned.
- **Assumed text size.** The readability guard assumes 16 sp body text; it does not yet measure the text on screen.
- **Screen scale.** The screen's physical scale comes from the OS-reported xdpi; card-based PPI calibration is not yet available on Android.
- **No in-app demo.** There is no reading demo, image import or original/compensated comparison in the app yet.
- **Simulated evidence only.** All legibility numbers are predictions from the computational observer; there are no human results.
