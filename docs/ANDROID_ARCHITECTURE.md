# Celestia ClearSight — Future Android Portability Architecture

> **Status:** Original pre-implementation blueprint, kept for its reasoning. The native app now exists; see [ANDROID.md](ANDROID.md) for what was built and measured. In particular, live mode uses single-app MediaProjection with a settle-then-solve GPU Legibility ADMM rather than a per-frame filter, and entire-screen capture is detected and stopped by a recursion guard.

---

## 1. Real-Time Performance Reality Check

To run as a live system-wide Android accessibility filter on 60–120 Hz smartphones, the total capture + process + composite pipeline must fit comfortably inside a **16.6 ms (60 Hz) or 8.3 ms (120 Hz)** frame budget without causing thermal throttling or rapid battery drain.

Empirical runtime comparison from literature (Alkzir et al., 2026) and our ClearSight prototype:

| Approach | Desktop GPU | Mobile ARM CPU | Mobile GPU Feasibility | Notes |
| :--- | ---: | ---: | :--- | :--- |
| **Dual-input NNs (`USRNet-PC` / `DWDN-PC`)** | 0.98–1.59 s | 118–531 s | Not real-time as-is | Requires aggressive distillation + INT8/FP16 GPU/NPU acceleration. |
| **Iterative SGD (`ChromaCorrect` / Adam Montalto)** | 1.76–4.39 s | 188–843 s | Not real-time | Iterative optimization unsuitable per frame at 60 fps. |
| **Fourier Bounded ADMM (ClearSight Web Worker)** | ~1.4 s JS CPU (448×336) | ~300 ms (128×128) | Possible at 30–60 fps only via Vulkan/OpenGL ES compute FFT + FP16 | Best reserved for static content / reading view / paused-scroll refinement. |
| **Compact Personalized FIR Shader (ClearSight WebGL2)** | **< 0.10 ms** (448×336) | ~45 ms CPU ref | **60–120 fps viable (< 1–2 ms on Adreno/Mali GPU)** | Optimal for mild-to-moderate blur ($\le 15\text{ px}$); kernel recomputed only when viewing distance, prescription, or ambient lux changes (~1–2 Hz). |

**Architectural Conclusion:** A **two-tier mobile GPU architecture** is the most realistic path:
1. **Control-Rate Optical Solver (1–2 Hz on background CPU thread)**: Updates residual refractive state from stored local prescription + optional ambient-light pupil estimate + optional viewing-distance estimate, and synthesizes a compact 15×15 (or separable + residual) CSF-weighted inverse kernel texture.
2. **Frame-Rate GPU Fragment Shader (60 Hz via OpenGL ES 3.0 / Vulkan / Android 13+ AGSL `RuntimeShader`)**: Samples the captured screen texture in **linear light** (using hardware `GL_SRGB8_ALPHA8` / EOTF decoding), applies headroom scaling + personalized RGB FIR filtering + soft-knee range protection, and renders directly to the overlay `SurfaceView` / `TextureView`.

---

## 2. Rootless Android System Integration Pipeline

A rootless system-wide filter on stock Android relies on three official platform APIs:

1. **`MediaProjection` + `VirtualDisplay`** ([docs](https://developer.android.com/media/grow/media-projection)):
   - Captures screen frames directly into a GPU-backed `SurfaceTexture` (`ImageReader` / EGL external OES texture) with zero CPU pixel readback!
   - **Android 14+ requirement**: Explicit per-session user consent (`MediaProjectionManager.createScreenCaptureIntent()`) and a `FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION` foreground service with persistent notification.
2. **`AccessibilityService`** ([docs](https://developer.android.com/reference/android/accessibilityservice/AccessibilityService)):
   - Supplies the privileged `WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY` window type (can draw over status bar / navigation bar / system apps where `TYPE_APPLICATION_OVERLAY` is restricted).
   - Optionally exposes semantic UI tree information (`AccessibilityNodeInfo`) to detect scroll state (pause heavy refinement while scrolling, apply fast shader during motion), dark-vs-light app polarity, or text-heavy regions.
3. **`WindowManager.LayoutParams`** ([docs](https://developer.android.com/reference/android/view/WindowManager.LayoutParams.html)):
   - Full-screen overlay configured with:
     - `type = TYPE_ACCESSIBILITY_OVERLAY`
     - `flags = FLAG_NOT_FOCUSABLE | FLAG_NOT_TOUCHABLE | FLAG_LAYOUT_IN_SCREEN | FLAG_LAYOUT_NO_LIMITS` (strict touch passthrough!)
     - `format = PixelFormat.TRANSLUCENT`

---

## 3. Critical Platform Engineering Challenges & Mitigations

### 3.1 Capture Recursion (Infinite Feedback Loop)
**Problem:** `MediaProjection` captures the composited display—including ClearSight's own overlay! Feeding an already pre-compensated frame back into the pre-compensation shader causes runaway ringing/oscillation within 2 frames.
**Mitigations to investigate:**
- **Dirty-frame / toggle-capture architecture**: Only works reliably for static reading overlays (flickers if done at 60 Hz).
- **Android 14+ per-app capture or SurfaceFlinger layer exclusion**: Standard `MediaProjection` does not let third-party apps exclude arbitrary overlay layers from full-display capture; **this is the single biggest rootless engineering blocker on stock Android** and MUST be prototyped early on target Android 14/15/16 devices (e.g., testing `DisplayManager` flags, `SurfaceControl` restrictions, or scoped in-app / browser / reader-mode integration as a clean fallback!).
- **Temporal difference gating**: If overlay composition cannot be excluded from capture, full-screen live filtering requires either OS-level `DisplayColorTransform` / compositor hooks (AOSP/OEM integration) or **in-app / WebView / Reader / Screenshot-lens modes** (zero recursion, zero DRM conflict!).

### 3.2 Protected Content (`FLAG_SECURE` / DRM)
Banking apps, password managers, and Widevine DRM video render black frames to `MediaProjection`. ClearSight must detect blank/protected capture frames and automatically make the overlay transparent (`alpha = 0`) so protected apps remain usable instead of turning black.

### 3.3 Latency, Power, & Thermal Envelope
- Avoid `ImageReader` CPU copies at all costs: bind `VirtualDisplay` directly to an EGL `SurfaceTexture` (`GL_TEXTURE_EXTERNAL_OES`).
- Throttle GPU redraws strictly to `OnFrameAvailableListener` (zero GPU work when screen content is static!).
- Pause or reduce kernel taps (e.g., 9×9) during fast touch scroll gestures to preserve frame pacing and battery life.

### 3.4 Privacy & Safety Defaults
- Store personal Rx, calibration data, and ambient-sensor preferences exclusively in on-device encrypted storage (`EncryptedSharedPreferences` / Android Keystore); zero network permission required!
- Provide an instant hardware-accessible kill switch (Accessibility Shortcut / Quick Settings Tile) so a user can toggle the filter off immediately if artifacts interfere with reading critical numbers or UI controls.
