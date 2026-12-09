import React from 'react';
import { BookOpen, Cpu, ShieldCheck, Smartphone } from 'lucide-react';

export const ScienceWorkspace: React.FC = () => {
  return (
    <div className="workspace science-doc">
      <section className="card">
        <h3>
          <ShieldCheck size={16} /> Scientific Positioning & Fundamental Display Limits
        </h3>
        <p>
          <strong>Celestia ClearSight</strong> is an experimental computational vision accessibility
          research platform — <em>not</em> a medical device, diagnostic tool, or replacement for
          prescribed corrective eyewear. Its purpose is to establish honestly where software-only
          display pre-compensation yields genuine readability benefits and where optical physics
          demands conventional accessibility adaptations (magnification, bold typography, positive
          polarity) or corrective lenses.
        </p>

        <div className="limits-grid">
          <div className="limit-box">
            <h4>1. Non-Negative Radiance & Dynamic Range</h4>
            <p>
              Ordinary displays emit non-negative light bounded in linear intensity{' '}
              <code>[0, 1]</code>. Optical deconvolution requires negative light and super-white
              overshoots around sharp strokes. Reserving modest linear headroom (~8–15%) enables
              bounded counter-edges at minimal perceived brightness loss because human luminance
              perception is compressive (sRGB <code>L^(1/2.4)</code>).
            </p>
          </div>
          <div className="limit-box">
            <h4>2. OTF Zero Crossings (Spurious Resolution)</h4>
            <p>
              Unlike a Gaussian blur, a real defocused circular pupil produces an Optical Transfer
              Function with zero crossings (approx.{' '}
              <code>u₀ ≈ 1.22 / (D·|ΔP|)</code> cycles/rad) and negative phase-reversal lobes.
              Frequencies at OTF nulls are physically annihilated on a single-layer 2D screen; no
              inverse filter can restore them without angular light-field hardware (Huang et al., 2014).
            </p>
          </div>
          <div className="limit-box">
            <h4>3. Binocular & Viewing-Distance Sensitivity</h4>
            <p>
              A single 2D screen displays one image to both eyes simultaneously. Anisometropia
              (divergent left/right prescriptions), shifting viewing distances, and variable ambient
              pupil diameter all perturb the true ocular PSF relative to the assumed filter.
            </p>
          </div>
          <div className="limit-box">
            <h4>4. Simulated Similarity ≠ Human Reading Acuity</h4>
            <p>
              As highlighted in recent dual-input neural benchmarks (Alkzir et al., 2026), simulated
              PSNR/SSIM and normally-sighted preference studies do not establish uncorrected human
              reading speed or semantic safety on numbers and dosages. Always verify in the
              Readability Lab.
            </p>
          </div>
        </div>
      </section>

      <section className="card">
        <h3>
          <BookOpen size={16} /> Optical Model Equations & Literature Review
        </h3>
        <div className="equation-list">
          <div className="eq-item">
            <strong>Vertex Distance Conversion (Spectacle → Cornea):</strong>{' '}
            <code>F_c = F_s / (1 − d_v · F_s)</code> applied independently to each principal
            meridian before Thibos power-vector decomposition <code>(M, J₀, J₄₅)</code>.
          </div>
          <div className="eq-item">
            <strong>Unified Residual Ocular Error:</strong>{' '}
            <code>ΔP(θ) = −F_c(θ) + A − 1/z_d</code> with accommodation <code>A ∈ [0, A_max]</code>
            unifying myopia, hyperopia, presbyopia, and regular astigmatism in a single physical
            framework.
          </div>
          <div className="eq-item">
            <strong>OSA/ANSI Z80.28 Zernike Wavefront & Thibos LCA:</strong>{' '}
            <code>C₂⁰ = (M + ΔP_LCA(λ))·R² / (4√3)</code>,{' '}
            <code>C₂⁺² = J₀·R² / (2√6)</code>, <code>C₂⁻² = J₄₅·R² / (2√6)</code>, with
            polychromatic RGB Fraunhofer PSF <code>|FFT(A(ρ)·exp(i·2πW/λ))|²</code>.
          </div>
          <div className="eq-item">
            <strong>ClearSight CSF-Weighted Bounded ADMM:</strong>{' '}
            <code>min_{'{Z=R(x), 0≤x≤1}'} ½‖F⁻¹(W_CSF(ω)(K̂Ẑ − T̂))‖₂² + λ_TV‖∇Z‖₂,₁</code> solved
            via 2-block Fourier ADMM with exact Euclidean projection onto the reflect-consistent
            box set, complete primal/dual residual tracking, and post-solve achromatic chroma
            damping.
          </div>
        </div>

        <div className="table-scroll" style={{ marginTop: 14 }}>
          <table className="data-table table-wrap-text">
            <thead>
              <tr>
                <th>Reference</th>
                <th>Approach</th>
                <th>Key Finding / Relevance to ClearSight</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Alonso et al. (2005, 2013)</strong></td>
                <td>Modified Wiener + dynamic ocular adaptation</td>
                <td>Foundational software pre-compensation; exposed contrast loss vs ringing trade-off.</td>
              </tr>
              <tr>
                <td><strong>Huang et al. (2014)</strong></td>
                <td>4D computational light-field display</td>
                <td>Quantified why 2D screens hit OTF null & contrast limits vs angular displays.</td>
              </tr>
              <tr>
                <td><strong>Ji et al. (CVPR 2014)</strong></td>
                <td>Contrast-ringing analytical tone mapping</td>
                <td>Formalized tone-map trade-off; later benchmarks show global tone-mapping lags direct constrained solvers.</td>
              </tr>
              <tr>
                <td><strong>Montalto, Garcia-Dorado et al. (TOG 2015)</strong></td>
                <td>Constrained Total Variation optimization</td>
                <td>Landmark software-only bounded solver with camera + human observer testing; inspires our TV-ADMM baseline.</td>
              </tr>
              <tr>
                <td><strong>ChromaCorrect (Güzel et al., 2023)</strong></td>
                <td>Differentiable display + LMS cone SGD</td>
                <td>Demonstrated perceptual color space benefits; 4.4s GPU / 843s ARM CPU makes iterative SGD unsuitable for 60 fps mobile.</td>
              </tr>
              <tr>
                <td><strong>Alkzir et al. (2024, 2026) &amp; PyOLimp</strong></td>
                <td>Dual-input NNs (USRNet-PC, DWDN-PC, KerUnc-PC)</td>
                <td>Confirmed [0,1] bounds must live inside training/optimization; human tests remained simulation-only and ARM runtimes remain 118–641 s/frame.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section className="card">
        <h3>
          <Smartphone size={16} /> Future Android Rootless Portability Architecture
        </h3>
        <p>
          ClearSight&apos;s WebGL2 Real-Time FIR prototype directly validates the real-time shader
          path needed for a future rootless Android accessibility filter, while highlighting key
          platform constraints:
        </p>
        <div className="limits-grid">
          <div className="limit-box">
            <h4>
              <Cpu size={14} /> Rendering & Compute Budget (16.6 ms @ 60 Hz)
            </h4>
            <p>
              Full dual-input neural models (118–641 s on ARM CPU) and 5000-step iterative solvers
              cannot run at 60 fps today. A hybrid two-tier architecture is a plausible target:
              precompute a compact personalized spatial FIR kernel (or lightweight tiled GPU HQS
              pass in Vulkan/OpenGL ES 3.0 / Android 13+ AGSL <code>RenderEffect</code>) only when
              optical state changes, targeting a &lt;2 ms fragment pass on mobile GPUs (note: the
              in-browser WebGL2 microbenchmark isolates desktop GPU draw/upload only and does not
              measure end-to-end Android latency).
            </p>
          </div>
          <div className="limit-box">
            <h4>Screen Capture & Overlay Constraints</h4>
            <p>
              Rootless system-wide filtering via <code>MediaProjection</code> +{' '}
              <code>AccessibilityService</code> + <code>TYPE_ACCESSIBILITY_OVERLAY</code> (with{' '}
              <code>FLAG_NOT_TOUCHABLE | FLAG_NOT_FOCUSABLE</code> for touch passthrough) must solve{' '}
              <strong>capture recursion</strong> (excluding the overlay window or pausing capture
              on own composition frames), <code>FLAG_SECURE</code> / DRM blackouts in banking and
              streaming apps, OEM battery killing, and thermal power limits.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
};
