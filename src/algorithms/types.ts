import { LinearRgbImage } from '../optics/chromatic';
import { PsfResult } from '../optics/types';

export type AlgorithmId =
  | 'unmodified'
  | 'clearsight-legibility'
  | 'legibility-realtime'
  | 'wiener-affine'
  | 'wiener-clipped'
  | 'ji-tonemap'
  | 'bounded-tv-admm'
  | 'csf-perceptual-admm'
  | 'realtime-fir'
  | 'unsharp-mask'
  | 'high-contrast';

export interface AlgorithmParams {
  // General strength & physical display headroom
  strength: number; // 0..1 overall compensation aggressiveness (default 0.75)
  contrastHeadroom: number; // 0..0.30 dynamic-range headroom reserved for pre-comp overshoots (default 0.12)
  // Regularization & solver controls
  wienerReg: number; // Regularization K for Wiener/Tikhonov (default 0.025)
  tvWeight: number; // Total-variation ringing suppression weight (default 0.008)
  admmIterations: number; // Convex ADMM iterations (default 12)
  jiBalance: number; // 0 = linear tone map (low ringing), 1 = aggressive contrast (default 0.55)
  unsharpAmount: number; // Unsharp mask gain (default 1.4)
  unsharpSigmaPx: number; // Unsharp mask Gaussian radius in px (default 2.2)
  highContrastGain: number; // Linear contrast boost around 0.5 (default 1.35)
}

export const DEFAULT_ALGORITHM_PARAMS: AlgorithmParams = {
  strength: 0.78,
  contrastHeadroom: 0.12,
  wienerReg: 0.025,
  tvWeight: 0.007,
  admmIterations: 12,
  jiBalance: 0.55,
  unsharpAmount: 1.4,
  unsharpSigmaPx: 2.2,
  highContrastGain: 1.35,
};

export interface AlgorithmResult {
  algorithmId: AlgorithmId;
  displayed: LinearRgbImage; // Strictly in [0, 1] linear display light
  computeTimeMs: number;
  preClipMin: number; // Minimum raw unconstrained intensity before range enforcement
  preClipMax: number; // Maximum raw unconstrained intensity before range enforcement
  clippedFraction: number; // Fraction of pixels hitting 0 or 1 display limits
  iterationsUsed: number;
  objectiveInitial?: number; // Initial padded reflect-consistent convex objective F(R * target)
  objectiveSolverFinal?: number; // Convex objective F(Z^K) of final ADMM iterate before post-processing
  objectiveFinal?: number; // Convex objective F(R * displayed) of actual returned output after any post-processing
  primalResidual?: number; // Complete 2-block ADMM RMS primal residual sqrt((||X-Z||^2 + ||DxX-Wx||^2 + ||DyX-Wy||^2) / (3N))
  dualResidual?: number; // Complete 2-block ADMM RMS dual residual ||rho_Z*dZ + rho_W*div(dW)|| / sqrt(N)
  converged?: boolean;
  notes?: string;
}

export interface AlgorithmMetadata {
  id: AlgorithmId;
  name: string;
  shortName: string;
  category: 'baseline' | 'classical-optical' | 'bounded-optimization' | 'realtime-gpu';
  personalized: boolean;
  reference: string;
  description: string;
}

export const ALGORITHM_CATALOG: AlgorithmMetadata[] = [
  {
    id: 'unmodified',
    name: 'Unmodified Original',
    shortName: 'Original',
    category: 'baseline',
    personalized: false,
    reference: 'Control baseline',
    description: 'Original display signal without optical pre-compensation or enhancement.',
  },
  {
    id: 'clearsight-legibility',
    name: 'ClearSight Legibility (Achromatic, Contrast-Targeted, Defocus-Robust)',
    shortName: 'Legibility',
    category: 'bounded-optimization',
    personalized: true,
    reference:
      'ClearSight 2026 effectiveness study (luminance-PSF bounded ADMM + explicit target contrast + ±0.125 D expected-loss ensemble, true-black text)',
    description:
      'Solves one achromatic luminance plane against the photopic luminance PSF (no colour fringes on text), targets a sharp letter at reduced contrast instead of the unattainable full-contrast original while keeping text at true display black, and averages over ±0.125 D defocus uncertainty so small prescription or distance errors do not distort text.',
  },
  {
    id: 'legibility-realtime',
    name: 'ClearSight Legibility Real-Time (Single-Pass FIR)',
    shortName: 'Legibility-RT',
    category: 'realtime-gpu',
    personalized: true,
    reference: 'Closed-form, ensemble-robust luminance inverse of the Legibility design cropped to a compact FIR',
    description:
      'Single-pass GPU tier of ClearSight Legibility: one achromatic CSF-weighted, ±0.25 D-robust inverse kernel (15×15 at 1×, 29×29 at 2×) applied identically to R, G and B with the same target-contrast mapping. Effective while the blur fits the kernel support.',
  },
  {
    id: 'csf-perceptual-admm',
    name: 'ClearSight CSF-Weighted Bounded ADMM',
    shortName: 'CSF-ADMM',
    category: 'bounded-optimization',
    personalized: true,
    reference: 'Original adaptation (Barten CSF + Bounded TV-ADMM + Polychromatic LCA)',
    description:
      'Convex box-constrained [0,1] ADMM weighting retinal fidelity by the human Barten CSF with polychromatic LCA and achromatic chroma damping.',
  },
  {
    id: 'bounded-tv-admm',
    name: 'Bounded TV-ADMM (Montalto / HQS-PC-Inspired)',
    shortName: 'TV-ADMM',
    category: 'bounded-optimization',
    personalized: true,
    reference: 'Inspired by Montalto et al. (2015) & PyOLimp HQS-PC (Fourier ADMM adaptation)',
    description:
      'Convex box-constrained [0,1] total-variation optimization solved via closed-form Fourier ADMM with reflect-consistent boundaries (adaptation rather than exact RTV/Adam reproduction).',
  },
  {
    id: 'realtime-fir',
    name: 'Real-Time Compact FIR Shader (Mobile-Ready Prototype)',
    shortName: 'RT-FIR',
    category: 'realtime-gpu',
    personalized: true,
    reference: 'Compact 15×15 spatial inverse convolution kernel (WebGL2 / Android GPU prototype)',
    description:
      '15×15 personalized CSF-regularized spatial inverse convolution filter with soft-knee range preservation; effective only while optical blur fits within kernel support (≤15 px).',
  },
  {
    id: 'wiener-affine',
    name: 'Wiener + Linear Rescaling (Alonso / Huang-Inspired)',
    shortName: 'Wiener-Lin',
    category: 'classical-optical',
    personalized: true,
    reference: 'Inspired by Alonso et al. (2005) & Huang et al. (2012)',
    description:
      'Frequency-domain Wiener/Tikhonov deconvolution linearly rescaled into [0,1]. Demonstrates ringing-free filtering and the classic contrast-loss trade-off.',
  },
  {
    id: 'wiener-clipped',
    name: 'Wiener + Hard Clipping',
    shortName: 'Wiener-Clip',
    category: 'classical-optical',
    personalized: true,
    reference: 'Unconstrained inverse filter + display clipping',
    description:
      'Frequency-domain Wiener deconvolution clipped directly to [0,1]. Demonstrates high contrast retention alongside clipping distortion and halo ringing.',
  },
  {
    id: 'ji-tonemap',
    name: 'Mode-Anchored Tone-Mapped Deconvolution (Ji-Inspired)',
    shortName: 'Ji-ToneMap',
    category: 'classical-optical',
    personalized: true,
    reference: 'Inspired by Ji et al. (CVPR 2014) — smooth tanh shoulder adaptation',
    description:
      'Regularized inverse filtering followed by histogram-mode-anchored hyperbolic-tangent tone mapping approximating the contrast vs. ringing trade-off (adaptation, not exact Bezier reproduction).',
  },
  {
    id: 'unsharp-mask',
    name: 'Conventional Unsharp Mask (Non-Personalized)',
    shortName: 'Unsharp',
    category: 'baseline',
    personalized: false,
    reference: 'Standard isotropic sharpening baseline',
    description:
      'Isotropic Gaussian unsharp masking independent of refractive prescription. Tests whether personalized PSF inversion genuinely outperforms generic sharpening.',
  },
  {
    id: 'high-contrast',
    name: 'High-Contrast Boost (Non-Personalized)',
    shortName: 'High-Contrast',
    category: 'baseline',
    personalized: false,
    reference: 'Conventional display accessibility baseline',
    description:
      'Increases luminance contrast around mid-gray without spatial deconvolution. Useful comparison for legibility vs. optical sharpening.',
  },
];

export interface PrecompensationContext {
  psf: PsfResult;
  /**
   * Optional defocus-uncertainty ensemble (PSFs at the design defocus ± offsets with prior weights)
   * used by robust methods ('clearsight-legibility'). Must be generated at the same pixel scale as `psf`.
   */
  psfEnsemble?: Array<{ psf: PsfResult; weight: number }>;
  luminanceCdM2: number;
  /** Physical maximum linear display radiance relative to SDR diffuse white (1.0 = SDR, >1.0 = HDR headroom). */
  maxDisplayRadiance?: number;
  /** Backing pixel scale factor relative to CSS pixels (1 = canonical CSS grid, 2 = 2× HiDPI). */
  pixelScale?: number;
}
