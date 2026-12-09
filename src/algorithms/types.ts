import { LinearRgbImage } from '../optics/chromatic';
import { PsfResult } from '../optics/types';

export type AlgorithmId =
  | 'unmodified'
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
    id: 'csf-perceptual-admm',
    name: 'ClearSight CSF-Weighted Bounded ADMM',
    shortName: 'CSF-ADMM',
    category: 'bounded-optimization',
    personalized: true,
    reference: 'Barten CSF + Bounded TV-ADMM + Polychromatic LCA',
    description:
      'Convex box-constrained [0,1] pre-compensation weighting retinal fidelity by the human Barten CSF and ocular chromatic aberration, avoiding wasted dynamic range at OTF nulls and invisible frequencies.',
  },
  {
    id: 'bounded-tv-admm',
    name: 'Bounded TV-ADMM (Montalto / HQS-PC)',
    shortName: 'TV-ADMM',
    category: 'bounded-optimization',
    personalized: true,
    reference: 'Montalto et al. (2015) / PyOLimp HQS-PC',
    description:
      'Constrained total-variation optimization enforcing exact [0, 1] physical display limits inside the solver via fast Fourier ADMM.',
  },
  {
    id: 'realtime-fir',
    name: 'Real-Time Compact FIR Shader (Mobile-Ready)',
    shortName: 'RT-FIR',
    category: 'realtime-gpu',
    personalized: true,
    reference: 'Compact spatial inverse kernel (WebGL2 / Android GPU prototype)',
    description:
      '15×15 personalized CSF-regularized spatial inverse filter with soft-knee range preservation, designed for <2 ms 60 fps mobile GPU execution.',
  },
  {
    id: 'wiener-affine',
    name: 'Wiener + Linear Rescaling (Alonso / Huang)',
    shortName: 'Wiener-Lin',
    category: 'classical-optical',
    personalized: true,
    reference: 'Alonso et al. (2005) / Huang et al. (2012)',
    description:
      'Frequency-domain Wiener/Tikhonov deconvolution linearly compressed into [0,1]. Demonstrates ringing-free filtering and the classic contrast-loss trade-off.',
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
    name: 'Contrast–Ringing Tone-Mapped Deconvolution (Ji)',
    shortName: 'Ji-ToneMap',
    category: 'classical-optical',
    personalized: true,
    reference: 'Ji et al. (CVPR 2014)',
    description:
      'Regularized inverse filtering followed by histogram-mode-anchored non-linear tone mapping to explicitly tune the contrast vs ringing trade-off.',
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
      'Increases luminance contrast without spatial deconvolution. Useful comparison for legibility vs optical sharpening.',
  },
];

export interface PrecompensationContext {
  psf: PsfResult;
  luminanceCdM2: number;
}
