import {
  DEFAULT_ALGORITHM_PARAMS,
  designCompactInverseKernel,
  runRealtimeFirPrecompensation,
} from '../algorithms';
import {
  DEFAULT_HOA,
  DEFAULT_OPTICAL_CONFIG,
  generatePsf,
  linearRgbToRgba,
  OpticalConfig,
  rgbaToLinearRgb,
} from '../optics';
import {
  MNREAD_SENTENCES,
  renderLandoltTrialCanvas,
  renderMnreadSentenceCanvas,
} from '../stimuli/generators';
import { verifyWebGl2HdrRowMapping } from './hdrDisplay';
import { WebGl2PrecompRenderer } from './webglFilter';

export interface BrowserParityReport {
  webglSupported: boolean;
  rendererInfo: string;
  zeroStrengthMaxByteErr: number;
  zeroBlendMaxByteErr: number;
  asymmetricComaMaxByteErr: number;
  asymmetricComaMeanByteErr: number;
  asymmetricComaGpuCentroidY: number;
  asymmetricComaCpuCentroidY: number;
  asymmetricComaCentroidDiffPx: number;
  webgl2HdrRowMappingSupported: boolean;
  webgl2HdrRowMappingPassed: boolean;
  webgl2HdrRowMappingMaxErr: number;
  mnreadNarrowCanvasWidth: number;
  mnreadRequiresHorizontalScroll: boolean;
  mnreadClippedAtHardCeiling: boolean;
  mnreadRightmostInkBeforeMargin: boolean;
  landoltDisplayLimitedDetected: boolean;
  landoltActualLogMarWhenClamped: number;
  allPassed: boolean;
}

/**
 * Real-browser GPU + 2D Canvas regression verification harness.
 * Executes production WebGl2PrecompRenderer shaders on the live browser GPU and compares
 * readback RGBA pixels directly against the CPU reference (`runRealtimeFirPrecompensation`),
 * plus verifies unclipped MNREAD canvas geometry and display-limited Landolt C geometry.
 */
export function runBrowserParityVerification(): BrowserParityReport {
  const W = 64;
  const H = 64;
  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = W;
  srcCanvas.height = H;
  const sctx = srcCanvas.getContext('2d', { willReadFrequently: true })!;

  // Synthetic test image covering dark (<0.04 linear), mid, and bright (>0.96 linear) bands
  // plus a crisp asymmetric horizontal bar sensitive to vertical coma phase/orientation.
  const srcImg = sctx.createImageData(W, H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 4;
      let r = Math.round((x / (W - 1)) * 255);
      let g = Math.round((y / (H - 1)) * 255);
      let b = y < 10 ? 12 : y > 54 ? 250 : 128; // Explicitly probe soft-knee regions [0,0.04] & [0.96,1]!
      if (y >= 28 && y <= 35 && x >= 12 && x <= 52) {
        r = 248;
        g = 248;
        b = 248;
      } else if (y >= 20 && y <= 43 && x >= 8 && x <= 56) {
        r = 18;
        g = 18;
        b = 18;
      }
      srcImg.data[idx] = r;
      srcImg.data[idx + 1] = g;
      srcImg.data[idx + 2] = b;
      srcImg.data[idx + 3] = 255;
    }
  }
  sctx.putImageData(srcImg, 0, 0);
  const srcRgba = sctx.getImageData(0, 0, W, H).data;
  const srcLinear = rgbaToLinearRgb(srcRgba, W, H);

  const glCanvas = document.createElement('canvas');
  glCanvas.width = W;
  glCanvas.height = H;
  const renderer = new WebGl2PrecompRenderer(glCanvas);
  const supported = renderer.isSupported();
  const rendererInfo = renderer.getRendererInfo();

  const comaCfg: OpticalConfig = {
    ...DEFAULT_OPTICAL_CONFIG,
    eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
    viewingDistanceCm: 10000,
    displayPpi: 110,
    pupilDiameterMm: 5.5,
    autoPupilFromLuminance: false,
    accommodationMode: 'relaxed',
    psfModel: 'wave-monochromatic',
    hoa: { ...DEFAULT_HOA, c3m1: 0.55 }, // Strong asymmetric vertical coma
  };
  const comaPsf = generatePsf(comaCfg, { maxKernelSize: 31 });

  let zeroStrengthMaxByteErr = -1;
  let zeroBlendMaxByteErr = -1;
  let asymmetricComaMaxByteErr = -1;
  let asymmetricComaMeanByteErr = -1;
  let asymmetricComaGpuCentroidY = 0;
  let asymmetricComaCpuCentroidY = 0;

  if (supported) {
    // 1. strength = 0, blend = 1.0 -> MUST be bit-exact identity (bypassing soft-knee!)
    const kZero = designCompactInverseKernel(
      comaPsf,
      { ...DEFAULT_ALGORITHM_PARAMS, strength: 0 },
      180,
      15
    );
    renderer.render(srcCanvas, kZero, 1.0, 1);
    const gpuZero = renderer.readPixelsTopDown()!;
    zeroStrengthMaxByteErr = 0;
    for (let i = 0; i < srcRgba.length; i += 4) {
      for (let c = 0; c < 3; c++) {
        zeroStrengthMaxByteErr = Math.max(
          zeroStrengthMaxByteErr,
          Math.abs(gpuZero[i + c] - srcRgba[i + c])
        );
      }
    }

    // 2. strength = 0.85, blend = 0.0 -> MUST be bit-exact identity
    const activeParams = { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.85, contrastHeadroom: 0.1 };
    const kComa = designCompactInverseKernel(comaPsf, activeParams, 180, 15);
    renderer.render(srcCanvas, kComa, 0.0, 1);
    const gpuBlend0 = renderer.readPixelsTopDown()!;
    zeroBlendMaxByteErr = 0;
    for (let i = 0; i < srcRgba.length; i += 4) {
      for (let c = 0; c < 3; c++) {
        zeroBlendMaxByteErr = Math.max(
          zeroBlendMaxByteErr,
          Math.abs(gpuBlend0[i + c] - srcRgba[i + c])
        );
      }
    }

    // 3. Asymmetric vertical coma kernel at strength = 0.85, blend = 1.0 -> MUST match CPU convolution!
    renderer.render(srcCanvas, kComa, 1.0, 1);
    const gpuComa = renderer.readPixelsTopDown()!;
    const cpuComa = runRealtimeFirPrecompensation(srcLinear, comaPsf, activeParams, 180);
    const cpuComaRgba = linearRgbToRgba(cpuComa.displayed);

    asymmetricComaMaxByteErr = 0;
    let sumErr = 0;
    let count = 0;
    for (let i = 0; i < cpuComaRgba.length; i += 4) {
      for (let c = 0; c < 3; c++) {
        const d = Math.abs(gpuComa[i + c] - cpuComaRgba[i + c]);
        if (d > asymmetricComaMaxByteErr) asymmetricComaMaxByteErr = d;
        sumErr += d;
        count++;
      }
    }
    asymmetricComaMeanByteErr = sumErr / count;

    const barCentroidY = (rgba: Uint8ClampedArray) => {
      let num = 0;
      let den = 0;
      for (let y = 20; y <= 43; y++) {
        for (let x = 14; x <= 50; x++) {
          const v = rgba[(y * W + x) * 4 + 1] / 255;
          const w = Math.max(0, v - 0.3);
          num += w * y;
          den += w;
        }
      }
      return den > 0 ? num / den : 31.5;
    };
    asymmetricComaGpuCentroidY = barCentroidY(gpuComa);
    asymmetricComaCpuCentroidY = barCentroidY(cpuComaRgba);
  }
  renderer.dispose();

  // 4. Real DOM MNREAD unclipped canvas check on narrow smartphone viewport (390 px)
  const mnCanvas = document.createElement('canvas');
  const mnGeom = renderMnreadSentenceCanvas(
    mnCanvas,
    MNREAD_SENTENCES[0],
    0.7,
    65, // High enough PPD that +0.70 logMAR sentence width >> 390 px
    'positive',
    false,
    390
  );
  const mctx = mnCanvas.getContext('2d', { willReadFrequently: true })!;
  const mData = mctx.getImageData(0, 0, mnCanvas.width, mnCanvas.height).data;
  // Check right margin (last 6 columns should be clean background, while ink exists between x=300 and width-8)
  let rightMarginHasInk = false;
  let rightTextBodyHasInk = false;
  for (let y = 0; y < mnCanvas.height; y++) {
    for (let x = Math.max(0, mnCanvas.width - 6); x < mnCanvas.width; x++) {
      if (mData[(y * mnCanvas.width + x) * 4] < 120) rightMarginHasInk = true;
    }
    for (let x = Math.min(mnCanvas.width - 8, 300); x < mnCanvas.width - 8; x++) {
      if (mData[(y * mnCanvas.width + x) * 4] < 120) rightTextBodyHasInk = true;
    }
  }
  const mnreadRightmostInkBeforeMargin = rightTextBodyHasInk && !rightMarginHasInk;

  // 5. Real DOM Landolt C display-limited detection check at low PPD (35 px/deg, nominal -0.15 logMAR)
  const lcCanvas = document.createElement('canvas');
  const lcGeom = renderLandoltTrialCanvas(lcCanvas, -0.15, 35, 'right', 'positive');

  // 6. WebGL2 HDR presenter vertical row-mapping bijectivity check (verifies row 0..H-1 exact mapping)
  const hdrRowCheck = verifyWebGl2HdrRowMapping();

  const centroidDiff = Math.abs(asymmetricComaGpuCentroidY - asymmetricComaCpuCentroidY);
  const allPassed =
    supported &&
    zeroStrengthMaxByteErr === 0 &&
    zeroBlendMaxByteErr === 0 &&
    asymmetricComaMaxByteErr <= 2 &&
    centroidDiff < 0.05 &&
    (!hdrRowCheck.supported || hdrRowCheck.passed) &&
    mnGeom.width > 390 &&
    mnGeom.requiresHorizontalScroll &&
    !mnGeom.clippedAtHardCeiling &&
    mnreadRightmostInkBeforeMargin &&
    lcGeom.displayLimited &&
    lcGeom.actualLogMar > 0.2;

  return {
    webglSupported: supported,
    rendererInfo,
    zeroStrengthMaxByteErr,
    zeroBlendMaxByteErr,
    asymmetricComaMaxByteErr,
    asymmetricComaMeanByteErr,
    asymmetricComaGpuCentroidY,
    asymmetricComaCpuCentroidY,
    asymmetricComaCentroidDiffPx: centroidDiff,
    webgl2HdrRowMappingSupported: hdrRowCheck.supported,
    webgl2HdrRowMappingPassed: hdrRowCheck.passed,
    webgl2HdrRowMappingMaxErr: hdrRowCheck.maxRowErr,
    mnreadNarrowCanvasWidth: mnGeom.width,
    mnreadRequiresHorizontalScroll: mnGeom.requiresHorizontalScroll,
    mnreadClippedAtHardCeiling: mnGeom.clippedAtHardCeiling,
    mnreadRightmostInkBeforeMargin,
    landoltDisplayLimitedDetected: lcGeom.displayLimited,
    landoltActualLogMarWhenClamped: lcGeom.actualLogMar,
    allPassed,
  };
}
