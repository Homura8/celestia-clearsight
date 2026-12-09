import React, { useEffect, useRef, useState } from 'react';
import {
  HdrBackend,
  WebGl2HdrCanvasPresenter,
  WebGpuHdrCanvasPresenter,
} from '../../gpu/hdrDisplay';

interface HdrCanvasProps {
  /** Backing pixel width (e.g., 448 at 1x, 896 at 2x HiDPI). */
  width: number;
  /** Backing pixel height (e.g., 336 at 1x, 672 at 2x HiDPI). */
  height: number;
  /** Logical CSS box width (exact 1:1 physical CSS pixels). */
  cssWidth?: number;
  /** Logical CSS box height (exact 1:1 physical CSS pixels). */
  cssHeight?: number;
  renderScale: number;
  /** True when HDR output (> 1.0 SDR white) should be presented via WebGPU/WebGL2 float16. */
  useHdrPresentation: boolean;
  hdrBackend: HdrBackend;
  /** True if Tier-2 WebGL2 RGBA16F fallback is available when WebGPU presentation fails. */
  webgl2HdrFallbackAvailable?: boolean;
  /** Called if an HDR presentation backend fails or loses context so the app keeps radiance consistent. */
  onPresentationFallback?: (
    failedBackend: HdrBackend,
    nextBackend: HdrBackend,
    reason: string
  ) => void;
  /** Interleaved RGBA Float32 linear light in [0, H] when HDR is active. */
  linearRgba?: Float32Array | null;
  /** Standard 8-bit sRGB RGBA [0, 255] fallback for SDR displays or 2D canvas mode. */
  srgbRgba?: Uint8ClampedArray | null;
  /** Actual buffer dimensions (may differ transiently from width/height during DPR switches). */
  frameWidth: number;
  frameHeight: number;
  /** Optional ref to observe the active rendered canvas element (e.g., ResizeObserver). */
  outerCanvasRef?: React.MutableRefObject<HTMLCanvasElement | null>;
  className?: string;
  style?: React.CSSProperties;
  'data-split-layer'?: string;
  'data-split-target'?: string;
}

/**
 * Progressive-enhancement HDR/SDR canvas surface with verified runtime fallback cascade:
 *   webgpu-hdr -> webgl2-hdr (if supported) -> sdr-2d
 *
 * Keys its underlying `<canvas>` element by active presentation backend because an HTMLCanvasElement
 * can only acquire one context type in its lifetime. On presenter error, false return, or
 * device/context loss, immediately cascades down and notifies the parent so computed radiance
 * stays consistent with actual emitted output.
 */
export const HdrCanvas: React.FC<HdrCanvasProps> = ({
  width,
  height,
  cssWidth,
  cssHeight,
  renderScale,
  useHdrPresentation,
  hdrBackend,
  webgl2HdrFallbackAvailable = false,
  onPresentationFallback,
  linearRgba,
  srgbRgba,
  frameWidth,
  frameHeight,
  outerCanvasRef,
  className,
  style,
  'data-split-layer': dataSplitLayer,
  'data-split-target': dataSplitTarget,
}) => {
  const [fallbackOverride, setFallbackOverride] = useState<HdrBackend | null>(null);

  // Reset local override if parent explicitly switches requested backend or turns HDR off
  useEffect(() => {
    setFallbackOverride(null);
  }, [hdrBackend, useHdrPresentation]);

  const requestedBackend: HdrBackend =
    useHdrPresentation && linearRgba && hdrBackend !== 'sdr-2d' ? hdrBackend : 'sdr-2d';
  const effectiveBackend: HdrBackend = fallbackOverride ?? requestedBackend;

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const webgpuRef = useRef<WebGpuHdrCanvasPresenter | null>(null);
  const webgl2Ref = useRef<WebGl2HdrCanvasPresenter | null>(null);
  const fallbackCbRef = useRef(onPresentationFallback);
  fallbackCbRef.current = onPresentationFallback;
  const webgl2FallbackAvailRef = useRef(webgl2HdrFallbackAvailable);
  webgl2FallbackAvailRef.current = webgl2HdrFallbackAvailable;
  // Monotonic backend lifecycle generation (changes ONLY when effectiveBackend changes or unmounts,
  // never on per-frame linearRgba updates) so async context/device-loss callbacks stay valid across frames.
  const backendGenRef = useRef(0);
  const fallbackTriggeredGenRef = useRef(-1);

  // Dispose GPU presenter and advance lifecycle generation whenever backend changes or component unmounts
  useEffect(() => {
    const gen = ++backendGenRef.current;
    return () => {
      if (backendGenRef.current === gen) {
        backendGenRef.current++;
      }
      webgpuRef.current?.dispose();
      webgpuRef.current = null;
      webgl2Ref.current?.dispose();
      webgl2Ref.current = null;
    };
  }, [effectiveBackend]);

  // Present latest linear HDR or 8-bit SDR frame with checked error/loss fallback cascade
  useEffect(() => {
    let frameSuperseded = false;
    const activeGen = backendGenRef.current;
    const canvas = canvasRef.current;
    if (!canvas || frameWidth <= 0 || frameHeight <= 0) return undefined;

    const triggerFallback = (failed: HdrBackend, reason: string) => {
      if (backendGenRef.current !== activeGen) return;
      if (fallbackTriggeredGenRef.current === activeGen) return;
      fallbackTriggeredGenRef.current = activeGen;
      const next: HdrBackend =
        failed === 'webgpu-hdr' && webgl2FallbackAvailRef.current ? 'webgl2-hdr' : 'sdr-2d';
      setFallbackOverride(next);
      fallbackCbRef.current?.(failed, next, reason);
    };

    if (effectiveBackend === 'webgpu-hdr' && linearRgba) {
      if (!webgpuRef.current) {
        webgpuRef.current = new WebGpuHdrCanvasPresenter(canvas, (reason) => {
          triggerFallback('webgpu-hdr', reason);
        });
      }
      webgpuRef.current
        .renderLinearRgba(linearRgba, frameWidth, frameHeight)
        .then((ok) => {
          if (!ok && !frameSuperseded) {
            triggerFallback('webgpu-hdr', 'WebGPU extended HDR presentation failed');
          }
        })
        .catch((err) => {
          if (!frameSuperseded) {
            triggerFallback(
              'webgpu-hdr',
              err instanceof Error ? err.message : 'WebGPU HDR presentation rejected'
            );
          }
        });
      return () => {
        frameSuperseded = true;
      };
    }

    if (effectiveBackend === 'webgl2-hdr' && linearRgba) {
      if (!webgl2Ref.current) {
        webgl2Ref.current = new WebGl2HdrCanvasPresenter(canvas, (reason) => {
          triggerFallback('webgl2-hdr', reason);
        });
      }
      const ok = webgl2Ref.current.renderLinearRgba(linearRgba, frameWidth, frameHeight);
      if (!ok) {
        triggerFallback('webgl2-hdr', 'WebGL2 RGBA16F HDR presentation failed');
      }
      return () => {
        frameSuperseded = true;
      };
    }

    if (srgbRgba && srgbRgba.length === frameWidth * frameHeight * 4) {
      if (canvas.width !== frameWidth || canvas.height !== frameHeight) {
        canvas.width = frameWidth;
        canvas.height = frameHeight;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return undefined;
      ctx.putImageData(
        new ImageData(new Uint8ClampedArray(srgbRgba), frameWidth, frameHeight),
        0,
        0
      );
    }
    return () => {
      frameSuperseded = true;
    };
  }, [
    effectiveBackend,
    linearRgba,
    srgbRgba,
    frameWidth,
    frameHeight,
    webgl2HdrFallbackAvailable,
  ]);

  const mergedStyle: React.CSSProperties = {
    ...(cssWidth !== undefined ? { width: `${cssWidth}px` } : {}),
    ...(cssHeight !== undefined ? { height: `${cssHeight}px` } : {}),
    ...style,
  };

  const mergedClass = [
    className,
    effectiveBackend !== 'sdr-2d' ? 'hdr-canvas-surface' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <canvas
      key={effectiveBackend}
      ref={(node) => {
        canvasRef.current = node;
        if (outerCanvasRef) outerCanvasRef.current = node;
      }}
      width={width}
      height={height}
      data-render-scale={renderScale}
      data-hdr-backend={effectiveBackend}
      data-split-layer={dataSplitLayer}
      data-split-target={dataSplitTarget}
      className={mergedClass}
      style={mergedStyle}
    />
  );
};
