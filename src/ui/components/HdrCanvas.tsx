import React, { useEffect, useRef } from 'react';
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
 * Progressive-enhancement HDR/SDR canvas surface.
 *
 * Keys its underlying `<canvas>` element by active presentation backend (`webgpu-hdr` | `webgl2-hdr` | `sdr-2d`)
 * because an HTMLCanvasElement can only acquire one context type in its lifetime.
 * Always preserves exact content-box CSS dimensions and zero-border calibration geometry.
 */
export const HdrCanvas: React.FC<HdrCanvasProps> = ({
  width,
  height,
  cssWidth,
  cssHeight,
  renderScale,
  useHdrPresentation,
  hdrBackend,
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
  const effectiveBackend: HdrBackend =
    useHdrPresentation && linearRgba && hdrBackend !== 'sdr-2d' ? hdrBackend : 'sdr-2d';

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const webgpuRef = useRef<WebGpuHdrCanvasPresenter | null>(null);
  const webgl2Ref = useRef<WebGl2HdrCanvasPresenter | null>(null);

  // Dispose GPU presenter whenever backend changes or component unmounts
  useEffect(() => {
    return () => {
      webgpuRef.current?.dispose();
      webgpuRef.current = null;
      webgl2Ref.current?.dispose();
      webgl2Ref.current = null;
    };
  }, [effectiveBackend]);

  // Present latest linear HDR or 8-bit SDR frame
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || frameWidth <= 0 || frameHeight <= 0) return;

    if (effectiveBackend === 'webgpu-hdr' && linearRgba) {
      if (!webgpuRef.current) {
        webgpuRef.current = new WebGpuHdrCanvasPresenter(canvas);
      }
      void webgpuRef.current.renderLinearRgba(linearRgba, frameWidth, frameHeight);
      return;
    }

    if (effectiveBackend === 'webgl2-hdr' && linearRgba) {
      if (!webgl2Ref.current) {
        webgl2Ref.current = new WebGl2HdrCanvasPresenter(canvas);
      }
      webgl2Ref.current.renderLinearRgba(linearRgba, frameWidth, frameHeight);
      return;
    }

    if (srgbRgba && srgbRgba.length === frameWidth * frameHeight * 4) {
      if (canvas.width !== frameWidth || canvas.height !== frameHeight) {
        canvas.width = frameWidth;
        canvas.height = frameHeight;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.putImageData(new ImageData(new Uint8ClampedArray(srgbRgba), frameWidth, frameHeight), 0, 0);
    }
  }, [effectiveBackend, linearRgba, srgbRgba, frameWidth, frameHeight]);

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
