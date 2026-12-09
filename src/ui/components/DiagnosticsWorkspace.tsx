import React, { useEffect, useRef, useState } from 'react';
import { AlgorithmId, AlgorithmParams } from '../../algorithms';
import { SensitivityPoint } from '../../metrics/metrics';
import { OpticalConfig, OpticalModelReliability, PsfResult } from '../../optics';
import type { BenchmarkRow } from '../../worker/computeWorker';
import type { EffectiveHdrState } from '../../gpu/hdrDisplay';
import { Activity, AlertTriangle, BarChart3, Play, ShieldAlert } from 'lucide-react';

export interface BenchmarkReliabilityMeta {
  psfReliability: OpticalModelReliability;
  capturedEnergyFraction: number;
  nyquistSafe: boolean;
  reliabilityNotes: string[];
}

interface DiagnosticsWorkspaceProps {
  config: OpticalConfig;
  psf: PsfResult | null;
  algorithmId: AlgorithmId;
  algoParams: AlgorithmParams;
  effectiveHdrState?: EffectiveHdrState;
  benchmarkRows: BenchmarkRow[] | null;
  benchmarkMeta?: BenchmarkReliabilityMeta | null;
  benchmarkStale?: boolean;
  isBenchmarking: boolean;
  onRunBenchmarkAll: () => void;
  sensitivityAxis: 'defocusD' | 'distanceCm' | 'pupilMm';
  sensitivityPoints: SensitivityPoint[] | null;
  sensitivityStale?: boolean;
  isSweeping: boolean;
  onRunSensitivitySweep: (axis: 'defocusD' | 'distanceCm' | 'pupilMm') => void;
}

type PsfVisMode = 'polychromatic-linear' | 'polychromatic-log' | 'luminance-heatmap';

export const DiagnosticsWorkspace: React.FC<DiagnosticsWorkspaceProps> = ({
  config,
  psf,
  algorithmId,
  effectiveHdrState,
  benchmarkRows,
  benchmarkMeta,
  benchmarkStale,
  isBenchmarking,
  onRunBenchmarkAll,
  sensitivityAxis,
  sensitivityPoints,
  sensitivityStale,
  isSweeping,
  onRunSensitivitySweep,
}) => {
  const [psfVis, setPsfVis] = useState<PsfVisMode>('polychromatic-log');
  const psfCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Render 2D PSF visualization with accurate scale & optional log dynamic compression
  useEffect(() => {
    const canvas = psfCanvasRef.current;
    if (!canvas || !psf) return;
    const visSize = 220;
    canvas.width = visSize;
    canvas.height = visSize;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const kSize = psf.size;
    const off = document.createElement('canvas');
    off.width = kSize;
    off.height = kSize;
    const octx = off.getContext('2d');
    if (!octx) return;

    const img = octx.createImageData(kSize, kSize);
    const [pr, pg, pb] = psf.channels;
    const lum = psf.luminancePsf;

    let maxR = 1e-12;
    let maxG = 1e-12;
    let maxB = 1e-12;
    let maxL = 1e-12;
    for (let i = 0; i < kSize * kSize; i++) {
      if (pr[i] > maxR) maxR = pr[i];
      if (pg[i] > maxG) maxG = pg[i];
      if (pb[i] > maxB) maxB = pb[i];
      if (lum[i] > maxL) maxL = lum[i];
    }
    const maxRGB = Math.max(maxR, maxG, maxB);

    const mapVal = (v: number, peak: number, logScale: boolean) => {
      const norm = Math.max(0, v / peak);
      if (!logScale) return Math.pow(norm, 0.55); // Slight gamma for visibility of dim tails
      return Math.log10(1 + 99 * norm) / 2; // 2-decade log scale reveals Airy rings & fringes
    };

    for (let i = 0; i < kSize * kSize; i++) {
      let r = 0;
      let g = 0;
      let b = 0;
      if (psfVis === 'luminance-heatmap') {
        const t = mapVal(lum[i], maxL, true);
        // Perceptually ordered inferno-like colormap
        r = Math.min(255, Math.round(255 * Math.pow(t, 0.65)));
        g = Math.min(255, Math.round(255 * Math.pow(Math.max(0, t - 0.15) / 0.85, 1.2)));
        b = Math.min(255, Math.round(255 * Math.sin(t * Math.PI) * 0.7 + 255 * Math.pow(t, 3) * 0.6));
      } else {
        const isLog = psfVis === 'polychromatic-log';
        r = Math.round(255 * mapVal(pr[i], maxRGB, isLog));
        g = Math.round(255 * mapVal(pg[i], maxRGB, isLog));
        b = Math.round(255 * mapVal(pb[i], maxRGB, isLog));
      }
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);

    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, visSize, visSize);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, visSize, visSize);

    // Crosshair & geometric blur diameter indicator
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(visSize / 2, 0);
    ctx.lineTo(visSize / 2, visSize);
    ctx.moveTo(0, visSize / 2);
    ctx.lineTo(visSize, visSize / 2);
    ctx.stroke();

    const blurRadiusVis = ((psf.residual.geometricBlurDiameterPx * 0.5) / kSize) * visSize;
    if (blurRadiusVis >= 2 && blurRadiusVis < visSize * 0.48) {
      ctx.strokeStyle = 'rgba(90, 220, 255, 0.65)';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(visSize / 2, visSize / 2, blurRadiusVis, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [psf, psfVis]);

  // Build SVG path helper for MTF plot
  const renderMtfSvg = () => {
    if (!psf) return null;
    const { mtf } = psf;
    const W = 520;
    const H = 225;
    const padL = 44;
    const padR = 26;
    const padT = 16;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxFreq = Math.min(35, Math.max(12, psf.residual.pixelsPerDegree * 0.5));

    const xOf = (f: number) => padL + (Math.min(maxFreq, f) / maxFreq) * plotW;
    const yOf = (v: number) => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;

    const toPath = (arr: Float64Array) => {
      const pts: string[] = [];
      for (let i = 0; i < mtf.frequenciesCpd.length; i++) {
        const f = mtf.frequenciesCpd[i];
        if (f > maxFreq) break;
        pts.push(`${pts.length === 0 ? 'M' : 'L'}${xOf(f).toFixed(1)},${yOf(arr[i]).toFixed(1)}`);
      }
      return pts.join(' ');
    };

    return (
      <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg" role="img" aria-label="MTF and Barten CSF curve">
        {/* Grid */}
        {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
          <g key={v}>
            <line x1={padL} y1={yOf(v)} x2={W - padR} y2={yOf(v)} className="chart-grid" />
            <text x={padL - 6} y={yOf(v) + 4} textAnchor="end" className="chart-tick">
              {v.toFixed(2)}
            </text>
          </g>
        ))}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const f = t * maxFreq;
          return (
            <g key={t}>
              <line x1={xOf(f)} y1={padT} x2={xOf(f)} y2={H - padB} className="chart-grid" />
              <text
                x={xOf(f)}
                y={H - 14}
                textAnchor={t === 1 ? 'end' : 'middle'}
                className="chart-tick"
              >
                {f.toFixed(0)} cpd
              </text>
            </g>
          );
        })}

        {/* Reading frequency band shading (3 - 12 cpd) */}
        <rect
          x={xOf(3)}
          y={padT}
          width={Math.max(0, xOf(Math.min(12, maxFreq)) - xOf(3))}
          height={plotH}
          className="chart-band-reading"
        />

        {/* Analytical Diffraction-Limited Ceiling */}
        <path d={toPath(mtf.diffractionMtf)} className="line-diffraction" />
        {/* Barten CSF Detection Threshold (1 / CSF) */}
        <path d={toPath(mtf.bartenThresholdModulation)} className="line-csf" />
        {/* Horizontal & Vertical MTFs (reveals astigmatism asymmetry) */}
        <path d={toPath(mtf.horizontalMtf)} className="line-mtf-h" />
        <path d={toPath(mtf.verticalMtf)} className="line-mtf-v" />
        {/* Azimuthal Radial MTF */}
        <path d={toPath(mtf.radialMtf)} className="line-mtf-radial" />

        {/* First OTF zero crossing marker */}
        {mtf.firstZeroCrossingCpd !== null && mtf.firstZeroCrossingCpd <= maxFreq && (
          <g>
            <line
              x1={xOf(mtf.firstZeroCrossingCpd)}
              y1={padT}
              x2={xOf(mtf.firstZeroCrossingCpd)}
              y2={H - padB}
              className="line-zero-cross"
            />
            <text
              x={Math.min(W - padR - 4, xOf(mtf.firstZeroCrossingCpd) + 5)}
              y={padT + 14}
              className="chart-annotation-danger"
            >
              1st OTF Null ({mtf.firstZeroCrossingCpd.toFixed(1)} cpd)
            </text>
          </g>
        )}
      </svg>
    );
  };

  return (
    <div className="workspace">
      {/* Row 1: PSF Inspector + MTF/CSF Graph */}
      <div className="diag-grid">
        <section className="card">
          <div className="card-header">
            <h3>
              <Activity size={16} /> Optical Point Spread Function (PSF)
            </h3>
            <select
              value={psfVis}
              onChange={(e) => setPsfVis(e.target.value as PsfVisMode)}
              className="select-sm"
            >
              <option value="polychromatic-log">RGB LCA (Log Scale)</option>
              <option value="polychromatic-linear">RGB LCA (Linear)</option>
              <option value="luminance-heatmap">Luminance Heatmap</option>
            </select>
          </div>
          <div className="psf-layout">
            <canvas ref={psfCanvasRef} className="psf-canvas" />
            {psf && (
              <div className="psf-meta">
                <div className="kv-row">
                  <span>Model</span>
                  <strong className="mono">{config.psfModel}</strong>
                </div>
                <div className="kv-row">
                  <span>Kernel / Recommended</span>
                  <strong className="mono">
                    {psf.size}×{psf.size} px (rec ≥{psf.requiredKernelSize} px)
                  </strong>
                </div>
                <div className="kv-row">
                  <span>PSF Energy Captured</span>
                  <strong className={psf.isTruncated ? 'delta-neg mono' : 'delta-pos mono'}>
                    {(psf.capturedEnergyFraction * 100).toFixed(1)}%
                    {psf.isTruncated ? ' (Truncated!)' : ' (Full)'}
                  </strong>
                </div>
                <div className="kv-row">
                  <span>Pupil FFT / Phase Step</span>
                  <strong className={psf.nyquistSafe ? 'delta-pos mono' : 'delta-neg mono'}>
                    {psf.pupilGridSize}² ({psf.oversampleFactor}×) • {psf.maxPhaseStepRad.toFixed(2)} rad
                    {psf.nyquistSafe ? ' < π' : ' ≥ π!'}
                  </strong>
                </div>
                <div className="kv-row">
                  <span>Model Reliability</span>
                  <strong
                    className={
                      psf.modelReliability === 'reliable'
                        ? 'delta-pos'
                        : psf.modelReliability === 'degraded'
                          ? 'badge badge-warn'
                          : 'delta-neg'
                    }
                  >
                    {psf.modelReliability}
                  </strong>
                </div>
                <div className="kv-row">
                  <span>Strehl Ratio (555 nm)</span>
                  <strong className="mono">{psf.strehlRatio.toFixed(3)}</strong>
                </div>
                <div className="kv-row">
                  <span>Zernike C₂⁰ / C₂⁺² / C₂⁻²</span>
                  <strong className="mono">
                    {psf.zernikeSecondOrder.c20Um.toFixed(2)} / {psf.zernikeSecondOrder.c2p2Um.toFixed(2)} /{' '}
                    {psf.zernikeSecondOrder.c2m2Um.toFixed(2)} µm
                  </strong>
                </div>
                <div className="kv-row">
                  <span>Complex Null / Phase Reversal</span>
                  <strong className={psf.mtf.firstNearNullCpd !== null ? 'delta-neg mono' : 'mono'}>
                    {psf.mtf.firstNearNullCpd !== null
                      ? `${psf.mtf.firstNearNullCpd.toFixed(1)} cpd`
                      : 'None'}
                    {' / '}
                    {psf.mtf.firstPhaseReversalCpd !== null
                      ? `${psf.mtf.firstPhaseReversalCpd.toFixed(1)} cpd`
                      : 'None'}
                  </strong>
                </div>
              </div>
            )}
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h3>
              <BarChart3 size={16} /> Modulation Transfer Function (MTF) & Barten CSF
            </h3>
            {psf && (
              <span className="mono badge badge-muted">
                MTF50: {psf.mtf.cutoff50Cpd.toFixed(1)} cpd • MTF10: {psf.mtf.cutoff10Cpd.toFixed(1)} cpd
              </span>
            )}
          </div>
          {renderMtfSvg()}
          <div className="chart-legend">
            <span><i className="swatch swatch-radial" /> Radial MTF</span>
            <span><i className="swatch swatch-h" /> Horiz MTF</span>
            <span><i className="swatch swatch-v" /> Vert MTF</span>
            <span><i className="swatch swatch-diff" /> Diffraction Ceiling</span>
            <span><i className="swatch swatch-csf" /> Barten Threshold (1/CSF)</span>
            <span><i className="swatch swatch-band" /> Core Reading Band (3–12 cpd)</span>
          </div>
        </section>
      </div>

      {/* Row 2: Full 9-Algorithm Benchmark Matrix */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3>
              Comparative Algorithm &amp; Baseline Benchmark (Active Stimulus &amp; PSF){' '}
              {effectiveHdrState && (
                <span className="badge badge-muted mono">{effectiveHdrState.shortLabel}</span>
              )}{' '}
              {benchmarkStale && <span className="badge badge-warn">Stale — re-run</span>}
            </h3>
            <p className="sub-caption">
              Evaluates all 9 methods through the exact same linear-light optical PSF. Compare
              simulated retinal fidelity, contrast retention, ringing overshoot, clipping, and runtime.
            </p>
          </div>
          <button
            type="button"
            className="btn-primary"
            disabled={isBenchmarking}
            onClick={onRunBenchmarkAll}
          >
            <Play size={14} /> {isBenchmarking ? 'Benchmarking all 9…' : 'Run All 9 Algorithms'}
          </button>
        </div>

        {benchmarkMeta && benchmarkMeta.psfReliability !== 'reliable' && (
          <div
            className={
              benchmarkMeta.psfReliability === 'unreliable' ? 'callout-danger' : 'callout-warn'
            }
            style={{ marginBottom: 12 }}
          >
            <AlertTriangle size={15} />
            <span>
              <strong>
                Benchmark PSF Model is {benchmarkMeta.psfReliability.toUpperCase()} (
                {(benchmarkMeta.capturedEnergyFraction * 100).toFixed(1)}% energy captured
                {!benchmarkMeta.nyquistSafe ? ', phase-sampling limit exceeded' : ''}):
              </strong>{' '}
              {benchmarkMeta.psfReliability === 'unreliable'
                ? 'Algorithm rankings below are NOT physically valid because substantial optical blur falls outside the 65×65 kernel or aliases the pupil grid.'
                : 'Quantitative comparisons below have reduced boundary accuracy.'}
            </span>
          </div>
        )}

        {benchmarkRows ? (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Type</th>
                  <th>PSNR (dB)</th>
                  <th>Retinal SSIM</th>
                  <th>CSF Fidelity</th>
                  <th>Edge Rec.</th>
                  <th>Contrast</th>
                  <th>Ringing</th>
                  <th>Clip %</th>
                  <th>Time (ms)</th>
                </tr>
              </thead>
              <tbody>
                {benchmarkRows.map((row) => (
                  <tr
                    key={row.algorithmId}
                    className={row.algorithmId === algorithmId ? 'row-active' : ''}
                  >
                    <td>
                      <strong>{row.shortName}</strong>
                      <div className="table-sub">{row.name}</div>
                    </td>
                    <td>
                      <span className={row.personalized ? 'tag tag-info' : 'tag tag-muted'}>
                        {row.personalized ? 'Personalized' : 'Baseline'}
                      </span>
                    </td>
                    <td className="mono">{row.metrics.psnrDb.toFixed(2)}</td>
                    <td className="mono">
                      <strong>{row.metrics.ssim.toFixed(4)}</strong>
                    </td>
                    <td className="mono">{row.metrics.csfFidelityScore.toFixed(4)}</td>
                    <td className="mono">{(row.metrics.edgeSharpnessRatio * 100).toFixed(1)}%</td>
                    <td className="mono">{(row.metrics.contrastRetentionRatio * 100).toFixed(1)}%</td>
                    <td className="mono">{(row.metrics.ringingOvershootIndex * 100).toFixed(2)}%</td>
                    <td className="mono">{(row.metrics.clippedDisplayedFraction * 100).toFixed(1)}%</td>
                    <td className="mono">{row.metrics.computeTimeMs.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="empty-state">
            Click <strong>Run All 9 Algorithms</strong> to benchmark CSF-ADMM, TV-ADMM (Montalto/HQS),
            Real-Time FIR, Wiener (Linear & Clipped), Ji Tone-Map, Unsharp Mask, High-Contrast, and
            Unmodified on your active optical profile.
          </p>
        )}
      </section>

      {/* Row 3: Parameter Mismatch Robustness Analyzer */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3>
              <ShieldAlert size={16} /> Robustness to Parameter Mismatch &amp; Viewing Shifts{' '}
              {effectiveHdrState && (
                <span className="badge badge-muted mono">{effectiveHdrState.shortLabel}</span>
              )}{' '}
              {sensitivityStale && <span className="badge badge-warn">Stale — re-run</span>}
            </h3>
            <p className="sub-caption">
              Fixes the displayed filter tuned to your configured eye, then perturbs the true eye
              state (head movement, prescription error, or ambient pupil change) to inspect real-world stability.
            </p>
          </div>
          <div className="btn-group">
            {(['defocusD', 'distanceCm', 'pupilMm'] as const).map((ax) => (
              <button
                key={ax}
                type="button"
                className={sensitivityAxis === ax && sensitivityPoints ? 'btn-primary btn-sm' : 'btn-secondary btn-sm'}
                disabled={isSweeping}
                onClick={() => onRunSensitivitySweep(ax)}
              >
                {ax === 'defocusD'
                  ? 'Defocus ±0.75 D'
                  : ax === 'distanceCm'
                    ? 'Distance ±15 cm'
                    : 'Pupil ±1.5 mm'}
              </button>
            ))}
          </div>
        </div>

        {isSweeping && <p className="status-computing">Running perturbation sweep…</p>}

        {sensitivityPoints && !isSweeping && (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>True-Eye Perturbation</th>
                  <th>PSF Model</th>
                  <th>Unmodified SSIM</th>
                  <th>Compensated SSIM</th>
                  <th>Δ SSIM</th>
                  <th>Comp. Edge Rec.</th>
                  <th>Ringing</th>
                </tr>
              </thead>
              <tbody>
                {sensitivityPoints.map((pt) => {
                  const dSsim = pt.compensatedSsim - pt.unmodifiedSsim;
                  return (
                    <tr key={pt.deltaLabel} className={pt.deltaValue === 0 ? 'row-active' : ''}>
                      <td className="mono">
                        <strong>{pt.deltaLabel}</strong> {pt.deltaValue === 0 ? '(Matched)' : ''}
                      </td>
                      <td className="mono">
                        <span
                          className={
                            pt.psfReliability === 'reliable'
                              ? 'badge badge-ok'
                              : pt.psfReliability === 'degraded'
                                ? 'badge badge-warn'
                                : 'badge badge-danger'
                          }
                        >
                          {pt.psfReliability} ({(pt.capturedEnergyFraction * 100).toFixed(0)}%)
                        </span>
                      </td>
                      <td className="mono">{pt.unmodifiedSsim.toFixed(4)}</td>
                      <td className="mono">{pt.compensatedSsim.toFixed(4)}</td>
                      <td className={`mono ${dSsim >= 0 ? 'delta-pos' : 'delta-neg'}`}>
                        {dSsim >= 0 ? '+' : ''}
                        {dSsim.toFixed(4)}
                      </td>
                      <td className="mono">{(pt.compensatedSharpness * 100).toFixed(1)}%</td>
                      <td className="mono">{(pt.ringingIndex * 100).toFixed(2)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
