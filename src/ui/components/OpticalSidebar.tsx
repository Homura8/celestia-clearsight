import React, { useState } from 'react';
import {
  AccommodationMode,
  analyzeBinocularMismatch,
  CLINICAL_PRESETS,
  CylinderNotation,
  DEFAULT_HOA,
  DisplayPolarity,
  OpticalConfig,
  PsfModelType,
  PsfResult,
  transposePrescription,
} from '../../optics';
import { AlgorithmId, AlgorithmParams, ALGORITHM_CATALOG } from '../../algorithms';
import { Eye, Sliders, Sparkles, AlertTriangle, RotateCcw } from 'lucide-react';

interface OpticalSidebarProps {
  uiMode: 'guided' | 'scientific';
  config: OpticalConfig;
  onChangeConfig: (next: OpticalConfig) => void;
  algorithmId: AlgorithmId;
  onChangeAlgorithm: (id: AlgorithmId) => void;
  algoParams: AlgorithmParams;
  onChangeAlgoParams: (next: AlgorithmParams) => void;
  psf: PsfResult | null;
  onResetLocal: () => void;
}

export const OpticalSidebar: React.FC<OpticalSidebarProps> = ({
  uiMode,
  config,
  onChangeConfig,
  algorithmId,
  onChangeAlgorithm,
  algoParams,
  onChangeAlgoParams,
  psf,
  onResetLocal,
}) => {
  const [cylNotation, setCylNotation] = useState<CylinderNotation>('minus');
  const [showBinocular, setShowBinocular] = useState(false);
  const [showHoa, setShowHoa] = useState(false);

  const displayedRx = transposePrescription(config.eye, cylNotation);

  const updateEye = (patch: Partial<OpticalConfig['eye']>) => {
    const merged = { ...displayedRx, ...patch };
    // Internally store in minus-cylinder convention for canonical clarity
    const canonical = transposePrescription(merged, 'minus');
    onChangeConfig({ ...config, eye: canonical });
  };

  const updateOtherEye = (patch: Partial<OpticalConfig['eye']>) => {
    const current = config.otherEye ?? { ...config.eye };
    onChangeConfig({ ...config, otherEye: { ...current, ...patch } });
  };

  const applyPreset = (presetId: string) => {
    const found = CLINICAL_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    onChangeConfig({
      ...config,
      ...found.configPatch,
      eye: { ...config.eye, ...(found.configPatch.eye ?? {}) },
      otherEye: found.configPatch.otherEye
        ? { ...found.configPatch.otherEye }
        : config.otherEye,
      hoa: found.configPatch.hoa ? { ...found.configPatch.hoa } : { ...DEFAULT_HOA },
    });
  };

  const binocular =
    config.otherEye ? analyzeBinocularMismatch(config, config.eye, config.otherEye) : null;

  const feasibilityBadgeClass = (regime?: string) => {
    if (regime === 'near-clear' || regime === 'favorable') return 'badge badge-ok';
    if (regime === 'challenging') return 'badge badge-warn';
    return 'badge badge-danger';
  };

  return (
    <aside className="sidebar" aria-label="Optical and algorithm controls">
      {/* Presets */}
      <section className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <Sparkles size={15} /> Refractive Condition Presets
          </span>
          <button
            type="button"
            className="btn-ghost btn-xs"
            onClick={onResetLocal}
            title="Reset local profile to defaults"
          >
            <RotateCcw size={12} /> Reset
          </button>
        </div>
        <div className="preset-grid">
          {CLINICAL_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className="preset-chip"
              onClick={() => applyPreset(preset.id)}
              title={preset.clinicalNote}
            >
              <span className="preset-cond">{preset.condition}</span>
              <span className="preset-name">{preset.name}</span>
            </button>
          ))}
        </div>
      </section>

      {/* Live Optical Feasibility Summary */}
      {psf && (
        <section className="panel panel-highlight">
          <div className="panel-header">
            <span className="panel-title">
              <Eye size={15} /> Effective Optical State
            </span>
            <span
              className={feasibilityBadgeClass(psf.feasibility.regime)}
              title={psf.feasibility.uncertaintyNote}
            >
              {psf.feasibility.regime.replace(/-/g, ' ')} (Index {psf.feasibility.score}/100*)
            </span>
          </div>
          <div className="stat-grid-2">
            <div className="mini-stat">
              <span className="mini-label">Residual Defocus M</span>
              <strong className="mono">
                {psf.residual.residualVectors.mD >= 0 ? '+' : ''}
                {psf.residual.residualVectors.mD.toFixed(2)} D
              </strong>
            </div>
            <div className="mini-stat">
              <span className="mini-label">Blur Strength B</span>
              <strong className="mono">{psf.residual.residualVectors.blurStrengthD.toFixed(2)} D</strong>
            </div>
            <div className="mini-stat">
              <span className="mini-label">Blur Circle</span>
              <strong className="mono">
                {psf.residual.geometricBlurDiameterArcmin.toFixed(1)}′ ({psf.residual.geometricBlurDiameterPx.toFixed(1)} px)
              </strong>
            </div>
            <div className="mini-stat">
              <span className="mini-label">1st OTF Near-Null</span>
              <strong className="mono">
                {psf.mtf.firstNearNullCpd
                  ? `${psf.mtf.firstNearNullCpd.toFixed(1)} cpd`
                  : psf.mtf.firstPhaseReversalCpd
                    ? `Phase>${psf.mtf.firstPhaseReversalCpd.toFixed(1)} cpd`
                    : 'None in band'}
              </strong>
            </div>
          </div>
          {psf.modelReliability !== 'reliable' && (
            <div className="inline-alert" style={{ marginBottom: 6 }}>
              <AlertTriangle size={14} />
              <span>
                <strong>Model reliability: {psf.modelReliability}.</strong>{' '}
                {psf.reliabilityNotes[0]}
              </span>
            </div>
          )}
          <p className="hint-text">{psf.feasibility.summary}</p>
          <p className="sub-caption" style={{ marginTop: 4 }}>
            *Heuristic model index only; Hofstetter accommodation (±1.5–2 D) and pupil size (±0.8 mm) vary widely across individuals.
          </p>
        </section>
      )}

      {/* Eye Prescription Controls */}
      <section className="panel">
        <div className="panel-header">
          <span className="panel-title">Eye Prescription (Primary Eye)</span>
          {uiMode === 'scientific' && (
            <div className="segmented-xs" role="group" aria-label="Cylinder notation">
              <button
                type="button"
                className={cylNotation === 'minus' ? 'active' : ''}
                onClick={() => setCylNotation('minus')}
              >
                −Cyl
              </button>
              <button
                type="button"
                className={cylNotation === 'plus' ? 'active' : ''}
                onClick={() => setCylNotation('plus')}
              >
                +Cyl
              </button>
            </div>
          )}
        </div>

        <label className="control-row">
          <div className="control-label">
            <span>Sphere (S)</span>
            <span className="mono">
              {displayedRx.sphereD >= 0 ? '+' : ''}
              {displayedRx.sphereD.toFixed(2)} D
            </span>
          </div>
          <input
            type="range"
            min={-6}
            max={5}
            step={0.25}
            value={displayedRx.sphereD}
            onChange={(e) => updateEye({ sphereD: parseFloat(e.target.value) })}
          />
          <span className="sub-caption">Negative = Myopia (nearsighted), Positive = Hyperopia (farsighted)</span>
        </label>

        <label className="control-row">
          <div className="control-label">
            <span>Cylinder (Astigmatism C)</span>
            <span className="mono">
              {displayedRx.cylinderD >= 0 ? '+' : ''}
              {displayedRx.cylinderD.toFixed(2)} D
            </span>
          </div>
          <input
            type="range"
            min={cylNotation === 'minus' ? -4 : 0}
            max={cylNotation === 'minus' ? 0 : 4}
            step={0.25}
            value={displayedRx.cylinderD}
            onChange={(e) => updateEye({ cylinderD: parseFloat(e.target.value) })}
          />
        </label>

        {Math.abs(displayedRx.cylinderD) > 0.01 && (
          <label className="control-row">
            <div className="control-label">
              <span>Astigmatism Axis (α)</span>
              <span className="mono">{Math.round(displayedRx.axisDeg)}°</span>
            </div>
            <input
              type="range"
              min={0}
              max={175}
              step={5}
              value={displayedRx.axisDeg}
              onChange={(e) => updateEye({ axisDeg: parseFloat(e.target.value) })}
            />
          </label>
        )}

        <label className="control-row">
          <div className="control-label">
            <span>Observer Age (Accommodation / Presbyopia)</span>
            <span className="mono">
              {config.ageYears} yrs ({psf ? psf.residual.maxAccommodationD.toFixed(1) : '—'} D amp.)
            </span>
          </div>
          <input
            type="range"
            min={18}
            max={75}
            step={1}
            value={config.ageYears}
            onChange={(e) =>
              onChangeConfig({
                ...config,
                ageYears: parseInt(e.target.value, 10),
                useManualAccommodationMax: false,
              })
            }
          />
        </label>

        {uiMode === 'scientific' && (
          <>
            <label className="control-row">
              <div className="control-label">
                <span>Accommodation Model</span>
              </div>
              <select
                value={config.accommodationMode}
                onChange={(e) =>
                  onChangeConfig({
                    ...config,
                    accommodationMode: e.target.value as AccommodationMode,
                  })
                }
              >
                <option value="optimal">Optimal (Circle of Least Confusion)</option>
                <option value="comfortable">Sustained Comfort (55% Amplitude / Lag)</option>
                <option value="vertical-focus">Astigmatic Vertical-Stroke Focus</option>
                <option value="relaxed">Relaxed (A = 0 D)</option>
                <option value="manual">Manual Accommodation</option>
              </select>
            </label>

            {config.accommodationMode === 'manual' && (
              <label className="control-row">
                <div className="control-label">
                  <span>Manual Accommodation (A)</span>
                  <span className="mono">{config.manualAccommodationD.toFixed(2)} D</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(1, psf?.residual.maxAccommodationD ?? 6)}
                  step={0.25}
                  value={config.manualAccommodationD}
                  onChange={(e) =>
                    onChangeConfig({ ...config, manualAccommodationD: parseFloat(e.target.value) })
                  }
                />
              </label>
            )}

            <label className="control-row">
              <div className="control-label">
                <span>Vertex Distance (Spectacle → Cornea)</span>
                <span className="mono">{config.eye.vertexDistanceMm} mm</span>
              </div>
              <input
                type="range"
                min={0}
                max={16}
                step={1}
                value={config.eye.vertexDistanceMm}
                onChange={(e) => updateEye({ vertexDistanceMm: parseFloat(e.target.value) })}
              />
              <span className="sub-caption">12 mm spectacles • 0 mm contact lens / corneal plane</span>
            </label>

            {/* Binocular Companion Eye */}
            <div className="collapsible-block">
              <button
                type="button"
                className="collapsible-toggle"
                onClick={() => setShowBinocular((v) => !v)}
              >
                <span>Fellow Eye (Binocular Mismatch)</span>
                <span className="mono">
                  {binocular ? `Δ=${binocular.vectorDifferenceD.toFixed(2)} D` : 'Off'}
                </span>
              </button>
              {showBinocular && (
                <div className="collapsible-body">
                  <label className="control-row">
                    <div className="control-label">
                      <span>Fellow Eye Sphere</span>
                      <span className="mono">
                        {(config.otherEye?.sphereD ?? config.eye.sphereD).toFixed(2)} D
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-6}
                      max={5}
                      step={0.25}
                      value={config.otherEye?.sphereD ?? config.eye.sphereD}
                      onChange={(e) => updateOtherEye({ sphereD: parseFloat(e.target.value) })}
                    />
                  </label>
                  <label className="control-row">
                    <div className="control-label">
                      <span>Fellow Eye Cylinder</span>
                      <span className="mono">
                        {(config.otherEye?.cylinderD ?? config.eye.cylinderD).toFixed(2)} D
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-4}
                      max={0}
                      step={0.25}
                      value={config.otherEye?.cylinderD ?? config.eye.cylinderD}
                      onChange={(e) => updateOtherEye({ cylinderD: parseFloat(e.target.value) })}
                    />
                  </label>
                  {binocular && binocular.severity !== 'matched' && (
                    <div className="inline-alert">
                      <AlertTriangle size={14} />
                      <span>{binocular.advisory}</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </section>

      {/* Viewing Geometry & Display Physics */}
      <section className="panel">
        <div className="panel-header">
          <span className="panel-title">Viewing & Display Geometry</span>
        </div>

        <label className="control-row">
          <div className="control-label">
            <span>Viewing Distance</span>
            <span className="mono">{config.viewingDistanceCm} cm</span>
          </div>
          <input
            type="range"
            min={25}
            max={120}
            step={5}
            value={config.viewingDistanceCm}
            onChange={(e) =>
              onChangeConfig({ ...config, viewingDistanceCm: parseInt(e.target.value, 10) })
            }
          />
          <span className="sub-caption">Phone ~35–45 cm • Laptop ~55–70 cm • Monitor ~70–90 cm</span>
        </label>

        <label className="control-row">
          <div className="control-label">
            <span>Display Polarity</span>
            <div className="segmented-xs">
              <button
                type="button"
                className={config.polarity === 'positive' ? 'active' : ''}
                onClick={() => onChangeConfig({ ...config, polarity: 'positive' as DisplayPolarity })}
              >
                Light (Pos)
              </button>
              <button
                type="button"
                className={config.polarity === 'negative' ? 'active' : ''}
                onClick={() => onChangeConfig({ ...config, polarity: 'negative' as DisplayPolarity })}
              >
                Dark (Neg)
              </button>
            </div>
          </div>
          <span className="sub-caption">
            Positive polarity constricts pupil & increases optical depth of field.
          </span>
        </label>

        <label className="control-row">
          <div className="control-label">
            <span>Pupil Diameter</span>
            <span className="mono">
              {psf ? psf.effectivePupilMm.toFixed(1) : config.pupilDiameterMm.toFixed(1)} mm
              {config.autoPupilFromLuminance ? ' (auto)' : ''}
            </span>
          </div>
          <input
            type="range"
            min={2.0}
            max={7.5}
            step={0.1}
            disabled={config.autoPupilFromLuminance}
            value={config.pupilDiameterMm}
            onChange={(e) =>
              onChangeConfig({ ...config, pupilDiameterMm: parseFloat(e.target.value) })
            }
          />
          <label className="checkbox-inline">
            <input
              type="checkbox"
              checked={config.autoPupilFromLuminance}
              onChange={(e) =>
                onChangeConfig({ ...config, autoPupilFromLuminance: e.target.checked })
              }
            />
            <span>Link pupil to luminance & polarity (Watson–Yellott)</span>
          </label>
        </label>

        {uiMode === 'scientific' && (
          <>
            <label className="control-row">
              <div className="control-label">
                <span>Calibrated Display Density</span>
                <span className="mono">
                  {config.displayPpi} PPI ({psf ? psf.residual.pixelsPerDegree.toFixed(1) : '—'} PPD)
                </span>
              </div>
              <input
                type="range"
                min={72}
                max={260}
                step={2}
                value={config.displayPpi}
                onChange={(e) =>
                  onChangeConfig({ ...config, displayPpi: parseInt(e.target.value, 10) })
                }
              />
            </label>

            <label className="control-row">
              <div className="control-label">
                <span>PSF Optical Model</span>
              </div>
              <select
                value={config.psfModel}
                onChange={(e) =>
                  onChangeConfig({ ...config, psfModel: e.target.value as PsfModelType })
                }
              >
                <option value="wave-polychromatic">Wave Optics + Polychromatic LCA (Recommended)</option>
                <option value="wave-monochromatic">Wave Optics Monochromatic (555 nm)</option>
                <option value="geometric-pillbox">Geometric Optics Pillbox/Ellipse (No Diffraction)</option>
                <option value="gaussian-approx">Gaussian Approximation (Educational Baseline)</option>
              </select>
            </label>

            <label className="checkbox-inline">
              <input
                type="checkbox"
                checked={config.enableStilesCrawford}
                onChange={(e) =>
                  onChangeConfig({ ...config, enableStilesCrawford: e.target.checked })
                }
              />
              <span>Stiles–Crawford cone apodization (β = 0.05 mm⁻²)</span>
            </label>

            {/* Higher-Order Aberrations */}
            <div className="collapsible-block">
              <button
                type="button"
                className="collapsible-toggle"
                onClick={() => setShowHoa((v) => !v)}
              >
                <span>Higher-Order Aberrations (Zernike HOA)</span>
                <span className="mono">Z₃ / Z₄</span>
              </button>
              {showHoa && (
                <div className="collapsible-body">
                  <label className="control-row">
                    <div className="control-label">
                      <span>Spherical Aberration Z(4,0)</span>
                      <span className="mono">{config.hoa.c40.toFixed(2)} µm</span>
                    </div>
                    <input
                      type="range"
                      min={-0.3}
                      max={0.4}
                      step={0.02}
                      value={config.hoa.c40}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          hoa: { ...config.hoa, c40: parseFloat(e.target.value) },
                        })
                      }
                    />
                  </label>
                  <label className="control-row">
                    <div className="control-label">
                      <span>Vertical Coma Z(3,-1)</span>
                      <span className="mono">{config.hoa.c3m1.toFixed(2)} µm</span>
                    </div>
                    <input
                      type="range"
                      min={-0.3}
                      max={0.3}
                      step={0.02}
                      value={config.hoa.c3m1}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          hoa: { ...config.hoa, c3m1: parseFloat(e.target.value) },
                        })
                      }
                    />
                  </label>
                  <label className="control-row">
                    <div className="control-label">
                      <span>Oblique Trefoil Z(3,-3)</span>
                      <span className="mono">{config.hoa.c3m3.toFixed(2)} µm</span>
                    </div>
                    <input
                      type="range"
                      min={-0.3}
                      max={0.3}
                      step={0.02}
                      value={config.hoa.c3m3}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          hoa: { ...config.hoa, c3m3: parseFloat(e.target.value) },
                        })
                      }
                    />
                  </label>
                </div>
              )}
            </div>
          </>
        )}
      </section>

      {/* Algorithm Controls */}
      <section className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <Sliders size={15} /> Compensation Method
          </span>
        </div>

        <label className="control-row">
          <select
            value={algorithmId}
            onChange={(e) => onChangeAlgorithm(e.target.value as AlgorithmId)}
          >
            {ALGORITHM_CATALOG.map((alg) => (
              <option key={alg.id} value={alg.id}>
                {alg.name}
              </option>
            ))}
          </select>
          <span className="sub-caption">
            {ALGORITHM_CATALOG.find((a) => a.id === algorithmId)?.description}
          </span>
        </label>

        <label className="control-row">
          <div className="control-label">
            <span>Compensation Strength</span>
            <span className="mono">{Math.round(algoParams.strength * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={1.0}
            step={0.05}
            value={algoParams.strength}
            onChange={(e) =>
              onChangeAlgoParams({ ...algoParams, strength: parseFloat(e.target.value) })
            }
          />
          <span className="sub-caption">0% = exact unmodified identity pass-through.</span>
        </label>

        <label className="control-row">
          <div className="control-label">
            <span>Display Headroom Budget</span>
            <span className="mono">{Math.round(algoParams.contrastHeadroom * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={0.25}
            step={0.01}
            value={algoParams.contrastHeadroom}
            onChange={(e) =>
              onChangeAlgoParams({ ...algoParams, contrastHeadroom: parseFloat(e.target.value) })
            }
          />
          <span className="sub-caption">
            Reserves slight linear brightness room so sharp dark/bright counter-edges stay inside [0, 1].
          </span>
        </label>

        {uiMode === 'scientific' && (
          <>
            <label className="control-row">
              <div className="control-label">
                <span>TV Ringing Suppression (λ_TV)</span>
                <span className="mono">{algoParams.tvWeight.toFixed(4)}</span>
              </div>
              <input
                type="range"
                min={0.001}
                max={0.03}
                step={0.001}
                value={algoParams.tvWeight}
                onChange={(e) =>
                  onChangeAlgoParams({ ...algoParams, tvWeight: parseFloat(e.target.value) })
                }
              />
            </label>

            <label className="control-row">
              <div className="control-label">
                <span>ADMM Iterations</span>
                <span className="mono">{algoParams.admmIterations}</span>
              </div>
              <input
                type="range"
                min={4}
                max={24}
                step={2}
                value={algoParams.admmIterations}
                onChange={(e) =>
                  onChangeAlgoParams({ ...algoParams, admmIterations: parseInt(e.target.value, 10) })
                }
              />
            </label>

            {algorithmId === 'ji-tonemap' && (
              <label className="control-row">
                <div className="control-label">
                  <span>Ji Contrast ↔ Ringing Balance (β)</span>
                  <span className="mono">{algoParams.jiBalance.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={algoParams.jiBalance}
                  onChange={(e) =>
                    onChangeAlgoParams({ ...algoParams, jiBalance: parseFloat(e.target.value) })
                  }
                />
              </label>
            )}
          </>
        )}
      </section>
    </aside>
  );
};
