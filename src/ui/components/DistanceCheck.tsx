import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  BlindSpotSummary,
  blindSpotOffsetPx,
  distanceFromBlindSpotOffset,
  PLAUSIBLE_DISTANCE_CM,
  summarizeBlindSpotTrials,
} from '../../optics/viewingDistance';

/**
 * Experimental blind-spot viewing-distance check (docs/COMPENSATION_EFFECTIVENESS.md §13).
 * Shown only with the `?distanceCheck=1` URL flag. No camera; nothing is stored or sent.
 */
export const DISTANCE_CHECK_TRIALS = 5;
/** Dot speed on screen (cm/s): slow enough that a 0.3 s reaction adds ≈0.4 cm (≈1.5 cm at 60 cm). */
const DOT_SPEED_CM_PER_S = 1.2;
const FIXATION_MARGIN_PX = 96;

export function isDistanceCheckEnabled(search: string = typeof window !== 'undefined' ? window.location.search : ''): boolean {
  return new URLSearchParams(search).get('distanceCheck') === '1';
}

interface DistanceCheckProps {
  /** Verified CSS px per inch of this display (card calibration). */
  displayPpi: number;
  onApply: (distanceCm: number) => void;
  onClose: () => void;
}

type Phase = 'intro' | 'running' | 'done';

export const DistanceCheck: React.FC<DistanceCheckProps> = ({ displayPpi, onApply, onClose }) => {
  const [phase, setPhase] = useState<Phase>('intro');
  const [trials, setTrials] = useState<number[]>([]);
  const [offsetPx, setOffsetPx] = useState(0);
  const offsetRef = useRef(0);
  const rafRef = useRef<number | null>(null);
  const dotClockRef = useRef<{ t0: number; pxPerSec: number } | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const [viewportW, setViewportW] = useState(() => window.innerWidth);

  const startOffset = blindSpotOffsetPx(PLAUSIBLE_DISTANCE_CM[0], displayPpi);
  const maxOffset = Math.max(startOffset + 1, viewportW - 2 * FIXATION_MARGIN_PX);
  const maxMeasurableCm = distanceFromBlindSpotOffset(maxOffset, displayPpi);
  const summary: BlindSpotSummary | null = phase === 'done' ? summarizeBlindSpotTrials(trials) : null;

  useEffect(() => {
    const onResize = () => setViewportW(window.innerWidth);
    window.addEventListener('resize', onResize);
    dialogRef.current?.focus();
    return () => window.removeEventListener('resize', onResize);
  }, []);

  const stopDot = () => {
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
  };

  const startTrial = useCallback(() => {
    stopDot();
    offsetRef.current = startOffset;
    setOffsetPx(startOffset);
    setPhase('running');
    const pxPerSec = (DOT_SPEED_CM_PER_S / 2.54) * displayPpi;
    const t0 = performance.now();
    // The dot's position is a function of elapsed time, not of how many frames were drawn, so a busy
    // main thread (dropped frames) cannot shift where a response is recorded.
    dotClockRef.current = { t0, pxPerSec };
    const step = (now: number) => {
      offsetRef.current = startOffset + (Math.max(0, now - t0) / 1000) * pxPerSec;
      if (offsetRef.current >= maxOffset) {
        // Reached the screen edge without a response: record a miss
        stopDot();
        setTrials((t) => {
          const next = [...t, NaN];
          if (next.length >= DISTANCE_CHECK_TRIALS) setPhase('done');
          return next;
        });
        return;
      }
      setOffsetPx(offsetRef.current);
      rafRef.current = requestAnimationFrame(step);
    };
    rafRef.current = requestAnimationFrame(step);
  }, [displayPpi, maxOffset, startOffset]);

  const recordGone = useCallback(() => {
    if (rafRef.current === null) return;
    stopDot();
    // Position at the moment of the response (not at the last drawn frame)
    const clock = dotClockRef.current;
    const offset = clock
      ? Math.min(maxOffset, startOffset + ((performance.now() - clock.t0) / 1000) * clock.pxPerSec)
      : offsetRef.current;
    offsetRef.current = offset;
    const d = distanceFromBlindSpotOffset(offset, displayPpi);
    setTrials((t) => {
      const next = [...t, d];
      if (next.length >= DISTANCE_CHECK_TRIALS) setPhase('done');
      return next;
    });
  }, [displayPpi, maxOffset, startOffset]);

  // Start the next trial automatically after a short pause
  useEffect(() => {
    if (phase !== 'running' || rafRef.current !== null || trials.length === 0) return;
    const t = window.setTimeout(startTrial, 700);
    return () => window.clearTimeout(t);
  }, [phase, trials.length, startTrial]);

  useEffect(() => stopDot, []);

  // Listen on the window: focus may sit anywhere (or on <body>) while the user keeps one eye closed
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        stopDot();
        onClose();
      } else if (phase === 'running' && (e.key === ' ' || e.key === 'Enter')) {
        e.preventDefault();
        recordGone();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [phase, recordGone, onClose]);

  const fixX = viewportW - FIXATION_MARGIN_PX;

  // Portal to <body>: an ancestor with a transform/backdrop-filter would otherwise trap position: fixed
  return createPortal(
    <div
      ref={dialogRef}
      className="distance-check"
      role="dialog"
      aria-modal="true"
      aria-labelledby="distance-check-title"
      tabIndex={-1}
    >
      <div className="distance-check-panel">
        <h2 id="distance-check-title">Measure your viewing distance</h2>
        {phase === 'intro' && (
          <>
            <p>
              Sit the way you usually read. <strong>Close or cover your right eye</strong> and keep looking at the
              <strong> + </strong> on the right with your left eye. A dot moves left; press <kbd>Space</kbd> or
              <strong> Gone</strong> the moment it disappears. {DISTANCE_CHECK_TRIALS} rounds, about a minute.
            </p>
            <p className="distance-check-note">
              Uses your screen-size calibration and the eye's natural blind spot (≈13.5° from where you look). Experimental;
              no camera, nothing is saved or sent. This window measures up to ≈{Math.floor(maxMeasurableCm)} cm.
            </p>
            <div className="distance-check-actions">
              <button type="button" className="btn-primary" onClick={startTrial}>
                Start
              </button>
              <button type="button" className="btn-secondary" onClick={onClose}>
                Cancel
              </button>
            </div>
          </>
        )}
        {phase === 'running' && (
          <>
            <p aria-live="polite">
              Round {Math.min(trials.length + 1, DISTANCE_CHECK_TRIALS)} of {DISTANCE_CHECK_TRIALS}: right eye closed, look at
              the +.
            </p>
            <div className="distance-check-actions">
              <button
                type="button"
                className="btn-primary distance-check-gone"
                // Space/Enter are handled once by the window listener; avoid a second activation here
                onKeyDown={(e) => {
                  if (e.key === ' ' || e.key === 'Enter') e.preventDefault();
                }}
                onClick={recordGone}
              >
                Gone
              </button>
              <button type="button" className="btn-secondary" onClick={onClose}>
                Cancel
              </button>
            </div>
          </>
        )}
        {phase === 'done' && summary && (
          <>
            {summary.accepted ? (
              <p aria-live="polite">
                Your eyes are about <strong className="tabular">{summary.distanceCm} cm</strong> from the screen (
                {summary.trialsUsed} consistent rounds).
              </p>
            ) : (
              <p aria-live="polite">
                The rounds did not agree well enough to set your distance
                {summary.reason === 'inconsistent' ? ` (spread ${(summary.relativeSpread * 100).toFixed(0)}%)` : ''}. Try again,
                keeping your head still and your right eye closed.
              </p>
            )}
            <div className="distance-check-actions">
              {summary.accepted && (
                <button type="button" className="btn-primary" onClick={() => onApply(Math.round(summary.distanceCm))}>
                  Use {Math.round(summary.distanceCm)} cm
                </button>
              )}
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  setTrials([]);
                  setPhase('intro');
                }}
              >
                Measure again
              </button>
              <button type="button" className="btn-secondary" onClick={onClose}>
                Close
              </button>
            </div>
          </>
        )}
      </div>
      {phase === 'running' && (
        <>
          <span className="distance-check-fixation" style={{ left: fixX }} aria-hidden="true">
            +
          </span>
          <span className="distance-check-dot" style={{ left: fixX - offsetPx }} aria-hidden="true" />
        </>
      )}
    </div>,
    document.body
  );
};
