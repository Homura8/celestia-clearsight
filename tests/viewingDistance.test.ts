import { describe, expect, it } from 'vitest';
import {
  BLIND_SPOT_ENTRY_DEG,
  blindSpotOffsetPx,
  distanceFromBlindSpotOffset,
  summarizeBlindSpotTrials,
  vergenceErrorD,
} from '../src/optics/viewingDistance';
import { isDistanceCheckEnabled } from '../src/ui/components/DistanceCheck';

describe('Blind-spot viewing-distance estimate (virtual chinrest)', () => {
  it('converts the blind-spot entry offset to distance with d = s / tan(13.5°) on the calibrated scale', () => {
    expect(BLIND_SPOT_ENTRY_DEG).toBe(13.5);
    // 60 cm · tan(13.5°) = 14.405 cm = 623.8 CSS px at 110 ppi
    const px = blindSpotOffsetPx(60, 110);
    expect(px).toBeCloseTo((60 * Math.tan((13.5 * Math.PI) / 180) * 110) / 2.54, 9);
    expect(px).toBeCloseTo(623.8, 1);
    for (const d of [25, 45, 60, 90]) {
      for (const ppi of [96, 110, 220]) {
        expect(distanceFromBlindSpotOffset(blindSpotOffsetPx(d, ppi), ppi)).toBeCloseTo(d, 9);
      }
    }
    expect(Number.isNaN(distanceFromBlindSpotOffset(0, 110))).toBe(true);
    expect(Number.isNaN(distanceFromBlindSpotOffset(100, 0))).toBe(true);
  });

  it('accepts only consistent, plausible trials and reports the median', () => {
    const ok = summarizeBlindSpotTrials([58, 61, 60, 59.2, 62]);
    expect(ok.accepted).toBe(true);
    expect(ok.distanceCm).toBe(60);
    expect(ok.trialsUsed).toBe(5);
    // One missed trial (NaN) and one implausible outlier are dropped; the rest still agree
    const withMiss = summarizeBlindSpotTrials([NaN, 61, 60, 5, 59]);
    expect(withMiss.accepted).toBe(true);
    expect(withMiss.trialsUsed).toBe(3);
    expect(withMiss.distanceCm).toBe(60);
    // Inconsistent rounds are rejected rather than averaged into a wrong setting
    const bad = summarizeBlindSpotTrials([45, 60, 75, 52, 68]);
    expect(bad.accepted).toBe(false);
    expect(bad.reason).toBe('inconsistent');
    expect(Number.isNaN(bad.distanceCm)).toBe(true);
    expect(summarizeBlindSpotTrials([60, NaN, NaN, NaN, NaN]).reason).toBe('too-few-trials');
    expect(summarizeBlindSpotTrials([300, 400, 10, 60, 61]).reason).toBe('implausible');
  });

  it('expresses a distance-setting error as the defocus error the filter sees', () => {
    expect(vergenceErrorD(60, 50)).toBeCloseTo(1 / 0.5 - 1 / 0.6, 12);
    expect(vergenceErrorD(45, 45)).toBe(0);
    expect(vergenceErrorD(45, 50)).toBeLessThan(0);
  });

  it('is shown only behind the ?distanceCheck=1 flag', () => {
    expect(isDistanceCheckEnabled('?distanceCheck=1')).toBe(true);
    expect(isDistanceCheckEnabled('?distanceCheck=0')).toBe(false);
    expect(isDistanceCheckEnabled('')).toBe(false);
  });
});
