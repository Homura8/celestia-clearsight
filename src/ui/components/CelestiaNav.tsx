import React, { useEffect, useRef, useState } from 'react';
import { PhysicalCalibrationStatus } from '../../optics';
import {
  AppearanceState,
  SkyPhaseChoice,
  ThemeChoice,
} from '../../theme/appearance';

export type PrimaryRoute = 'home' | 'tune' | 'read' | 'lab';

interface CelestiaNavProps {
  activeRoute: PrimaryRoute;
  onNavigate: (route: PrimaryRoute) => void;
  appearance: AppearanceState;
  onUpdateAppearance: (patch: Partial<AppearanceState>) => void;
  calibrationStatus: PhysicalCalibrationStatus;
}

export const CelestiaNav: React.FC<CelestiaNavProps> = ({
  activeRoute,
  onNavigate,
  appearance,
  onUpdateAppearance,
  calibrationStatus,
}) => {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!popoverOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setPopoverOpen(false);
        triggerRef.current?.focus();
      }
    };
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node;
      if (
        popoverRef.current &&
        !popoverRef.current.contains(target) &&
        triggerRef.current &&
        !triggerRef.current.contains(target)
      ) {
        setPopoverOpen(false);
      }
    };
    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('pointerdown', onPointerDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('pointerdown', onPointerDown);
    };
  }, [popoverOpen]);

  const setThemeChoice = (themeChoice: ThemeChoice) => {
    const prefersDark =
      typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const resolvedTheme =
      themeChoice === 'dark' || (themeChoice === 'auto' && prefersDark) ? 'dark' : 'light';
    onUpdateAppearance({ themeChoice, resolvedTheme });
  };

  const setSkyChoice = (skyChoice: SkyPhaseChoice) => {
    onUpdateAppearance({ skyChoice });
  };

  const navItems: Array<{ id: PrimaryRoute; label: string }> = [
    { id: 'home', label: 'experience' },
    { id: 'tune', label: 'tune' },
    { id: 'read', label: 'read test' },
    { id: 'lab', label: 'optical lab' },
  ];

  const triggerIcon = appearance.highContrast
    ? '◐'
    : appearance.resolvedTheme === 'dark'
      ? '☾'
      : '☀';
  const triggerLabel = appearance.highContrast
    ? 'contrast'
    : appearance.skyChoice === 'auto'
      ? appearance.resolvedSky
      : appearance.skyChoice;

  return (
    <header className="nav-shell">
      <nav className="site-nav silk-glass" aria-label="Primary navigation">
        <button
          type="button"
          className="nav-brand"
          onClick={() => onNavigate('home')}
          aria-label="Celestia ClearSight home"
        >
          <span className="brand-star" aria-hidden="true">
            ✦
          </span>
          <span className="brand-wordmark">
            celestia clearsight<span className="brand-dot">.</span>
          </span>
        </button>

        <div className="nav-links" role="tablist" aria-label="Workspace sections">
          {navItems.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={activeRoute === item.id}
              aria-current={activeRoute === item.id ? 'page' : undefined}
              className={`nav-link-pill ${activeRoute === item.id ? 'active' : ''}`}
              onClick={() => onNavigate(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="nav-actions">
          <button
            type="button"
            className={`scale-status-pill ${calibrationStatus.isValidPhysicalScale ? 'is-valid' : 'is-warn'}`}
            onClick={() => onNavigate('tune')}
            title={calibrationStatus.detail}
            aria-label={`Physical scale status: ${calibrationStatus.shortLabel}. Open screen calibration.`}
          >
            <span className="scale-dot" aria-hidden="true" />
            <span className="scale-label">{calibrationStatus.shortLabel}</span>
          </button>

          <div className="sky-menu-wrap">
            <button
              ref={triggerRef}
              type="button"
              className="sky-trigger"
              aria-haspopup="dialog"
              aria-expanded={popoverOpen}
              aria-controls="skyPopover"
              aria-label="Open appearance and accessibility settings"
              onClick={() => setPopoverOpen((v) => !v)}
            >
              <span className="sky-trigger-icon" aria-hidden="true">
                {triggerIcon}
              </span>
              <span className="sky-trigger-label">{triggerLabel}</span>
            </button>

            {popoverOpen && (
              <div
                ref={popoverRef}
                id="skyPopover"
                className="sky-popover silk-glass"
                role="dialog"
                aria-label="Appearance and reading comfort settings"
              >
                <div className="popover-head">
                  <span className="popover-title">sky &amp; comfort</span>
                  <button
                    type="button"
                    className="popover-close"
                    aria-label="Close appearance settings"
                    onClick={() => setPopoverOpen(false)}
                  >
                    ×
                  </button>
                </div>

                <div className="popover-group" role="group" aria-label="Appearance mode">
                  {(['auto', 'light', 'dark'] as const).map((choice) => (
                    <button
                      key={choice}
                      type="button"
                      className="pop-choice"
                      data-theme-choice={choice}
                      aria-pressed={appearance.themeChoice === choice}
                      onClick={() => setThemeChoice(choice)}
                    >
                      {choice === 'light' ? '☀ light' : choice === 'dark' ? '☾ dark' : 'auto'}
                    </button>
                  ))}
                </div>

                <div className="popover-swatches" role="group" aria-label="Sky palette">
                  <button
                    type="button"
                    className="sky-choice"
                    data-sky="auto"
                    aria-pressed={appearance.skyChoice === 'auto'}
                    onClick={() => setSkyChoice('auto')}
                  >
                    <span className="swatch-auto" aria-hidden="true">
                      ↻
                    </span>
                    <span>auto ({appearance.resolvedSky})</span>
                  </button>
                  {(['dawn', 'day', 'dusk', 'night'] as const).map((phase) => (
                    <button
                      key={phase}
                      type="button"
                      className="sky-choice"
                      data-sky={phase}
                      aria-pressed={appearance.skyChoice === phase}
                      onClick={() => setSkyChoice(phase)}
                    >
                      <span className={`swatch swatch-${phase}`} aria-hidden="true" />
                      <span>{phase}</span>
                    </button>
                  ))}
                </div>

                <div className="popover-a11y" role="group" aria-label="Visual accessibility controls">
                  <button
                    type="button"
                    className="pop-choice pop-wide"
                    data-contrast-toggle="true"
                    aria-pressed={appearance.highContrast}
                    onClick={() =>
                      onUpdateAppearance({ highContrast: !appearance.highContrast })
                    }
                  >
                    ◐ high contrast {appearance.highContrast ? 'on' : 'off'}
                  </button>
                  <button
                    type="button"
                    className="pop-choice pop-wide"
                    data-motion-toggle="true"
                    aria-pressed={appearance.motionPaused}
                    onClick={() =>
                      onUpdateAppearance({ motionPaused: !appearance.motionPaused })
                    }
                  >
                    {appearance.motionPaused ? 'resume motion' : 'pause motion'}
                  </button>
                </div>

                <div className="popover-foot">
                  <span className="popover-status">
                    {appearance.highContrast
                      ? 'high-contrast ink & solid cards'
                      : `following ${appearance.skyChoice === 'auto' ? 'local time' : appearance.skyChoice}`}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      </nav>
    </header>
  );
};
