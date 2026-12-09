/**
 * Celestia Design Language v4.0 — Atmosphere, Appearance & Accessibility Manager
 *
 * Manages Light/Dark/Auto theme, time-of-day sky phases (dawn, day, dusk, night),
 * hemisphere season accents, ClearSight High-Contrast reading mode, and calm motion pause.
 * Strictly scopes `@property` root transitions to `:root.sky-transitioning` during explicit
 * user changes so Safari/ProMotion never re-evaluates 17 transitions on scroll or click.
 */

export type ThemeChoice = 'auto' | 'light' | 'dark';
export type SkyPhaseChoice = 'auto' | 'dawn' | 'day' | 'dusk' | 'night';
export type ResolvedSkyPhase = 'dawn' | 'day' | 'dusk' | 'night';

export interface AppearanceState {
  themeChoice: ThemeChoice;
  resolvedTheme: 'light' | 'dark';
  skyChoice: SkyPhaseChoice;
  resolvedSky: ResolvedSkyPhase;
  highContrast: boolean;
  motionPaused: boolean;
}

const THEME_KEY = 'celestia-theme-mode';
const SKY_KEY = 'celestia-sky-phase';
const CONTRAST_KEY = 'celestia-clearsight-contrast';
const MOTION_KEY = 'celestia-motion-paused';

interface SkyPalette {
  bg1: string;
  bg2: string;
  bg3: string;
  accent: string;
  accentStrong: string;
  skyTint: string;
}

const SKY_PALETTES: Record<'light' | 'dark', Record<ResolvedSkyPhase, SkyPalette>> = {
  light: {
    dawn: {
      bg1: '#faf0e5',
      bg2: '#f4e8ed',
      bg3: '#ebe7f4',
      accent: '#7a4d60',
      accentStrong: '#523041',
      skyTint: '#d8b7ca',
    },
    day: {
      bg1: '#f9eee8',
      bg2: '#f3eff7',
      bg3: '#e9eef8',
      accent: '#6b5682',
      accentStrong: '#473659',
      skyTint: '#c6b4e0',
    },
    dusk: {
      bg1: '#f6e8df',
      bg2: '#f0e1eb',
      bg3: '#e5dff3',
      accent: '#6e4b7d',
      accentStrong: '#4a3057',
      skyTint: '#cbb2dc',
    },
    night: {
      bg1: '#eef0f7',
      bg2: '#eeebf5',
      bg3: '#e5eaf6',
      accent: '#57537a',
      accentStrong: '#383457',
      skyTint: '#b8bce0',
    },
  },
  dark: {
    dawn: {
      bg1: '#2c2140',
      bg2: '#33243b',
      bg3: '#241c3a',
      accent: '#e4bfd0',
      accentStrong: '#f3dce7',
      skyTint: '#b492b8',
    },
    day: {
      bg1: '#252132',
      bg2: '#211e30',
      bg3: '#20273a',
      accent: '#cdb8e8',
      accentStrong: '#e6d6f5',
      skyTint: '#9f94ca',
    },
    dusk: {
      bg1: '#352234',
      bg2: '#3b2439',
      bg3: '#241f3f',
      accent: '#dbbce9',
      accentStrong: '#eedcf7',
      skyTint: '#ae90c9',
    },
    night: {
      bg1: '#1c1330',
      bg2: '#201a38',
      bg3: '#141225',
      accent: '#c2c2eb',
      accentStrong: '#dfe0f7',
      skyTint: '#8e90c8',
    },
  },
};

function getSeasonOrbGold(theme: 'light' | 'dark'): string {
  const m = new Date().getMonth(); // 0-11
  const season =
    m >= 2 && m <= 4 ? 'spring' : m >= 5 && m <= 7 ? 'summer' : m >= 8 && m <= 10 ? 'autumn' : 'winter';
  const map = {
    light: { spring: '#e8c6df', summer: '#edd3c2', autumn: '#d7b6d8', winter: '#c6d0eb' },
    dark: { spring: '#684b64', summer: '#684e56', autumn: '#5d4566', winter: '#414a69' },
  };
  return map[theme][season];
}

export function resolveLocalSkyPhase(hour: number = new Date().getHours()): ResolvedSkyPhase {
  if (hour >= 5 && hour < 8) return 'dawn';
  if (hour >= 8 && hour < 17) return 'day';
  if (hour >= 17 && hour < 20) return 'dusk';
  return 'night';
}

export function loadInitialAppearance(): AppearanceState {
  let themeChoice: ThemeChoice = 'auto';
  let skyChoice: SkyPhaseChoice = 'auto';
  let highContrast = false;
  let motionPaused = false;

  try {
    const t = localStorage.getItem(THEME_KEY);
    if (t === 'light' || t === 'dark' || t === 'auto') themeChoice = t;
    const s = localStorage.getItem(SKY_KEY);
    if (s === 'auto' || s === 'dawn' || s === 'day' || s === 'dusk' || s === 'night') skyChoice = s;
    highContrast = localStorage.getItem(CONTRAST_KEY) === 'high';
    const m = localStorage.getItem(MOTION_KEY);
    if (m === 'true') motionPaused = true;
    else if (m === null && typeof window !== 'undefined') {
      motionPaused = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }
  } catch {
    // Ignore storage restrictions
  }

  const prefersDark =
    typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches;
  const resolvedTheme: 'light' | 'dark' =
    themeChoice === 'dark' || (themeChoice === 'auto' && prefersDark) ? 'dark' : 'light';
  const resolvedSky: ResolvedSkyPhase =
    skyChoice === 'auto' ? resolveLocalSkyPhase() : skyChoice;

  return {
    themeChoice,
    resolvedTheme,
    skyChoice,
    resolvedSky,
    highContrast,
    motionPaused,
  };
}

let transitionTimer: number | null = null;

export function applyAppearanceToDocument(
  state: AppearanceState,
  animate: boolean = false
): void {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;

  if (animate && !state.motionPaused) {
    root.classList.add('sky-transitioning');
    if (transitionTimer !== null) window.clearTimeout(transitionTimer);
    transitionTimer = window.setTimeout(() => {
      root.classList.remove('sky-transitioning');
      transitionTimer = null;
    }, 950);
  }

  root.dataset.theme = state.resolvedTheme;
  root.dataset.sky = state.resolvedSky;
  if (state.highContrast) {
    root.dataset.contrast = 'high';
  } else {
    delete root.dataset.contrast;
  }

  root.classList.toggle('motion-paused', state.motionPaused);
  root.classList.toggle('motion-enabled', !state.motionPaused);

  const pal = SKY_PALETTES[state.resolvedTheme][state.resolvedSky];
  root.style.setProperty('--bg-1', pal.bg1);
  root.style.setProperty('--bg-2', pal.bg2);
  root.style.setProperty('--bg-3', pal.bg3);
  root.style.setProperty('--accent', pal.accent);
  root.style.setProperty('--accent-strong', pal.accentStrong);
  root.style.setProperty('--sky-tint', pal.skyTint);
  root.style.setProperty('--orb-gold', getSeasonOrbGold(state.resolvedTheme));

  const meta = document.getElementById('themeColor');
  if (meta) meta.setAttribute('content', pal.bg2);

  try {
    localStorage.setItem(THEME_KEY, state.themeChoice);
    localStorage.setItem(SKY_KEY, state.skyChoice);
    localStorage.setItem(CONTRAST_KEY, state.highContrast ? 'high' : 'standard');
    localStorage.setItem(MOTION_KEY, String(state.motionPaused));
  } catch {
    // Ignore storage errors
  }
}
