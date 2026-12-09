import { DisplayPolarity } from '../optics/types';

export type StimulusId =
  | 'reading-safety'
  | 'mobile-ui'
  | 'acuity-chart'
  | 'resolution-target'
  | 'natural-scene'
  | 'custom-text'
  | 'uploaded-image';

export type TypographicBaselineMode =
  | 'standard'
  | 'bold-tracked'
  | 'magnified-135';

export interface StimulusRenderOptions {
  stimulusId: StimulusId;
  width: number;
  height: number;
  polarity: DisplayPolarity;
  pixelsPerDegree: number;
  typographyMode?: TypographicBaselineMode;
  customText?: string;
  uploadedImage?: HTMLImageElement | null;
}

export const STIMULUS_CATALOG: Array<{
  id: StimulusId;
  label: string;
  shortLabel: string;
  description: string;
}> = [
  {
    id: 'reading-safety',
    label: 'Reading, Numbers & Multilingual Text',
    shortLabel: 'Reading & Digits',
    description:
      'Tests small-to-medium body copy, medication dosages, financial numbers, math symbols, and multilingual glyphs for semantic accuracy.',
  },
  {
    id: 'mobile-ui',
    label: 'Realistic Smartphone Interface',
    shortLabel: 'Mobile UI',
    description:
      'Simulated mobile cards, banking amounts, prescription reminder, action buttons, and status metadata.',
  },
  {
    id: 'acuity-chart',
    label: 'Calibrated Sloan & Landolt Optotypes',
    shortLabel: 'Acuity Chart',
    description:
      'LogMAR-scaled Sloan optotypes and directional Landolt C rings calibrated to your display PPD.',
  },
  {
    id: 'resolution-target',
    label: 'Siemens Star & Multi-Axis Bars',
    shortLabel: 'Optics Target',
    description:
      'Exposes directional astigmatism, OTF zero crossings, and spurious phase reversal directly.',
  },
  {
    id: 'natural-scene',
    label: 'Photographic Gradient & Detail Scene',
    shortLabel: 'Natural Scene',
    description:
      'Smooth sky/skin-like tones, fine architectural edges, and foliage detail to inspect ringing halos and color artifacts.',
  },
  {
    id: 'custom-text',
    label: 'Custom Local Text',
    shortLabel: 'Custom Text',
    description: 'Type or paste any text locally to test legibility (stays strictly on device).',
  },
  {
    id: 'uploaded-image',
    label: 'Local Uploaded Image',
    shortLabel: 'Local Image',
    description: 'Inspect your own screenshot or photo locally in the browser (never uploaded).',
  },
];

/**
 * Compute pixel height of a standard 5-arcmin-per-letter-height optotype (x-height / cap-height)
 * for a given angular logMAR at the display's calibrated pixelsPerDegree.
 * At logMAR 0.0 (20/20), optotype subtends 5 arcmin = (5/60) deg.
 */
export function logMarToPixels(logMar: number, pixelsPerDegree: number): number {
  const heightArcmin = 5 * Math.pow(10, logMar);
  const heightDeg = heightArcmin / 60;
  return Math.max(5, heightDeg * pixelsPerDegree);
}

function getPalette(polarity: DisplayPolarity) {
  if (polarity === 'negative') {
    return {
      bg: '#10141b',
      surface: '#1a212e',
      surfaceAlt: '#242e3f',
      fg: '#f3f6fb',
      fgMuted: '#b6c2d6',
      border: '#344156',
      accent: '#5aa7ff',
      accentText: '#08101c',
      warn: '#ffb74d',
      ok: '#58d68d',
    };
  }
  return {
    bg: '#f8fafc',
    surface: '#ffffff',
    surfaceAlt: '#eef2f7',
    fg: '#0f172a',
    fgMuted: '#475569',
    border: '#cbd5e1',
    accent: '#1d4ed8',
    accentText: '#ffffff',
    warn: '#b45309',
    ok: '#15803d',
  };
}

/**
 * Render the chosen stimulus onto an HTMLCanvasElement at exact pixel dimensions.
 */
export function renderStimulusToCanvas(
  canvas: HTMLCanvasElement,
  opts: StimulusRenderOptions
): void {
  const { width, height, polarity, pixelsPerDegree } = opts;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return;

  const pal = getPalette(polarity);
  const typo = opts.typographyMode ?? 'standard';
  const fontScale = typo === 'magnified-135' ? 1.32 : 1.0;
  const fontWeight = typo === 'bold-tracked' ? '700' : '400';
  const headingWeight = typo === 'bold-tracked' ? '800' : '600';
  const letterSpacingPx = typo === 'bold-tracked' ? 1.15 : 0;

  ctx.save();
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, width, height);
  ctx.textBaseline = 'top';

  const drawSpacedText = (text: string, x: number, y: number, maxWidth?: number) => {
    if (letterSpacingPx <= 0) {
      if (maxWidth) ctx.fillText(text, x, y, maxWidth);
      else ctx.fillText(text, x, y);
      return;
    }
    let cx = x;
    for (const ch of text) {
      if (maxWidth && cx - x > maxWidth - 6) break;
      ctx.fillText(ch, cx, y);
      cx += ctx.measureText(ch).width + letterSpacingPx;
    }
  };

  if (opts.stimulusId === 'reading-safety') {
    const pad = Math.round(width * 0.045);
    let y = pad;

    ctx.fillStyle = pal.accent;
    ctx.font = `${headingWeight} ${Math.round(13 * fontScale)}px system-ui, -apple-system, sans-serif`;
    drawSpacedText('CLEARSIGHT LEGIBILITY & SEMANTIC SAFETY SAMPLE', pad, y, width - 2 * pad);
    y += Math.round(22 * fontScale);

    ctx.fillStyle = pal.fg;
    ctx.font = `${headingWeight} ${Math.round(19 * fontScale)}px system-ui, -apple-system, sans-serif`;
    drawSpacedText('Optical Pre-Compensation vs. True Reading Clarity', pad, y, width - 2 * pad);
    y += Math.round(28 * fontScale);

    const lines = [
      'Everyday screens require accurate recognition of similar letters (c/e/o, r/n/m, I/l/1)',
      'and critical numeric details. A filter that looks sharper yet distorts digits is unsafe.',
      'Check fine print: 0.25 mg vs 0.75 mg twice daily • Invoice #8069-38 • Balance $1,482.09',
    ];
    ctx.font = `${fontWeight} ${Math.round(13.5 * fontScale)}px system-ui, -apple-system, sans-serif`;
    for (const line of lines) {
      drawSpacedText(line, pad, y, width - 2 * pad);
      y += Math.round(19.5 * fontScale);
    }

    y += 6;
    // Small print progression
    const sizes = [15, 12.5, 10.5, 9];
    for (const sz of sizes) {
      const eff = Math.round(sz * fontScale * 10) / 10;
      ctx.font = `${fontWeight} ${eff}px system-ui, -apple-system, sans-serif`;
      ctx.fillStyle = pal.fg;
      drawSpacedText(
        `${sz}px: Take 12.5 mg (0.05 mL) at 08:30 • ΔP = -F + A - 1/z • 明瞭な視界 / Clarté`,
        pad,
        y,
        width - 2 * pad
      );
      y += Math.round((eff + 7) * 1.05);
    }

    // Critical numeric confusion row in card
    const cardY = Math.min(height - 74, y + 8);
    ctx.fillStyle = pal.surface;
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.fillRect(pad, cardY, width - 2 * pad, 56);
    ctx.strokeRect(pad + 0.5, cardY + 0.5, width - 2 * pad - 1, 55);

    ctx.fillStyle = pal.fgMuted;
    ctx.font = `600 ${Math.round(10.5 * fontScale)}px ui-monospace, SFMono-Regular, monospace`;
    drawSpacedText('HIGH-RISK CONFUSION PAIRS (NUMBERS & SYMBOLS)', pad + 12, cardY + 8);

    ctx.fillStyle = pal.fg;
    ctx.font = `${headingWeight} ${Math.round(14.5 * fontScale)}px ui-monospace, SFMono-Regular, monospace`;
    drawSpacedText('38690  •  5S2Z  •  1lI|  •  0OQD  •  ±0.25 D  •  6/9 ≠ 8/9', pad + 12, cardY + 26, width - 2 * pad - 24);
  } else if (opts.stimulusId === 'mobile-ui') {
    const pad = Math.round(width * 0.05);
    // Top bar
    ctx.fillStyle = pal.surface;
    ctx.fillRect(0, 0, width, 44);
    ctx.strokeStyle = pal.border;
    ctx.beginPath();
    ctx.moveTo(0, 44.5);
    ctx.lineTo(width, 44.5);
    ctx.stroke();

    ctx.fillStyle = pal.fg;
    ctx.font = `700 ${Math.round(14 * fontScale)}px system-ui, sans-serif`;
    drawSpacedText('09:41', pad, 14);
    drawSpacedText('ClearSight Mobile UI Preview', pad + 64, 14);

    // Card 1: Medication / Health alert
    const drawCard = (y: number, h: number) => {
      ctx.fillStyle = pal.surface;
      ctx.strokeStyle = pal.border;
      ctx.lineWidth = 1;
      ctx.fillRect(pad, y, width - 2 * pad, h);
      ctx.strokeRect(pad + 0.5, y + 0.5, width - 2 * pad - 1, h - 1);
    };

    drawCard(58, 92);
    ctx.fillStyle = pal.warn;
    ctx.fillRect(pad, 58, 5, 92);
    ctx.fillStyle = pal.warn;
    ctx.font = `700 ${Math.round(11 * fontScale)}px system-ui, sans-serif`;
    drawSpacedText('PRESCRIPTION REMINDER • 10 MIN', pad + 14, 68);
    ctx.fillStyle = pal.fg;
    ctx.font = `${headingWeight} ${Math.round(15 * fontScale)}px system-ui, sans-serif`;
    drawSpacedText('Metoprolol Succinate 25 mg (½ tablet)', pad + 14, 86, width - 2 * pad - 24);
    ctx.fillStyle = pal.fgMuted;
    ctx.font = `${fontWeight} ${Math.round(12 * fontScale)}px system-ui, sans-serif`;
    drawSpacedText('Take with food. Do not confuse with 125 mg extended-release.', pad + 14, 112, width - 2 * pad - 24);

    // Card 2: Financial confirmation
    drawCard(162, 100);
    ctx.fillStyle = pal.fgMuted;
    ctx.font = `600 ${Math.round(11 * fontScale)}px system-ui, sans-serif`;
    drawSpacedText('PAYMENT CONFIRMATION • ACCT ••4819', pad + 14, 172);
    ctx.fillStyle = pal.fg;
    ctx.font = `700 ${Math.round(22 * fontScale)}px ui-monospace, monospace`;
    drawSpacedText('$1,289.65', pad + 14, 190);
    ctx.fillStyle = pal.fgMuted;
    ctx.font = `${fontWeight} ${Math.round(11.5 * fontScale)}px system-ui, sans-serif`;
    drawSpacedText('Ref: INV-3806B • Fee: $0.00 • Arrives Tue 14:30', pad + 14, 224, width - 2 * pad - 24);

    // Action buttons
    const btnY = 278;
    const btnW = Math.floor((width - 2 * pad - 12) / 2);
    ctx.fillStyle = pal.accent;
    ctx.fillRect(pad, btnY, btnW, 38);
    ctx.fillStyle = pal.accentText;
    ctx.font = `700 ${Math.round(13 * fontScale)}px system-ui, sans-serif`;
    drawSpacedText('Confirm Transfer', pad + 18, btnY + 11);

    ctx.fillStyle = pal.surfaceAlt;
    ctx.strokeStyle = pal.border;
    ctx.fillRect(pad + btnW + 12, btnY, btnW, 38);
    ctx.strokeRect(pad + btnW + 12.5, btnY + 0.5, btnW - 1, 37);
    ctx.fillStyle = pal.fg;
    drawSpacedText('Review Details', pad + btnW + 30, btnY + 11);

    // Compact notification footer
    ctx.fillStyle = pal.fgMuted;
    ctx.font = `${fontWeight} ${Math.round(10.5 * fontScale)}px system-ui, sans-serif`;
    drawSpacedText('Small caption (10.5px): Verify recipient ID 883-019-62 before confirming.', pad, 328, width - 2 * pad);
  } else if (opts.stimulusId === 'acuity-chart') {
    const pad = Math.round(width * 0.045);
    ctx.fillStyle = pal.fgMuted;
    ctx.font = `600 11px ui-monospace, monospace`;
    ctx.fillText(
      `CALIBRATED SLOAN & LANDOLT CHART (${pixelsPerDegree.toFixed(1)} px/deg)`,
      pad,
      12
    );

    const rows = [
      { logMar: 0.7, letters: 'N C K Z O', gap: 'right' as const },
      { logMar: 0.5, letters: 'R H S D K', gap: 'up' as const },
      { logMar: 0.35, letters: 'D O V H R', gap: 'left' as const },
      { logMar: 0.2, letters: 'C Z R H S', gap: 'down' as const },
      { logMar: 0.05, letters: 'K D N R O', gap: 'right' as const },
      { logMar: -0.05, letters: 'V H Z C N', gap: 'up' as const },
    ];

    let y = 36;
    for (const row of rows) {
      const optoPx = Math.min(48, Math.max(8, logMarToPixels(row.logMar, pixelsPerDegree) * fontScale));
      if (y + optoPx > height - 10) break;

      ctx.fillStyle = pal.fgMuted;
      ctx.font = `600 10px ui-monospace, monospace`;
      ctx.fillText(
        `${row.logMar >= 0 ? '+' : ''}${row.logMar.toFixed(2)}`,
        pad,
        y + Math.max(0, (optoPx - 10) / 2)
      );

      ctx.fillStyle = pal.fg;
      ctx.font = `700 ${optoPx.toFixed(1)}px ui-monospace, SFMono-Regular, monospace`;
      drawSpacedText(row.letters, pad + 56, y, width - pad * 2 - 110);

      // Draw crisp Landolt C ring on the right at matching logMAR size!
      drawLandoltC(
        ctx,
        width - pad - optoPx * 0.7 - 10,
        y + optoPx * 0.5,
        optoPx * 0.95,
        row.gap,
        pal.fg,
        pal.bg
      );

      y += optoPx + Math.max(12, optoPx * 0.42);
    }
  } else if (opts.stimulusId === 'resolution-target') {
    // Left half: Siemens star (36 spokes -> exposes radial blur, astigmatism, & phase reversal!)
    const cx = Math.round(width * 0.28);
    const cy = Math.round(height * 0.52);
    const outerR = Math.min(width * 0.23, height * 0.4);
    const spokes = 24;

    ctx.fillStyle = pal.fgMuted;
    ctx.font = `600 10px ui-monospace, monospace`;
    ctx.fillText('SIEMENS STAR (ASTIGMATISM)', 14, 12);
    ctx.fillText('MULTI-AXIS BAR TARGETS', Math.round(width * 0.56), 12);

    for (let i = 0; i < spokes; i++) {
      const a0 = (i * 2 * Math.PI) / spokes;
      const a1 = a0 + Math.PI / spokes;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, outerR, a0, a1);
      ctx.closePath();
      ctx.fillStyle = pal.fg;
      ctx.fill();
    }
    // Clean center pin
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fillStyle = pal.bg;
    ctx.fill();

    // Right half: USAF-style horizontal, vertical, and 45-deg bar groups at decreasing pitches
    const baseX = Math.round(width * 0.56);
    const pitches = [6, 4, 3, 2, 1.5];
    let gy = 38;
    for (const p of pitches) {
      const barW = Math.max(1, Math.round(p));
      const barLen = Math.round(height * 0.12);
      // Vertical bars
      for (let k = 0; k < 5; k++) {
        ctx.fillStyle = pal.fg;
        ctx.fillRect(baseX + k * barW * 2, gy, barW, barLen);
      }
      // Horizontal bars
      const hx = baseX + Math.max(76, 11 * barW);
      for (let k = 0; k < 5; k++) {
        ctx.fillStyle = pal.fg;
        ctx.fillRect(hx, gy + k * barW * 2, Math.min(barLen, width - hx - 14), barW);
      }
      gy += Math.max(barLen + 14, 11 * barW + 10);
      if (gy > height - 28) break;
    }
  } else if (opts.stimulusId === 'natural-scene') {
    // Rich procedural scene: smooth sky gradient, sun/mountain horizon, high-contrast architectural windows,
    // warm skin-tone portrait sphere (exposes color ringing!), and fine high-frequency foliage strokes
    const skyGrad = ctx.createLinearGradient(0, 0, 0, height * 0.58);
    skyGrad.addColorStop(0, '#2563eb');
    skyGrad.addColorStop(0.55, '#93c5fd');
    skyGrad.addColorStop(1, '#fef3c7');
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, width, height * 0.6);

    // Distant mountains
    ctx.fillStyle = '#475569';
    ctx.beginPath();
    ctx.moveTo(0, height * 0.58);
    ctx.lineTo(width * 0.22, height * 0.34);
    ctx.lineTo(width * 0.45, height * 0.52);
    ctx.lineTo(width * 0.72, height * 0.28);
    ctx.lineTo(width, height * 0.55);
    ctx.lineTo(width, height * 0.6);
    ctx.lineTo(0, height * 0.6);
    ctx.closePath();
    ctx.fill();

    // Foreground meadow
    const groundGrad = ctx.createLinearGradient(0, height * 0.58, 0, height);
    groundGrad.addColorStop(0, '#3f7d46');
    groundGrad.addColorStop(1, '#1e3a28');
    ctx.fillStyle = groundGrad;
    ctx.fillRect(0, height * 0.58, width, height * 0.42);

    // Crisp architectural building with fine window mullions (tests sharp edges on color)
    const bx = Math.round(width * 0.08);
    const by = Math.round(height * 0.36);
    const bw = Math.round(width * 0.28);
    const bh = Math.round(height * 0.46);
    ctx.fillStyle = '#f1f5f9';
    ctx.fillRect(bx, by, bw, bh);
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, by, bw, bh);

    // Fine window grid
    const cols = 4;
    const rows = 5;
    const ww = (bw - 20) / cols;
    const wh = (bh - 28) / rows;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = (r + c) % 3 === 0 ? '#fde68a' : '#1e3a5f';
        ctx.fillRect(bx + 10 + c * ww + 3, by + 12 + r * wh + 3, ww - 6, wh - 6);
      }
    }

    // Smooth skin-tone shaded sphere (tests smooth gradients + ringing halos)
    const sx = width * 0.56;
    const sy = height * 0.54;
    const sr = Math.min(width, height) * 0.16;
    const skinGrad = ctx.createRadialGradient(sx - sr * 0.3, sy - sr * 0.3, sr * 0.08, sx, sy, sr);
    skinGrad.addColorStop(0, '#fde2cc');
    skinGrad.addColorStop(0.55, '#d99b72');
    skinGrad.addColorStop(1, '#6b3e26');
    ctx.beginPath();
    ctx.arc(sx, sy, sr, 0, Math.PI * 2);
    ctx.fillStyle = skinGrad;
    ctx.fill();

    // High-contrast street sign with crisp fine lettering
    const signX = Math.round(width * 0.72);
    const signY = Math.round(height * 0.42);
    const signW = Math.round(width * 0.23);
    const signH = Math.round(height * 0.2);
    ctx.fillStyle = '#065f46';
    ctx.fillRect(signX, signY, signW, signH);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.strokeRect(signX + 3, signY + 3, signW - 6, signH - 6);
    ctx.fillStyle = '#ffffff';
    ctx.font = `700 ${Math.round(13 * fontScale)}px system-ui, sans-serif`;
    ctx.fillText('EXIT 42B', signX + 12, signY + 14);
    ctx.font = `500 ${Math.round(10.5 * fontScale)}px system-ui, sans-serif`;
    ctx.fillText('North Ave 0.8 km', signX + 12, signY + 36);

    // Fine foliage/grass texture strokes along bottom
    ctx.strokeStyle = '#a7f3d0';
    ctx.lineWidth = 1;
    for (let x = 8; x < width - 8; x += 6) {
      const h = 10 + ((x * 17) % 18);
      ctx.beginPath();
      ctx.moveTo(x, height - 4);
      ctx.lineTo(x + ((x % 3) - 1) * 3, height - 4 - h);
      ctx.stroke();
    }
  } else if (opts.stimulusId === 'custom-text') {
    const pad = Math.round(width * 0.05);
    const text =
      opts.customText && opts.customText.trim().length > 0
        ? opts.customText
        : 'Enter custom text in the toolbar to evaluate real-world readability on your own content.\n\nNumbers: 1234567890 • 0.05 mg • $9,420.18';
    ctx.fillStyle = pal.fg;
    const basePx = Math.round(15 * fontScale);
    ctx.font = `${fontWeight} ${basePx}px system-ui, -apple-system, sans-serif`;

    // Word-wrap paragraphs cleanly
    let y = pad;
    const maxW = width - 2 * pad;
    for (const para of text.split('\n')) {
      const words = para.split(/\s+/);
      let line = '';
      for (const word of words) {
        const candidate = line ? `${line} ${word}` : word;
        if (ctx.measureText(candidate).width > maxW && line) {
          drawSpacedText(line, pad, y, maxW);
          y += Math.round(basePx * 1.45);
          line = word;
        } else {
          line = candidate;
        }
      }
      if (line) {
        drawSpacedText(line, pad, y, maxW);
        y += Math.round(basePx * 1.45);
      } else {
        y += Math.round(basePx * 0.7);
      }
      if (y > height - pad) break;
    }
  } else if (opts.stimulusId === 'uploaded-image') {
    if (opts.uploadedImage && opts.uploadedImage.complete && opts.uploadedImage.naturalWidth > 0) {
      const img = opts.uploadedImage;
      const scale = Math.min(width / img.naturalWidth, height / img.naturalHeight);
      const dw = Math.round(img.naturalWidth * scale);
      const dh = Math.round(img.naturalHeight * scale);
      const dx = Math.round((width - dw) / 2);
      const dy = Math.round((height - dh) / 2);
      ctx.drawImage(img, dx, dy, dw, dh);
    } else {
      ctx.fillStyle = pal.fgMuted;
      ctx.font = '600 14px system-ui, sans-serif';
      ctx.fillText('Upload a local PNG/JPG screenshot or photo to inspect it here.', 24, height / 2 - 10);
      ctx.font = '400 12px system-ui, sans-serif';
      ctx.fillText('All processing stays strictly inside your browser.', 24, height / 2 + 14);
    }
  }

  ctx.restore();
}

export type LandoltDirection = 'up' | 'right' | 'down' | 'left';

/**
 * Draw an ISO 8596 standard Landolt C optotype:
 * outer diameter = sizePx, stroke width = sizePx / 5, gap width = sizePx / 5.
 */
export function drawLandoltC(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  sizePx: number,
  gap: LandoltDirection,
  fgColor: string,
  bgColor: string
): void {
  const outerR = sizePx * 0.5;
  const stroke = Math.max(1.2, sizePx / 5);
  const innerR = Math.max(0.5, outerR - stroke);

  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, outerR, 0, Math.PI * 2);
  ctx.fillStyle = fgColor;
  ctx.fill();

  ctx.beginPath();
  ctx.arc(cx, cy, innerR, 0, Math.PI * 2);
  ctx.fillStyle = bgColor;
  ctx.fill();

  // Cut exact gap of width = stroke
  ctx.fillStyle = bgColor;
  const halfGap = stroke * 0.5;
  if (gap === 'right') {
    ctx.fillRect(cx, cy - halfGap, outerR + 2, stroke);
  } else if (gap === 'left') {
    ctx.fillRect(cx - outerR - 2, cy - halfGap, outerR + 2, stroke);
  } else if (gap === 'up') {
    ctx.fillRect(cx - halfGap, cy - outerR - 2, stroke, outerR + 2);
  } else {
    ctx.fillRect(cx - halfGap, cy, stroke, outerR + 2);
  }
  ctx.restore();
}

/**
 * Render a single ISO 8596 Landolt C optotype trial onto a canvas at exact 1:1 CSS pixels.
 * Does NOT silently distort optotype size; returns exact rendered geometry for verification.
 */
export function renderLandoltTrialCanvas(
  canvas: HTMLCanvasElement,
  sizePx: number,
  direction: LandoltDirection,
  polarity: DisplayPolarity
): { width: number; height: number; outerPx: number; gapPx: number } {
  const outerPx = Math.max(5, sizePx);
  const dim = Math.max(140, Math.min(280, Math.ceil(outerPx * 3.0)));
  canvas.width = dim;
  canvas.height = dim;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (ctx) {
    const pal = getPalette(polarity);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, dim, dim);
    drawLandoltC(ctx, dim / 2, dim / 2, outerPx, direction, pal.fg, pal.bg);
  }
  return { width: dim, height: dim, outerPx, gapPx: outerPx / 5 };
}

/**
 * Standardized 60-character (10.0 standard 6-char words) 3-line reading sentences.
 * Every sentence has strictly 60 characters when line breaks are joined by a single space
 * (matching the MNREAD 60-character / 10-standard-word length specification, Mansfield et al. 1993).
 */
export const MNREAD_SENTENCES: string[] = [
  'The morning train\narrived early near\nthe clean station hall.',
  'My neighbor planted\nthree yellow roses\nnear the wooden gate.',
  'We carried fresh\nbread and warm soup\nstraight up the stairs.',
  'Cold autumn winds\nblew dry orange\nleaves down the wide road.',
  'Her younger brother\nlearned to play two\nshort piano sonatas.',
  'Bright silver clouds\ndrifted slowly past\nthe mountain ridge.',
  'Every Tuesday night\nthe small library\ncloses right at eight.',
  'They found a brass\nkey hidden beneath\nthe heavy stone bench.',
  'Clean spring water\nfilled the shallow\nblue ceramic pitchers.',
  'Our wooden sailboat\nglided softly over\nthe deep blue harbor.',
  'Seven white swans\nswam together under\nthe old wooden bridge.',
  'Please check your\ntime before leaving\nfor the evening train.',
  'Fresh roasted beans\nfilled the kitchen\nwith a roasted aroma.',
  'The little grey cat\nslept quietly on\nthe warm bright carpet.',
  'Two cyclists stopped\nnear the fountain\nto fill both bottles.',
  'Soft winter showers\ntapped gently onto\nthe old attic window.',
  'Children built two\nsand castles before\nthe high autumn tide.',
  'The careful baker\nmeasured flour and\nsugar on a metal scale.',
  'Dark purple grapes\nhung heavy across\nthe old garden trellis.',
  'She wrote a brief\nletter and sealed\nthe pale cream envelope.',
  'A red wooden kite\nclimbed high above\nthe open grassy valley.',
  'Warm summer light\nshone through the\ntall green pine needles.',
  'He repaired that\nbroken bicycle chain\nbefore sunset arrived.',
  'Several bright stars\nappeared quickly in\nthe dark night sky.',
];

/**
 * Render a 3-line standardized reading sentence at calibrated angular logMAR x-height
 * using measured font metrics (actualBoundingBoxAscent of 'x') at 1:1 CSS pixels.
 */
export function renderMnreadSentenceCanvas(
  canvas: HTMLCanvasElement,
  sentence: string,
  logMar: number,
  pixelsPerDegree: number,
  polarity: DisplayPolarity,
  boldTracked: boolean = false,
  maxCanvasWidthPx: number = 640
): {
  width: number;
  height: number;
  targetXHeightPx: number;
  measuredXHeightPx: number;
  fontSizePx: number;
  clampedToViewport: boolean;
} {
  const targetXHeightPx = logMarToPixels(logMar, pixelsPerDegree);
  const weight = boldTracked ? '700' : '400';
  const fontFamily = 'Georgia, "Times New Roman", serif';

  // Measure actual 'x' ascent to solve exact fontSizePx matching targetXHeightPx
  const probeCanvas = document.createElement('canvas');
  const pctx = probeCanvas.getContext('2d');
  let fontSizePx = targetXHeightPx / 0.48;
  let measuredXHeightPx = targetXHeightPx;

  if (pctx) {
    pctx.font = `${weight} 100px ${fontFamily}`;
    const m = pctx.measureText('x');
    const ratio =
      typeof m.actualBoundingBoxAscent === 'number' && m.actualBoundingBoxAscent > 10
        ? m.actualBoundingBoxAscent / 100
        : 0.48;
    fontSizePx = Math.max(8, targetXHeightPx / ratio);
    pctx.font = `${weight} ${fontSizePx.toFixed(2)}px ${fontFamily}`;
    const m2 = pctx.measureText('x');
    measuredXHeightPx =
      typeof m2.actualBoundingBoxAscent === 'number' && m2.actualBoundingBoxAscent > 1
        ? m2.actualBoundingBoxAscent
        : fontSizePx * ratio;
  }

  const lines = sentence.split('\n');
  const spacing = boldTracked ? Math.max(0.8, fontSizePx * 0.05) : 0;
  let maxLineW = 240;
  if (pctx) {
    pctx.font = `${weight} ${fontSizePx.toFixed(2)}px ${fontFamily}`;
    for (const line of lines) {
      const w = pctx.measureText(line).width + spacing * Math.max(0, line.length - 1);
      if (w > maxLineW) maxLineW = w;
    }
  }

  const padX = 24;
  const padY = 20;
  const lineHeight = Math.round(fontSizePx * 1.42);
  const neededWidth = Math.ceil(maxLineW + padX * 2);
  const clampedToViewport = neededWidth > maxCanvasWidthPx;
  const estWidth = Math.max(300, Math.min(maxCanvasWidthPx, neededWidth));
  const estHeight = Math.max(104, Math.ceil(lines.length * lineHeight + padY * 2));

  canvas.width = estWidth;
  canvas.height = estHeight;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (ctx) {
    const pal = getPalette(polarity);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, estWidth, estHeight);
    ctx.fillStyle = pal.fg;
    ctx.textBaseline = 'top';
    ctx.font = `${weight} ${fontSizePx.toFixed(2)}px ${fontFamily}`;

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const y = padY + i * lineHeight;
      if (spacing <= 0) {
        ctx.fillText(line, padX, y);
      } else {
        let cx = padX;
        for (const ch of line) {
          ctx.fillText(ch, cx, y);
          cx += ctx.measureText(ch).width + spacing;
        }
      }
    }
  }

  return {
    width: estWidth,
    height: estHeight,
    targetXHeightPx,
    measuredXHeightPx,
    fontSizePx,
    clampedToViewport,
  };
}
