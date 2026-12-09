import { expect, Page, test } from '@playwright/test';

async function attachErrorCollectors(page: Page) {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => {
    pageErrors.push(String(err));
  });
  return { consoleErrors, pageErrors };
}

async function assertExactPhysicalCanvas(page: Page, selector: string, index = 0) {
  const metrics = await page.locator(selector).nth(index).evaluate((el) => {
    const canvas = el as HTMLCanvasElement;
    const rect = canvas.getBoundingClientRect();
    const cs = window.getComputedStyle(canvas);
    return {
      widthAttr: canvas.width,
      heightAttr: canvas.height,
      clientWidth: canvas.clientWidth,
      clientHeight: canvas.clientHeight,
      rectWidth: rect.width,
      rectHeight: rect.height,
      boxSizing: cs.boxSizing,
      borderLeft: cs.borderLeftWidth,
      borderTop: cs.borderTopWidth,
    };
  });
  expect(metrics.widthAttr).toBeGreaterThan(0);
  expect(metrics.heightAttr).toBeGreaterThan(0);
  expect(metrics.boxSizing).toBe('content-box');
  expect(metrics.borderLeft).toBe('0px');
  expect(metrics.borderTop).toBe('0px');
  expect(metrics.clientWidth).toBe(metrics.widthAttr);
  expect(metrics.clientHeight).toBe(metrics.heightAttr);
  expect(Math.abs(metrics.rectWidth - metrics.widthAttr)).toBeLessThan(0.1);
  expect(Math.abs(metrics.rectHeight - metrics.heightAttr)).toBeLessThan(0.1);
  return metrics;
}

async function canvasPixelDigest(page: Page, selector: string, index = 0): Promise<string> {
  return page.locator(selector).nth(index).evaluate((el) => {
    const canvas = el as HTMLCanvasElement;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return 'no-ctx';
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    let hash = 2166136261 >>> 0;
    let nonWhite = 0;
    for (let i = 0; i < data.length; i += 16) {
      hash ^= data[i];
      hash = Math.imul(hash, 16777619) >>> 0;
      if (data[i] < 245 || data[i + 1] < 245 || data[i + 2] < 245) nonWhite++;
    }
    return `${canvas.width}x${canvas.height}:${nonWhite}:${hash.toString(16)}`;
  });
}

test.describe('Celestia ClearSight Browser Regression Suite', () => {
  test('renders consumer experience, preserves all 9 algorithms and scientific workspaces without errors', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await expect(page.getByRole('heading', { level: 1 })).toContainText('clearer text');
    await expect(page.locator('#focus-studio')).toBeVisible();

    // Consumer Focus Studio tabs: plain-language -> prescription -> compare basics
    await page.getByRole('tab', { name: 'Enter prescription' }).click();
    await expect(page.getByText(/Sphere \(S\)/i)).toBeVisible();

    await page.getByRole('tab', { name: 'Compare basics' }).click();
    await expect(page.getByText(/Bold \+ Wider Letter Spacing/i)).toBeVisible();
    await page.getByRole('radio', { name: /1\.32× Larger Text/i }).click();

    // Simulated retinal curtain mode on homepage
    await page.getByRole('button', { name: /Simulated eye curtain/i }).click();
    await expect(page.locator('.home-curtain-wrap .split-stage')).toBeVisible();

    // Navigate to Optical Lab and verify all 9 algorithms + Scientific controls preserved
    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await expect(page.locator('.lab-heading')).toContainText('Optical Lab');

    await page.getByRole('button', { name: 'Scientific' }).click();
    const algorithmCount = await page
      .locator('.sidebar select')
      .last()
      .locator('option')
      .count();
    expect(algorithmCount).toBe(9);
    await expect(page.getByText(/Higher-Order Aberrations/i)).toBeVisible();
    await expect(page.getByText(/Fellow Eye \(Binocular Mismatch\)/i)).toBeVisible();

    // Visit Diagnostics & Science tabs cleanly
    await page.locator('.lab-subtab', { hasText: 'PSF, MTF' }).click();
    await expect(page.getByText(/Optical Point Spread Function/i)).toBeVisible();
    await expect(page.getByText(/Modulation Transfer Function/i)).toBeVisible();

    await page.locator('.lab-subtab', { hasText: 'Science, Limits' }).click();
    await expect(page.getByText(/Scientific Positioning & Fundamental Display Limits/i)).toBeVisible();

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('supports Celestia appearance modes, High Contrast, keyboard popover focus, and 390px mobile layout without overflow', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
    await page.setViewportSize({ width: 1280, height: 840 });
    await page.goto('/', { waitUntil: 'networkidle' });

    const skyTrigger = page.locator('.sky-trigger');
    await skyTrigger.click();
    await expect(page.locator('#skyPopover')).toBeVisible();

    await page.locator('[data-theme-choice="dark"]').click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

    await page.locator('button[data-sky="dusk"]').click();
    await expect(page.locator('html')).toHaveAttribute('data-sky', 'dusk');

    await page.locator('[data-contrast-toggle="true"]').click();
    await expect(page.locator('html')).toHaveAttribute('data-contrast', 'high');

    await page.locator('[data-motion-toggle="true"]').click();
    await expect(page.locator('html')).toHaveClass(/motion-paused/);

    // Escape closes popover and returns focus to trigger
    await page.keyboard.press('Escape');
    await expect(page.locator('#skyPopover')).toBeHidden();
    await expect(skyTrigger).toBeFocused();

    // Verify self-hosted Quicksand font loaded
    const quicksandLoaded = await page.evaluate(async () => {
      await document.fonts.ready;
      return [...document.fonts].some(
        (f) => f.family.replace(/['"]/g, '') === 'Quicksand' && f.status === 'loaded'
      );
    });
    expect(quicksandLoaded).toBe(true);

    // Mobile 390x844 zero horizontal overflow check across routes
    await page.setViewportSize({ width: 390, height: 844 });
    for (const navLabel of ['experience', 'tune', 'read test', 'optical lab']) {
      await page.locator('.nav-link-pill', { hasText: navLabel }).click();
      await page.waitForTimeout(250);
      const dims = await page.evaluate(() => ({
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      }));
      expect(dims.scrollWidth, `Horizontal overflow on mobile route "${navLabel}"`).toBeLessThanOrEqual(
        dims.innerWidth
      );
    }

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('preserves exact 1:1 physical canvas content-box dimensions without border-box shrinkage', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    // Homepage Focus Studio 1:1 canvases
    await expect(page.locator('.home-direct-pair canvas.physical-canvas-exact')).toHaveCount(2);
    await assertExactPhysicalCanvas(page, '.home-direct-pair canvas.physical-canvas-exact', 0);
    await assertExactPhysicalCanvas(page, '.home-direct-pair canvas.physical-canvas-exact', 1);

    // Optical Lab -> Direct Real-Eye View 1:1 canvases
    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await page.getByRole('button', { name: /Direct Real-Eye View/i }).click();
    await expect(page.locator('.direct-view-section canvas.physical-canvas-exact')).toHaveCount(3);
    for (let i = 0; i < 3; i++) {
      await assertExactPhysicalCanvas(page, '.direct-view-section canvas.physical-canvas-exact', i);
    }

    // Calibration -> ISO credit-card box (content-box, zero border) & 5-patch sweep canvases
    await page.locator('.nav-link-pill', { hasText: 'tune' }).click();
    const cardBox = await page.locator('.credit-card-box').evaluate((el) => {
      const div = el as HTMLDivElement;
      const cs = window.getComputedStyle(div);
      const inlineW = parseFloat(div.style.width);
      return {
        inlineW,
        clientW: div.clientWidth,
        rectW: div.getBoundingClientRect().width,
        boxSizing: cs.boxSizing,
        borderLeft: cs.borderLeftWidth,
      };
    });
    expect(cardBox.boxSizing).toBe('content-box');
    expect(cardBox.borderLeft).toBe('0px');
    expect(cardBox.clientW).toBe(cardBox.inlineW);
    expect(Math.abs(cardBox.rectW - cardBox.inlineW)).toBeLessThan(0.1);

    await expect(page.locator('.sweep-grid-physical')).toHaveAttribute('data-sweep-state', 'ready', {
      timeout: 25_000,
    });
    await expect(page.locator('.sweep-grid-physical canvas.physical-canvas-exact')).toHaveCount(5);
    await assertExactPhysicalCanvas(page, '.sweep-grid-physical canvas.physical-canvas-exact', 0);
  });

  test('updates BOTH split-view canvases when switching between simulated retinal and direct displayed targets', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    // Wait until initial preview worker completes
    await expect(page.locator('.status-ready')).toBeVisible({ timeout: 20_000 });

    await page.getByRole('button', { name: /Split Curtain/i }).click();
    await expect(page.locator('.split-section .split-canvas')).toHaveCount(2);

    const retinalLeft = await canvasPixelDigest(page, '.split-section .split-canvas', 0);
    const retinalRight = await canvasPixelDigest(page, '.split-section .split-canvas', 1);

    await page.getByRole('button', { name: /Compare Direct Displayed Signals/i }).click();
    await page.waitForTimeout(150);

    const displayedLeft = await canvasPixelDigest(page, '.split-section .split-canvas', 0);
    const displayedRight = await canvasPixelDigest(page, '.split-section .split-canvas', 1);

    expect(displayedLeft).not.toBe(retinalLeft);
    expect(displayedRight).not.toBe(retinalRight);
  });

  test('tracks application-wide physical calibration validity from uncalibrated -> calibrated -> manual override', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    const statusPill = page.locator('.scale-status-pill');
    await expect(statusPill).toContainText('Screen uncalibrated');
    await expect(statusPill).toHaveClass(/is-warn/);

    // Calibrate in Tune
    await statusPill.click();
    await page.getByRole('button', { name: /Apply \d+ PPI/i }).click();
    await expect(statusPill).toContainText('PPI calibrated');
    await expect(statusPill).toHaveClass(/is-valid/);

    // Manually override PPI in Optical Lab Scientific mode -> must immediately invalidate physical scale status
    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await page.getByRole('button', { name: 'Scientific' }).click();

    const ppiSlider = page.locator('.control-row', { hasText: 'Calibrated Display Density' }).locator('input[type="range"]');
    await ppiSlider.fill('140');
    await ppiSlider.dispatchEvent('input');

    await expect(statusPill).toContainText('Manual PPI');
    await expect(statusPill).toHaveClass(/is-warn/);

    // Return to Tune and confirm manual override notice is surfaced
    await statusPill.click();
    await expect(page.getByText(/Manual PPI override active/i)).toBeVisible();
  });

  test('keeps 0.00 D calibration tile labelling, cylinder modeling, and off-thread sweep consistent', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await page.locator('.nav-link-pill', { hasText: 'tune' }).click();
    await expect(page.locator('.sweep-grid-physical')).toHaveAttribute('data-sweep-state', 'ready', {
      timeout: 25_000,
    });

    const firstTile = page.locator('.sweep-card-physical').first();
    await expect(firstTile).toContainText('M_res = 0.00 D');
    await expect(firstTile).not.toContainText(/Unmodified/i);

    const tileDigestBefore = await canvasPixelDigest(page, '.sweep-grid-physical canvas', 0);
    expect(tileDigestBefore).not.toContain(':0:');

    // Select the 45° meridian label/spoke via accessible role & set explicit cylinder magnitude (-1.00 D)
    await page.locator('[data-axis-deg="45"] text.clock-label').click();
    const cylSlider = page
      .locator('.clock-actions input[type="range"]')
      .first();
    await expect(cylSlider).toBeVisible();
    await cylSlider.fill('-1');
    await cylSlider.dispatchEvent('input');
    await page.waitForTimeout(150);
    await expect(page.locator('.sweep-grid-physical')).toHaveAttribute('data-sweep-state', 'ready', {
      timeout: 25_000,
    });

    await expect(firstTile).toContainText('M_res = 0.00 D • C = -1.00 D × 45°');
    await firstTile.click();
    await expect(page.locator('.callout-ok')).toContainText('M_res = +0.00 D, C = -1.00 D × 45°');
  });

  test('runs off-thread Landolt C and masked unclipped MNREAD trials at strict 1:1 pixels on 390px mobile', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await page.locator('.nav-link-pill', { hasText: 'read test' }).click();

    // Start 4AFC Landolt C run
    await page.getByRole('button', { name: /Start 4AFC Run/i }).click();
    await expect(page.locator('.trial-progress')).toContainText(/Trial 1\/5/i);
    await expect(page.locator('.trial-progress')).toContainText(/actual .* logMAR/i);
    await expect(page.locator('.optotype-canvas-exact')).toBeVisible();
    await expect(page.locator('.dpad-btn').first()).toBeEnabled({ timeout: 20_000 });
    await assertExactPhysicalCanvas(page, '.optotype-canvas-exact', 0);

    // Respond to first trial and confirm active run locks sub-test switching until cancelled/finished
    await page.locator('.dpad-btn', { hasText: 'Right' }).click();
    await expect(page.getByText(/Trial 2\/5/i)).toBeVisible();
    const mnreadTabBtn = page.getByRole('button', { name: 'MNREAD-Style Reading Speed' });
    await expect(mnreadTabBtn).toBeDisabled();

    // Cancel active Landolt run, then switch to MNREAD-Style Reading Speed
    await page.getByRole('button', { name: 'Cancel Run' }).click();
    await expect(mnreadTabBtn).toBeEnabled();
    await mnreadTabBtn.click();
    await page.getByRole('button', { name: /Start Timed Reading Run/i }).click();

    // Sentence MUST be masked until revealed
    await expect(page.locator('.reading-mask-box')).toBeVisible();
    await expect(page.locator('.mnread-canvas-exact')).toHaveCount(0);

    await page.getByRole('button', { name: /Reveal Sentence & Start Timer/i }).click();
    await expect(page.locator('.mnread-canvas-exact')).toBeVisible();
    await expect(page.getByRole('button', { name: /Finished Reading/i })).toBeEnabled({ timeout: 20_000 });

    // At 0.90 logMAR, unclipped sentence canvas MUST be wider than 390px viewport inside horizontal scroll container
    const mnreadMetrics = await assertExactPhysicalCanvas(page, '.mnread-canvas-exact', 0);
    expect(mnreadMetrics.widthAttr).toBeGreaterThan(390);

    // While the overall page itself stays free of horizontal viewport overflow
    const pageOverflow = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }));
    expect(pageOverflow.scrollWidth).toBeLessThanOrEqual(pageOverflow.innerWidth);
  });

  test('passes live WebGL2 GPU & Canvas parity self-test including exact strength = 0 identity', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await expect(page.locator('.status-ready')).toBeVisible({ timeout: 20_000 });

    await page.getByRole('button', { name: /Live WebGL2 GPU/i }).click();
    await page.getByRole('button', { name: /Run GPU & Canvas Parity Self-Test/i }).click();

    await expect(page.locator('.callout-ok')).toContainText('ALL PASSED', { timeout: 20_000 });
    await expect(page.locator('.callout-ok')).toContainText('Strength=0 max err: 0/255');
  });
});
