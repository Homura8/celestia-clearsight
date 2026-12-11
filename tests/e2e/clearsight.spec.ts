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
  test('applies all 5 homepage presets truthfully and derives active profile labels from shared config', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await expect(page.getByRole('heading', { level: 1 })).toContainText('clearer text');

    // Verify ALL 5 homepage presets actually mutate shared optical config (regression for dead preset IDs)
    const expectedPresets = [
      { id: 'presbyopia-56', title: 'Blurry phone up close', dist: '40 cm' },
      { id: 'astigmatism-wtr', title: 'Directional letter smear', dist: '55 cm' },
      { id: 'hyperopia-fatigue', title: 'Strained near reading', dist: '50 cm' },
      { id: 'combined-complex', title: 'Combined focus & axis blur', dist: '50 cm' },
      { id: 'mild-myopia', title: 'Soft at arm’s length', dist: '70 cm' },
    ];

    for (const preset of expectedPresets) {
      const card = page.locator(`[data-preset-id="${preset.id}"]`);
      await card.click();
      await expect(card).toHaveAttribute('aria-checked', 'true');
      await expect(page.locator('.stage-figure-accent figcaption')).toContainText(preset.title);
      await expect(
        page.locator('.studio-slider', { hasText: 'Viewing distance' })
      ).toContainText(preset.dist);
    }

    // Editing Sphere in Prescription tab via keyboard roving tabindex unselects preset & switches badge to Personalised
    const feelTab = page.getByRole('tab', { name: 'By how text looks' });
    await feelTab.focus();
    await page.keyboard.press('ArrowRight');
    await expect(page.getByRole('tab', { name: 'Enter prescription' })).toBeFocused();
    await expect(page.getByText(/Sphere \(S\)/i)).toBeVisible();

    const sphereSlider = page
      .locator('.rx-simple-panel .studio-slider', { hasText: 'Sphere (S)' })
      .locator('input[type="range"]');
    await sphereSlider.fill('-3.5');
    await sphereSlider.dispatchEvent('input');

    await feelTab.click();
    await expect(page.locator('.feel-card[aria-checked="true"]')).toHaveCount(0);
    await expect(page.locator('.stage-figure-accent figcaption')).toContainText('Personalised');
    await expect(page.locator('.stage-figure-accent figcaption')).toContainText('-3.50 D');

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('keeps homepage comparison modes, strength controls, curtain simulation, and Optical Lab algorithms synchronized', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    // Compare basics: 1.32x Larger Text disables strength slider AND updates Simulated Eye Curtain truthfully
    await page.getByRole('tab', { name: 'Compare basics' }).click();
    await page.getByRole('radio', { name: /1\.32× Larger Text/i }).click();
    await expect(page.locator('.stage-figure-accent figcaption')).toContainText('1.32× Larger Text');
    const strengthSlider = page
      .locator('.studio-slider', { hasText: 'Filter strength' })
      .locator('input[type="range"]');
    await expect(strengthSlider).toBeDisabled();

    await page.getByRole('button', { name: /Simulated eye curtain/i }).click();
    await expect(page.locator('.home-curtain-wrap .split-right')).toContainText(
      '1.32× Larger (eye view)'
    );
    let largerCurtainDigest = '';
    await expect
      .poll(
        async () => {
          const leftCurtain = await canvasPixelDigest(page, '.home-curtain-wrap .split-canvas', 0);
          const rightCurtain = await canvasPixelDigest(page, '.home-curtain-wrap .split-canvas', 1);
          largerCurtainDigest = rightCurtain;
          return leftCurtain !== rightCurtain && !rightCurtain.includes(':0:');
        },
        { timeout: 20_000 }
      )
      .toBe(true);

    // Rapidly trigger a typographic baseline simulation (Bold) and immediately switch back to
    // ClearSight optical compensation: stale typographic simulation MUST NOT overwrite the optical curtain!
    await page.getByRole('radio', { name: /Bold \+ Wider Letter Spacing/i }).click();
    await page.getByRole('radio', { name: /ClearSight Optical Pre-Compensation/i }).click();
    await expect(page.locator('.home-curtain-wrap .split-right')).toContainText('Legibility (eye view)');
    await expect
      .poll(
        async () => {
          const rightNow = await canvasPixelDigest(page, '.home-curtain-wrap .split-canvas', 1);
          return rightNow !== largerCurtainDigest && !rightNow.includes(':0:');
        },
        { timeout: 15_000 }
      )
      .toBe(true);
    const opticalCurtainDigest = await canvasPixelDigest(page, '.home-curtain-wrap .split-canvas', 1);
    await page.waitForTimeout(350);
    expect(await canvasPixelDigest(page, '.home-curtain-wrap .split-canvas', 1)).toBe(
      opticalCurtainDigest
    );

    // Selecting Unmodified in Optical Lab must be faithfully reflected on Homepage (never labelled ClearSight Pre-Compensated)
    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await expect(page.locator('.lab-heading')).toContainText('Optical Lab');
    await page.getByRole('button', { name: 'Scientific' }).click();

    const algSelect = page.locator('.sidebar select').last();
    expect(await algSelect.locator('option').count()).toBe(11);
    await algSelect.selectOption('unmodified');

    // Verify Diagnostics & Science tabs preserved + keyboard tab navigation
    const compareTab = page.getByRole('tab', { name: /Compare & WebGL2/i });
    await compareTab.focus();
    await page.keyboard.press('ArrowRight');
    await expect(page.getByText(/Optical Point Spread Function/i)).toBeVisible();
    await page.keyboard.press('ArrowRight');
    await expect(
      page.getByText(/Scientific Positioning & Fundamental Display Limits/i)
    ).toBeVisible();

    // Return to Homepage -> must honestly show Unmodified (No Filter Active) & disabled strength slider
    await page.locator('.nav-link-pill', { hasText: 'experience' }).click();
    await expect(page.locator('.stage-figure-accent figcaption')).toContainText(
      'Unmodified (No Filter Active)'
    );
    await expect(strengthSlider).toBeDisabled();

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('supports Celestia appearance modes, 1-tap High Contrast, semantic nav ARIA, and low-scroll 390px mobile Focus Studio', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
    await page.setViewportSize({ width: 1280, height: 840 });
    await page.goto('/', { waitUntil: 'networkidle' });

    // Primary nav uses semantic aria-current="page" rather than tablist/tab misuse
    await expect(page.locator('.nav-links [role="tab"]')).toHaveCount(0);
    await expect(page.locator('.nav-link-pill[aria-current="page"]')).toContainText('experience');

    // One-tap High Contrast button right in the hero works immediately
    await page.locator('.hero-a11y-pill').click();
    await expect(page.locator('html')).toHaveAttribute('data-contrast', 'high');

    const skyTrigger = page.locator('.sky-trigger');
    await skyTrigger.click();
    await expect(page.locator('#skyPopover')).toBeVisible();

    await page.locator('[data-theme-choice="dark"]').click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');

    await page.locator('button[data-sky="dusk"]').click();
    await expect(page.locator('html')).toHaveAttribute('data-sky', 'dusk');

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

    // Mobile 390x844: preview sits ABOVE controls for low-scroll iteration, quick-compare bar visible, sky label visible, zero overflow
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await expect(page.locator('.sky-trigger-label')).toBeVisible();
    await expect(page.locator('.mobile-compare-bar')).toBeVisible();

    const mobileOrder = await page.evaluate(() => {
      const stage = document.querySelector('.studio-stage')?.getBoundingClientRect();
      const controls = document.querySelector('.studio-controls')?.getBoundingClientRect();
      return { stageTop: stage?.top ?? 9999, controlsTop: controls?.top ?? 0 };
    });
    expect(mobileOrder.stageTop).toBeLessThan(mobileOrder.controlsTop);

    // Quick compare toggles Original vs Filtered vs Both cleanly on mobile
    await page.locator('.mobile-compare-bar button', { hasText: 'Original' }).click();
    await expect(page.locator('.home-direct-pair figcaption')).toContainText('Unmodified');
    await page.locator('.mobile-compare-bar button', { hasText: 'Both' }).click();
    await expect(page.locator('.home-direct-pair canvas.physical-canvas-exact')).toHaveCount(2);

    for (const navLabel of ['experience', 'tune', 'read test', 'optical lab']) {
      await page.locator('.nav-link-pill', { hasText: navLabel }).click();
      await page.waitForTimeout(200);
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

  test('fits the Focus Studio preview and quick controls on one 1280×720 screen and shows 1:1 previews side by side on wide windows', async ({
    page,
  }) => {
    // Laptop 1280×720: one filtered preview, the in-place compare toggle and both quick sliders fit on screen
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.goto('/', { waitUntil: 'networkidle' });
    await expect(page.locator('.home-direct-pair canvas.physical-canvas-exact')).toHaveCount(1);
    await expect(page.locator('.mobile-compare-bar button', { hasText: 'Filtered' })).toHaveClass(/active/);
    await page.evaluate(() => {
      const r = document.querySelector('#focus-studio .studio-shell')!.getBoundingClientRect();
      window.scrollTo({ top: window.scrollY + r.top - 90, behavior: 'instant' });
    });
    const fit = await page.evaluate(() => {
      const canvas = document.querySelector('.home-direct-pair canvas')!.getBoundingClientRect();
      const quick = document.querySelector('.stage-quick-controls')!.getBoundingClientRect();
      return { canvasTop: canvas.top, quickBottom: quick.bottom, vh: window.innerHeight };
    });
    expect(fit.canvasTop).toBeGreaterThan(0);
    expect(fit.quickBottom).toBeLessThanOrEqual(fit.vh);
    await expect(page.locator('.stage-quick-controls .studio-slider', { hasText: 'Filter strength' })).toBeVisible();
    await expect(page.locator('.stage-quick-controls .studio-slider', { hasText: 'Viewing distance' })).toBeVisible();

    // Scrolling the controls column keeps the sticky preview in view
    await page.evaluate(() => window.scrollBy({ top: 400, behavior: 'instant' }));
    const stageTop = await page.locator('.studio-stage').evaluate((el) => el.getBoundingClientRect().top);
    expect(stageTop).toBeGreaterThanOrEqual(0);
    expect(stageTop).toBeLessThan(120);

    // In-place A/B: Original replaces the filtered canvas at the same 1:1 size
    await page.locator('.mobile-compare-bar button', { hasText: 'Original' }).click();
    await expect(page.locator('.home-direct-pair figcaption')).toContainText('Unmodified');
    await assertExactPhysicalCanvas(page, '.home-direct-pair canvas.physical-canvas-exact', 0);

    // Wide 1440×900: both 1:1 canvases side by side, aligned at the same height, no page overflow
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });
    await expect(page.locator('.home-direct-pair canvas.physical-canvas-exact')).toHaveCount(2);
    const pair = await page.evaluate(() => {
      const c = [...document.querySelectorAll('.home-direct-pair canvas')].map((el) => el.getBoundingClientRect());
      return { dy: Math.abs(c[0].top - c[1].top), dx: c[1].left - c[0].left, overflow: document.documentElement.scrollWidth > window.innerWidth };
    });
    expect(pair.dy).toBeLessThanOrEqual(1);
    expect(pair.dx).toBeGreaterThanOrEqual(448);
    expect(pair.overflow).toBe(false);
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

  test('tracks physical calibration provenance (uncalibrated, legacy-unverified, oversized guard, calibrated, manual override)', async ({
    page,
  }) => {
    // 1. Seed legacy calibrationMeta without calibratedPpi -> MUST be flagged as unverified
    await page.addInitScript(() => {
      if (!window.sessionStorage.getItem('legacy-seeded')) {
        window.sessionStorage.setItem('legacy-seeded', '1');
        window.localStorage.setItem(
          'celestia-clearsight-profile-v1',
          JSON.stringify({
            calibrationMeta: {
              dpr: window.devicePixelRatio || 1,
              screenW: window.screen.width,
              screenH: window.screen.height,
            },
          })
        );
      }
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    const statusPill = page.locator('.scale-status-pill');
    await expect(statusPill).toContainText('Recalibrate screen');
    await expect(statusPill).toHaveClass(/is-warn/);

    // 2. Oversized card on narrow 390px viewport MUST disable Apply PPI until switched to Short Edge
    await page.setViewportSize({ width: 390, height: 844 });
    await statusPill.click();
    await page.getByRole('button', { name: /Long Edge/i }).click();
    const applyBtn = page.getByRole('button', { name: /Apply \d+ PPI/i });
    await expect(applyBtn).toBeDisabled();

    await page.getByRole('button', { name: /Short Edge/i }).click();
    await expect(applyBtn).toBeEnabled();
    await applyBtn.click();
    await expect(statusPill).toHaveClass(/is-valid/);

    // 3. Changing screen geometry (390x844 -> 1440x900) immediately flags Display changed!
    await page.setViewportSize({ width: 1440, height: 900 });
    await expect(statusPill).toContainText('Display changed');
    await expect(statusPill).toHaveClass(/is-warn/);

    // 4. Re-calibrating on the 1440x900 display restores valid calibrated status
    await page.getByRole('button', { name: /Apply \d+ PPI/i }).click();
    await expect(statusPill).toContainText('PPI calibrated');
    await expect(statusPill).toHaveClass(/is-valid/);

    // 5. Manually overriding Display PPI in Optical Lab Scientific mode invalidates scale immediately
    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await page.getByRole('button', { name: 'Scientific' }).click();

    const ppiSlider = page
      .locator('.control-row', { hasText: 'Calibrated Display Density' })
      .locator('input[type="range"]');
    await ppiSlider.fill('140');
    await ppiSlider.dispatchEvent('input');

    await expect(statusPill).toContainText('Manual PPI');
    await expect(statusPill).toHaveClass(/is-warn/);

    await statusPill.click();
    await expect(page.getByText(/Manual PPI override active/i)).toBeVisible();
  });

  test('locks stale calibration tiles during updates, avoids redundant sweep on 0 D axis click, and applies matching 0.00 D + cylinder tile', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await page.locator('.nav-link-pill', { hasText: 'tune' }).click();
    await expect(page.locator('.sweep-grid-physical')).toHaveAttribute('data-sweep-state', 'ready', {
      timeout: 25_000,
    });

    const firstTile = page.locator('.sweep-card-physical').first();
    await expect(firstTile).toBeEnabled();
    await expect(firstTile).toContainText('M_res = 0.00 D');
    await expect(firstTile).not.toContainText(/Unmodified/i);

    const tileDigestBefore = await canvasPixelDigest(page, '.sweep-grid-physical canvas', 0);
    expect(tileDigestBefore).not.toContain(':0:');

    // Clicking 45° spoke while cylinder is still 0.00 D must NOT needlessly restart the sweep
    await page.locator('[data-axis-deg="45"] text.clock-label').click();
    await expect(page.locator('.sweep-grid-physical')).toHaveAttribute('data-sweep-state', 'ready');

    // Setting nonzero cylinder (-1.00 D) immediately invalidates stale tiles (disabled) until matching pixels render
    const cylSlider = page.locator('.clock-actions input[type="range"]').first();
    await expect(cylSlider).toBeVisible();
    await cylSlider.fill('-1');
    await cylSlider.dispatchEvent('input');

    await expect(page.locator('.sweep-grid-physical')).toHaveAttribute('data-sweep-state', 'ready', {
      timeout: 25_000,
    });
    await expect(firstTile).toBeEnabled();
    await expect(firstTile).toContainText('M_res = 0.00 D • C = -1.00 D × 45°');

    await firstTile.click();
    await expect(page.locator('.callout-ok')).toContainText('M_res = +0.00 D, C = -1.00 D × 45°');
  });

  test('guards Landolt C keyboard & button input during off-thread filtering and preserves masked unclipped MNREAD on 390px mobile', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await page.locator('.nav-link-pill', { hasText: 'read test' }).click();

    // Reveal labels and explicitly choose a compensated condition (CSF-ADMM) so off-thread filtering runs
    await page.getByRole('button', { name: /Reveal Labels/i }).click();
    await page.locator('.cond-selector-row .pill', { hasText: 'ClearSight CSF-ADMM' }).click();

    // Start 4AFC Landolt C run
    await page.getByRole('button', { name: /Start 4AFC Run/i }).click();
    await expect(page.locator('.trial-progress')).toContainText(/Trial 1\/5/i);
    await expect(page.locator('.trial-progress')).toContainText(/actual .* logMAR/i);

    // Immediately fire ArrowRight while filtering is active (must NOT skip past Trial 1 while filtering!)
    const wasFiltering =
      (await page.locator('.landolt-stage').getAttribute('data-filtering')) === 'true';
    if (wasFiltering) {
      await page.keyboard.press('ArrowRight');
      await expect(page.locator('.trial-progress')).toContainText(/Trial 1\/5/i);
    }

    // Once filtering finishes, keyboard ArrowRight advances cleanly to Trial 2/5
    await expect(page.locator('.landolt-stage')).toHaveAttribute('data-filtering', 'false', {
      timeout: 20_000,
    });
    await assertExactPhysicalCanvas(page, '.optotype-canvas-exact', 0);

    await page.keyboard.press('ArrowRight');
    await expect(page.getByText(/Trial 2\/5/i)).toBeVisible();

    const mnreadTabBtn = page.getByRole('button', { name: 'MNREAD-Style Reading Speed' });
    await expect(mnreadTabBtn).toBeDisabled();

    // Cancel active Landolt run (aborts trial worker cleanly), then switch to MNREAD
    await page.getByRole('button', { name: 'Cancel Run' }).click();
    await expect(mnreadTabBtn).toBeEnabled();
    await mnreadTabBtn.click();
    await page.getByRole('button', { name: /Start Timed Reading Run/i }).click();

    // Sentence MUST be masked until revealed
    await expect(page.locator('.reading-mask-box')).toBeVisible();
    await expect(page.locator('.mnread-canvas-exact')).toHaveCount(0);

    await page.getByRole('button', { name: /Reveal Sentence & Start Timer/i }).click();
    await expect(page.locator('.mnread-canvas-exact')).toBeVisible();
    await expect(page.getByRole('button', { name: /Finished Reading/i })).toBeEnabled({
      timeout: 20_000,
    });

    // Unclipped sentence canvas MUST be wider than 390px viewport inside horizontal scroll container
    const mnreadMetrics = await assertExactPhysicalCanvas(page, '.mnread-canvas-exact', 0);
    expect(mnreadMetrics.widthAttr).toBeGreaterThan(390);

    const pageOverflow = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }));
    expect(pageOverflow.scrollWidth).toBeLessThanOrEqual(pageOverflow.innerWidth);
  });

  test('renders 2× HiDPI Focus Studio previews at 896×672 backing pixels inside exact 448×336 CSS boxes', async ({
    browser,
  }) => {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      deviceScaleFactor: 2,
    });
    const page = await context.newPage();
    try {
      const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
      await page.goto('/', { waitUntil: 'networkidle' });

      // Wait until worker finishes painting HiDPI 896x672 frames
      await expect(page.locator('.home-direct-pair canvas.physical-canvas-exact')).toHaveCount(2);
      await expect
        .poll(async () => {
          return page.locator('.home-direct-pair canvas.physical-canvas-exact').nth(1).evaluate((el) => {
            const c = el as HTMLCanvasElement;
            return `${c.width}x${c.height}:${c.clientWidth}x${c.clientHeight}`;
          });
        })
        .toBe('896x672:448x336');

      for (let i = 0; i < 2; i++) {
        const m = await page
          .locator('.home-direct-pair canvas.physical-canvas-exact')
          .nth(i)
          .evaluate((el) => {
            const c = el as HTMLCanvasElement;
            const rect = c.getBoundingClientRect();
            const cs = window.getComputedStyle(c);
            return {
              widthAttr: c.width,
              heightAttr: c.height,
              clientWidth: c.clientWidth,
              clientHeight: c.clientHeight,
              rectWidth: rect.width,
              rectHeight: rect.height,
              renderScale: c.getAttribute('data-render-scale'),
              boxSizing: cs.boxSizing,
              borderLeft: cs.borderLeftWidth,
            };
          });
        expect(m.widthAttr).toBe(896);
        expect(m.heightAttr).toBe(672);
        expect(m.clientWidth).toBe(448);
        expect(m.clientHeight).toBe(336);
        expect(Math.abs(m.rectWidth - 448)).toBeLessThan(0.1);
        expect(Math.abs(m.rectHeight - 336)).toBeLessThan(0.1);
        expect(m.renderScale).toBe('2');
        expect(m.boxSizing).toBe('content-box');
        expect(m.borderLeft).toBe('0px');
      }

      // Simulated Eye Curtain: 896x672 backing pixels at exact 1:1 448x336 CSS size (no 1.5x stretch)
      await page.getByRole('button', { name: /Simulated eye curtain/i }).click();
      await expect(page.locator('.home-curtain-wrap .split-canvas')).toHaveCount(2);
      const curtainMetrics = await page.locator('.home-curtain-wrap .split-canvas').nth(1).evaluate((el) => {
        const c = el as HTMLCanvasElement;
        const rect = c.getBoundingClientRect();
        return {
          widthAttr: c.width,
          heightAttr: c.height,
          rectWidth: rect.width,
          rectHeight: rect.height,
        };
      });
      expect(curtainMetrics.widthAttr).toBe(896);
      expect(curtainMetrics.heightAttr).toBe(672);
      expect(Math.abs(curtainMetrics.rectWidth - 448)).toBeLessThan(0.5);
      expect(Math.abs(curtainMetrics.rectHeight - 336)).toBeLessThan(0.5);

      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await context.close();
    }
  });

  test('defaults to honest 1.0× SDR on SDR displays and uses conservative 2.0× simulated HDR provenance in Optical Lab', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    // On SDR Playwright headless Chrome, Focus Studio stays honestly in SDR (1.0×)
    await expect(page.locator('.studio-hdr-sdr-note')).toContainText('SDR (1.0×)');

    // Navigate to Optical Lab -> verify SDR default, then toggle HDR simulation
    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await expect(page.locator('.lab-hdr-bar')).toContainText('SDR 1.0× [0, 1]');

    const simCheckbox = page.locator('.lab-hdr-bar input[type="checkbox"]');
    await simCheckbox.check();

    // Conservative 2.0× default (NOT 8.0×!) explicitly labeled as simulated on SDR
    await expect(page.locator('.lab-hdr-bar')).toContainText(
      'HDR 2.0× simulated (SDR display clips at 1.0×)'
    );
    await expect(page.locator('.lab-hdr-bar .badge-ok')).toContainText(
      /Disp peak (?:1\.(?:0[1-9]|[1-9]\d)|[2-9]\.\d{2})× SDR/,
      { timeout: 25_000 }
    );

    // Navigating to Readability Lab while HDR is enabled explicitly notes standardized SDR 1.0× trial stimuli
    await page.locator('.nav-link-pill', { hasText: 'read test' }).click();
    await expect(page.locator('.callout-info')).toContainText('Standardized SDR Experiment Stimuli (1.0×)');

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('preserves exact 1:1 448×336 Split Curtain geometry without shrinkage or page overflow on 390px mobile', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await page.getByRole('button', { name: /Simulated eye curtain/i }).click();
    await expect(page.locator('.home-curtain-wrap .split-stage')).toBeVisible();

    const homeSplit = await page.locator('.home-curtain-wrap .split-stage').evaluate((el) => {
      const rect = el.getBoundingClientRect();
      const frame = el.closest('.physical-canvas-frame');
      return {
        width: rect.width,
        height: rect.height,
        inScrollFrame: Boolean(frame),
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      };
    });
    expect(homeSplit.inScrollFrame).toBe(true);
    expect(homeSplit.width).toBeGreaterThanOrEqual(447.5);
    expect(homeSplit.height).toBeGreaterThanOrEqual(335.5);
    expect(homeSplit.scrollWidth).toBeLessThanOrEqual(homeSplit.innerWidth);

    // Optical Lab Split Curtain also stays exact 1:1 448×336 inside scroll container on 390px mobile
    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await expect(page.locator('.status-ready')).toBeVisible({ timeout: 20_000 });
    await page.getByRole('button', { name: /Split Curtain/i }).click();
    const labSplit = await page.locator('.split-section .split-stage').evaluate((el) => {
      const rect = el.getBoundingClientRect();
      const frame = el.closest('.physical-canvas-frame');
      return {
        width: rect.width,
        height: rect.height,
        inScrollFrame: Boolean(frame),
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      };
    });
    expect(labSplit.inScrollFrame).toBe(true);
    expect(labSplit.width).toBeGreaterThanOrEqual(447.5);
    expect(labSplit.height).toBeGreaterThanOrEqual(335.5);
    expect(labSplit.scrollWidth).toBeLessThanOrEqual(labSplit.innerWidth);

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('falls back cleanly to SDR 2D and resets radiance to 1.0× when HDR canvas presentation fails at runtime', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);

    // Simulate a browser that passes initial (dynamic-range: high) + WebGPU HDR probe,
    // then fails on the actual presentation frame (simulating GPU device/surface failure).
    await page.addInitScript(() => {
      const origMatchMedia = window.matchMedia.bind(window);
      window.matchMedia = ((q: string) => {
        if (q === '(dynamic-range: high)') {
          return {
            matches: true,
            media: q,
            onchange: null,
            addEventListener: () => {},
            removeEventListener: () => {},
            addListener: () => {},
            removeListener: () => {},
            dispatchEvent: () => false,
          } as unknown as MediaQueryList;
        }
        return origMatchMedia(q);
      }) as typeof window.matchMedia;

      let webgpuGetCtxCount = 0;
      let webgl2GetCtxCount = 0;
      const origGetContext = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (
        this: HTMLCanvasElement,
        type: string,
        opts?: unknown
      ) {
        if (type === 'webgpu') {
          webgpuGetCtxCount++;
          // First call is the offscreen capability probe inside detectHdrDisplayCapabilities()
          if (webgpuGetCtxCount === 1) {
            return {
              configure: () => {},
              getConfiguration: () => ({ toneMapping: { mode: 'extended' }, colorSpace: 'srgb-linear' }),
              getCurrentTexture: () => ({ createView: () => ({}), destroy: () => {} }),
              unconfigure: () => {},
            } as unknown as RenderingContext;
          }
          // Subsequent presentation canvas fails getCurrentTexture -> cascades to Tier-2 WebGL2 HDR!
          return {
            configure: () => {},
            getConfiguration: () => ({ toneMapping: { mode: 'extended' }, colorSpace: 'srgb-linear' }),
            getCurrentTexture: () => {
              throw new Error('Simulated WebGPU swapchain failure');
            },
            unconfigure: () => {},
          } as unknown as RenderingContext;
        }
        if (type === 'webgl2') {
          webgl2GetCtxCount++;
          // Allow initial capability probe; fail subsequent Tier-2 presentation canvas -> cascades to Tier-3 SDR 2D!
          if (webgl2GetCtxCount > 1) {
            return null;
          }
        }
        return origGetContext.call(this, type as '2d', opts as CanvasRenderingContext2DSettings);
      } as typeof HTMLCanvasElement.prototype.getContext;

      const fakeDevice = {
        createShaderModule: () => ({}),
        createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createBuffer: () => ({ destroy: () => {} }),
        createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
        createBindGroup: () => ({}),
        createCommandEncoder: () => ({
          beginRenderPass: () => ({
            setPipeline: () => {},
            setBindGroup: () => {},
            draw: () => {},
            end: () => {},
          }),
          finish: () => ({}),
        }),
        queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
      };
      Object.defineProperty(navigator, 'gpu', {
        configurable: true,
        value: {
          requestAdapter: async () => ({
            requestDevice: async () => fakeDevice,
          }),
        },
      });
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    // HdrCanvas fails WebGPU presentation -> falls back to sdr-2d -> App resets radiance to 1.0× SDR
    await expect(page.locator('.global-notice-wrap .callout-warn')).toContainText(
      'HDR fallback:',
      { timeout: 20_000 }
    );
    await expect(page.locator('.studio-hdr-sdr-note')).toContainText('SDR (1.0×)');
    const compCanvas = page.locator('.home-direct-pair canvas.physical-canvas-exact').nth(1);
    await expect(compCanvas).toHaveAttribute('data-hdr-backend', 'sdr-2d');

    // Verify the fallen-back 2D canvas actually painted non-blank pixels
    const hasInk = await compCanvas.evaluate((el) => {
      const c = el as HTMLCanvasElement;
      const ctx = c.getContext('2d');
      if (!ctx) return false;
      const data = ctx.getImageData(0, 0, c.width, c.height).data;
      let nonZero = 0;
      for (let i = 0; i < data.length; i += 64) {
        if (data[i] !== 0 || data[i + 1] !== 0 || data[i + 2] !== 0) nonZero++;
      }
      return nonZero > 50;
    });
    expect(hasInk).toBe(true);

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('recovers cleanly on late device.lost after multiple frames without stale effect closure drops', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);

    await page.addInitScript(() => {
      const origMatchMedia = window.matchMedia.bind(window);
      window.matchMedia = ((q: string) => {
        if (q === '(dynamic-range: high)') {
          return {
            matches: true,
            media: q,
            onchange: null,
            addEventListener: () => {},
            removeEventListener: () => {},
            addListener: () => {},
            removeListener: () => {},
            dispatchEvent: () => false,
          } as unknown as MediaQueryList;
        }
        return origMatchMedia(q);
      }) as typeof window.matchMedia;

      let triggerDeviceLost!: () => void;
      const lostPromise = new Promise<{ reason: string }>((resolve) => {
        triggerDeviceLost = () => resolve({ reason: 'destroyed' });
      });
      (window as unknown as { __triggerWebGpuLost: () => void }).__triggerWebGpuLost =
        triggerDeviceLost;

      let webgl2Count = 0;
      const origGetContext = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (
        this: HTMLCanvasElement,
        type: string,
        opts?: unknown
      ) {
        if (type === 'webgpu') {
          return {
            configure: () => {},
            getConfiguration: () => ({ toneMapping: { mode: 'extended' }, colorSpace: 'srgb-linear' }),
            getCurrentTexture: () => ({ createView: () => ({}), destroy: () => {} }),
            unconfigure: () => {},
          } as unknown as RenderingContext;
        }
        if (type === 'webgl2') {
          webgl2Count++;
          if (webgl2Count > 1) return null;
        }
        return origGetContext.call(this, type as '2d', opts as CanvasRenderingContext2DSettings);
      } as typeof HTMLCanvasElement.prototype.getContext;

      const scopes: string[] = [];
      const fakeDevice = {
        createShaderModule: () => ({}),
        createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createBuffer: () => ({ destroy: () => {} }),
        createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
        createBindGroup: () => ({}),
        createCommandEncoder: () => ({
          beginRenderPass: () => ({
            setPipeline: () => {},
            setBindGroup: () => {},
            draw: () => {},
            end: () => {},
          }),
          finish: () => ({}),
        }),
        queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
        pushErrorScope: (f: string) => {
          scopes.push(f);
        },
        popErrorScope: async () => {
          scopes.pop();
          return null;
        },
        lost: lostPromise,
      };
      Object.defineProperty(navigator, 'gpu', {
        configurable: true,
        value: {
          requestAdapter: async () => ({
            requestDevice: async () => fakeDevice,
          }),
        },
      });
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    const compCanvas = page.locator('.home-direct-pair canvas.physical-canvas-exact').nth(1);
    await expect(compCanvas).toHaveAttribute('data-hdr-backend', 'webgpu-hdr', { timeout: 25_000 });

    // Trigger a second frame (switching preset) so Frame 1's effect has already cleaned up!
    await page.locator('.feel-card', { hasText: 'Blurry phone up close' }).click();
    await expect(compCanvas).toHaveAttribute('data-hdr-backend', 'webgpu-hdr');
    await page.waitForTimeout(400);

    // Fire late device.lost AFTER Frame 1 cleanup -> MUST NOT be dropped by stale effect closure!
    await page.evaluate(() => {
      (window as unknown as { __triggerWebGpuLost: () => void }).__triggerWebGpuLost();
    });

    await expect(page.locator('.global-notice-wrap .callout-warn')).toContainText(
      'HDR fallback:',
      { timeout: 15_000 }
    );
    await expect(page.locator('.studio-hdr-sdr-note')).toContainText('SDR (1.0×)');
    await expect(compCanvas).toHaveAttribute('data-hdr-backend', 'sdr-2d');

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('recovers cleanly on async WebGPU validation error via popErrorScope and resets radiance to 1.0× SDR', async ({
    page,
  }) => {
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);

    await page.addInitScript(() => {
      const origMatchMedia = window.matchMedia.bind(window);
      window.matchMedia = ((q: string) => {
        if (q === '(dynamic-range: high)') {
          return {
            matches: true,
            media: q,
            onchange: null,
            addEventListener: () => {},
            removeEventListener: () => {},
            addListener: () => {},
            removeListener: () => {},
            dispatchEvent: () => false,
          } as unknown as MediaQueryList;
        }
        return origMatchMedia(q);
      }) as typeof window.matchMedia;

      let failValidation = false;
      (window as unknown as { __failWebGpuValidation: () => void }).__failWebGpuValidation = () => {
        failValidation = true;
      };

      let webgl2Count = 0;
      const origGetContext = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (
        this: HTMLCanvasElement,
        type: string,
        opts?: unknown
      ) {
        if (type === 'webgpu') {
          return {
            configure: () => {},
            getConfiguration: () => ({ toneMapping: { mode: 'extended' }, colorSpace: 'srgb-linear' }),
            getCurrentTexture: () => ({ createView: () => ({}), destroy: () => {} }),
            unconfigure: () => {},
          } as unknown as RenderingContext;
        }
        if (type === 'webgl2') {
          webgl2Count++;
          if (webgl2Count > 1) return null;
        }
        return origGetContext.call(this, type as '2d', opts as CanvasRenderingContext2DSettings);
      } as typeof HTMLCanvasElement.prototype.getContext;

      const scopes: string[] = [];
      const fakeDevice = {
        createShaderModule: () => ({}),
        createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        createBuffer: () => ({ destroy: () => {} }),
        createTexture: () => ({ createView: () => ({}), destroy: () => {} }),
        createBindGroup: () => ({}),
        createCommandEncoder: () => ({
          beginRenderPass: () => ({
            setPipeline: () => {},
            setBindGroup: () => {},
            draw: () => {},
            end: () => {},
          }),
          finish: () => ({}),
        }),
        queue: { writeBuffer: () => {}, writeTexture: () => {}, submit: () => {} },
        pushErrorScope: (f: string) => {
          scopes.push(f);
        },
        popErrorScope: async () => {
          const scope = scopes.pop();
          if (failValidation && scope === 'validation') {
            return { message: 'Simulated async WebGPU validation error' };
          }
          return null;
        },
      };
      Object.defineProperty(navigator, 'gpu', {
        configurable: true,
        value: {
          requestAdapter: async () => ({
            requestDevice: async () => fakeDevice,
          }),
        },
      });
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    const compCanvas = page.locator('.home-direct-pair canvas.physical-canvas-exact').nth(1);
    await expect(compCanvas).toHaveAttribute('data-hdr-backend', 'webgpu-hdr', { timeout: 25_000 });

    await page.evaluate(() => {
      (window as unknown as { __failWebGpuValidation: () => void }).__failWebGpuValidation();
    });
    // Trigger next frame render so popErrorScope() surfaces the async validation error
    await page.locator('.feel-card', { hasText: 'Blurry phone up close' }).click();

    await expect(page.locator('.global-notice-wrap .callout-warn')).toContainText(
      'HDR fallback:',
      { timeout: 15_000 }
    );
    await expect(page.locator('.studio-hdr-sdr-note')).toContainText('SDR (1.0×)');
    await expect(compCanvas).toHaveAttribute('data-hdr-backend', 'sdr-2d');

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('measures viewing distance with the flagged blind-spot check only on a calibrated screen and applies it', async ({
    page,
  }) => {
    // About 12 s of deliberate response delays plus two page loads: already ~54 s of the 60 s default on CI.
    test.setTimeout(120_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    // Without the flag the experimental check is absent
    await page.goto('/', { waitUntil: 'networkidle' });
    await expect(page.getByRole('button', { name: 'Measure my distance' })).toHaveCount(0);

    await page.goto('/?distanceCheck=1', { waitUntil: 'networkidle' });
    const measure = page.getByRole('button', { name: 'Measure my distance' });
    // Uncalibrated physical scale: measuring is disabled (it needs true centimetres)
    await expect(measure).toBeDisabled();
    const statusPill = page.locator('.scale-status-pill');
    await statusPill.click();
    await page.getByRole('button', { name: /Apply \d+ PPI/i }).click();
    await expect(statusPill).toHaveClass(/is-valid/);
    await page.locator('.nav-link-pill', { hasText: 'experience' }).click();
    await expect(measure).toBeEnabled();

    await measure.click();
    const dialog = page.getByRole('dialog', { name: 'Measure your viewing distance' });
    await expect(dialog).toBeVisible();
    await dialog.getByRole('button', { name: 'Start' }).click();
    // Five rounds, each answered after the same delay, give consistent blind-spot offsets
    for (let i = 0; i < 5; i++) {
      await expect(dialog.getByRole('button', { name: 'Gone' })).toBeVisible();
      await page.waitForTimeout(i === 0 ? 1500 : 2200);
      await page.keyboard.press('Space');
    }
    const use = dialog.getByRole('button', { name: /Use \d+ cm/ });
    await expect(use).toBeVisible();
    const label = (await use.textContent()) ?? '';
    const cm = Number(label.match(/(\d+) cm/)?.[1]);
    expect(cm).toBeGreaterThanOrEqual(20);
    expect(cm).toBeLessThanOrEqual(150);
    await use.click();
    await expect(dialog).toHaveCount(0);
    await expect(page.locator('.studio-slider', { hasText: 'Viewing distance' })).toContainText(`${cm} cm`);
  });
});
