import { test, expect, Page } from '@playwright/test';

async function attachErrorCollectors(page: Page) {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('pageerror', (err) => {
    pageErrors.push(err.message);
  });
  return { consoleErrors, pageErrors };
}

test.describe('Celestia ClearSight WebGPU & HDR Parity Suite', () => {
  test('enforces live WebGL2 GPU, WebGL2 HDR row-mapping & 14-case WebGPU parity self-tests including HDR, HiDPI, identity, Legibility ADMM/RT & fellow-eye', async ({
    page,
  }) => {
    // CI runs WebGPU on SwiftShader (software Vulkan): the 14 sequential GPU+CPU parity cases take ~2-3 min
    // there (~4 s on real hardware). Only the time budget is generous; every parity tolerance stays strict.
    test.setTimeout(330_000);
    const { consoleErrors, pageErrors } = await attachErrorCollectors(page);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/', { waitUntil: 'networkidle' });

    await page.locator('.nav-link-pill', { hasText: 'optical lab' }).click();
    await expect(page.locator('.status-ready')).toBeVisible({ timeout: 25_000 });

    await page.getByRole('button', { name: /Live WebGL2 GPU/i }).click();
    // Default algorithm is ClearSight Legibility → the live shader must run the achromatic Legibility-RT kernel
    await expect(page.locator('.webgl-live-kernel')).toContainText(/Legibility-RT (1[5-9]|2[0-9])×/);
    await page.getByRole('button', { name: /Run GPU & Canvas Parity Self-Test/i }).click();

    await expect(page.locator('.callout-ok')).toContainText('ALL PASSED', { timeout: 25_000 });
    await expect(page.locator('.callout-ok')).toContainText('Strength=0 max err: 0/255');
    await expect(page.locator('.callout-ok')).toContainText(/WebGL2 HDR row-map:\s*PASS/);

    // Strictly enforce WebGPU parity verification (NO silent skip when WebGPU is unavailable!)
    await expect(page.locator('.callout-ok')).toContainText('WebGPU Compute vs. CPU Reference', {
      timeout: 270_000,
    });
    const parityText = (await page.locator('.callout-ok').textContent()) ?? '';
    expect(parityText).not.toContain('Not available in this browser');
    expect(parityText).not.toContain('MISMATCH');
    expect(parityText).toContain('ALL PASSED');
    expect(parityText).toContain('CSF-ADMM HDR 4×');
    expect(parityText).toContain('CSF-ADMM HiDPI 2×');
    expect(parityText).toContain('CSF-ADMM Strength 0 Identity: disp err 0/255');
    expect(parityText).toContain('TV-ADMM SDR 1× + Diagnostics');
    expect(parityText).toContain('RT-FIR Asymmetric Coma HiDPI 2×');
    expect(parityText).toContain('Legibility ADMM ±0.125 D Ensemble 1×');
    expect(parityText).toContain('Legibility ADMM HiDPI 2×');
    expect(parityText).toContain('Legibility ADMM Dark Page HiDPI 2× (background lift)');
    expect(parityText).toContain('Legibility ADMM HDR 2× (low strength blend)');
    expect(parityText).toContain('Legibility-RT Polychromatic ±0.25 D Ensemble 1×');
    expect(parityText).toContain('Fellow-Eye Anisometropia (Mismatched FFT)');
    expect(parityText).toContain('diag OK');

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
