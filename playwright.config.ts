import { defineConfig } from '@playwright/test';
import fs from 'node:fs';

const macChromePath = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const useLocalMacChrome = !process.env.CI && fs.existsSync(macChromePath);

export default defineConfig({
  testDir: './tests/e2e',
  timeout: 45_000,
  expect: {
    timeout: 15_000,
  },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: 'http://127.0.0.1:4173',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    launchOptions: {
      executablePath: useLocalMacChrome ? macChromePath : undefined,
      // Enable real WebGPU compute on macOS Metal locally and SwiftShader Vulkan on Linux CI
      // so automated Playwright parity tests actually execute and enforce WebGPU vs. CPU verification.
      args: useLocalMacChrome
        ? ['--use-gl=angle', '--use-angle=metal', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist']
        : [
            '--enable-unsafe-webgpu',
            '--use-gl=angle',
            '--use-angle=swiftshader',
            '--enable-features=Vulkan',
            '--use-vulkan=swiftshader',
            '--ignore-gpu-blocklist',
          ],
    },
  },
  webServer: {
    command: 'npm run preview -- --port 4173 --host 127.0.0.1 --strictPort',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: !process.env.CI,
    timeout: 30_000,
  },
});
