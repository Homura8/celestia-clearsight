import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2022',
    sourcemap: true,
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    // Numerical optics/ADMM tests run several FFT solves each; 2-core CI runners need more than the 5 s default.
    testTimeout: 30_000,
  },
});
