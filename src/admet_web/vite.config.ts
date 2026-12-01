import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

const localApi = 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/libraries': localApi,
      '/jobs': localApi,
      '/health': localApi,
      '/version': localApi,
      '/curated-endpoints': localApi,
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
