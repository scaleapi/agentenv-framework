import { defineConfig, devices } from '@playwright/test';

// Factory starts the app and passes its address; every case keeps a screenshot as evidence.
export default defineConfig({
  testDir: '.',
  retries: 0,
  use: {
    baseURL: process.env.FACTORY_BROWSER_BASE_URL ?? 'http://localhost:3000',
    screenshot: 'on',
    viewport: { width: 1280, height: 800 },
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
});
