import { defineConfig, devices } from '@playwright/test'

const CI = Boolean(process.env.CI)
const PORT = 4187
// GitHub Pages hosts the app in a subdirectory, so test it in one
const BASE = '/AccuSleePy/'

export default defineConfig({
  testDir: 'tests/e2e',
  fullyParallel: true,
  // Each test loads its own copy of Python, which takes several seconds. GitHub's
  // computers are slower, especially with WebKit, so do less at once and wait longer.
  workers: CI ? 2 : 4,
  timeout: CI ? 120_000 : 60_000,
  expect: { timeout: CI ? 60_000 : 30_000 },
  use: { baseURL: `http://localhost:${PORT}${BASE}` },
  projects: [
    { name: 'chromium', use: devices['Desktop Chrome'] },
    { name: 'firefox', use: devices['Desktop Firefox'] },
    // About 0.5% of clicks in this version of WebKit have coordinates of NaN, even on
    // a blank page. This breaks Playwright's click(), so try again if that happens.
    { name: 'webkit', use: devices['Desktop Safari'], retries: 1 },
  ],
  // test the production build - run "npm run build" first
  webServer: {
    command: `npm run preview -- --port ${PORT} --strictPort --base ${BASE}`,
    port: PORT,
    reuseExistingServer: false,
  },
})
