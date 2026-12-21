import { defineConfig, devices } from '@playwright/test'

const PORT = 4187

export default defineConfig({
  testDir: 'tests/e2e',
  fullyParallel: true,
  // each test loads its own copy of Python, which takes several seconds
  workers: 4,
  timeout: 60_000,
  expect: { timeout: 30_000 },
  use: { baseURL: `http://localhost:${PORT}/` },
  projects: [
    { name: 'chromium', use: devices['Desktop Chrome'] },
    { name: 'firefox', use: devices['Desktop Firefox'] },
    // About 0.5% of clicks in this version of WebKit have coordinates of NaN, even on
    // a blank page. This breaks Playwright's click(), so try again if that happens.
    { name: 'webkit', use: devices['Desktop Safari'], retries: 1 },
  ],
  // test the production build - run "npm run build" first
  webServer: {
    command: `npm run preview -- --port ${PORT} --strictPort`,
    port: PORT,
    reuseExistingServer: false,
  },
})
