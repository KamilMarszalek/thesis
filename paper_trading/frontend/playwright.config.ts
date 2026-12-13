import { defineConfig, devices } from '@playwright/test'

// End-to-end tests run the real backend (synthetic market replayed through the orchestrator,
// served read-only) and the Vite dev server, in the locally installed Chrome (no browser download).
const API_PORT = 8020
const WEB_PORT = 5190
const python =
  process.env.PT_PYTHON ?? (process.platform === 'win32' ? '.venv\\Scripts\\python.exe' : '.venv/bin/python')

export default defineConfig({
  testDir: './e2e',
  timeout: 30_000,
  fullyParallel: false,
  reporter: [['list']],
  use: {
    baseURL: `http://127.0.0.1:${WEB_PORT}`,
    channel: process.env.PW_CHANNEL ?? 'chrome',
    viewport: { width: 1440, height: 900 },
    locale: 'pl-PL',
    timezoneId: 'Europe/Warsaw', // the UI must still show UTC
    colorScheme: 'dark',
    trace: 'retain-on-failure',
  },
  projects: [
    {
      name: 'chrome',
      use: {
        ...devices['Desktop Chrome'],
        channel: process.env.PW_CHANNEL ?? 'chrome',
        viewport: { width: 1440, height: 900 },
      },
    },
  ],
  webServer: [
    {
      command: `${python} -W ignore -m tests.e2e_server --port ${API_PORT}`,
      cwd: '../backend',
      url: `http://127.0.0.1:${API_PORT}/health`,
      timeout: 120_000,
      reuseExistingServer: false,
      stdout: 'pipe',
    },
    {
      command: `npx vite build && npx vite preview --host 127.0.0.1 --port ${WEB_PORT} --strictPort --bypass-lock`,
      url: `http://127.0.0.1:${WEB_PORT}`,
      env: { PT_BACKEND_URL: `http://127.0.0.1:${API_PORT}` },
      timeout: 180_000,
      reuseExistingServer: false,
    },
  ],
})
