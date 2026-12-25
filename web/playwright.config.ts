import { defineConfig } from "@playwright/test";

/**
 * The suite runs against a dedicated fake-model API and its own web server, so
 * a real-model demo on :8080/:3000 never changes the test outcome.
 */
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 30_000 },
  reporter: [["list"]],
  use: {
    baseURL: "http://localhost:3100",
    channel: "chrome",
    headless: true,
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: "cargo run -p clauseguard-runner",
      cwd: "..",
      url: "http://127.0.0.1:18080/health",
      reuseExistingServer: false,
      timeout: 180_000,
      env: {
        BIND_ADDR: "127.0.0.1:18080",
        MODEL_BACKEND: "fake",
        MODEL_REQUIRED: "false",
        RUST_LOG: "warn",
      },
    },
    {
      command: "npm run dev -- --port 3100",
      url: "http://localhost:3100",
      reuseExistingServer: false,
      timeout: 120_000,
      env: {
        NEXT_PUBLIC_USE_MOCK: "false",
        // The tests decide per page whether the browser has WebGPU.
        NEXT_PUBLIC_LOCAL_INFERENCE: "true",
        API_ORIGIN: "http://127.0.0.1:18080",
      },
    },
  ],
});
