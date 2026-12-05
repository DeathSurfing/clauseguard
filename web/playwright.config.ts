import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  timeout: 120_000,
  expect: { timeout: 30_000 },
  reporter: [["list"]],
  use: {
    baseURL: "http://localhost:3000",
    channel: "chrome",
    headless: true,
    trace: "retain-on-failure",
  },
  webServer: [
    {
      command: "cargo run -p clauseguard-runner",
      cwd: "..",
      url: "http://127.0.0.1:8080/health",
      reuseExistingServer: true,
      timeout: 180_000,
      env: {
        BIND_ADDR: "127.0.0.1:8080",
        MODEL_BACKEND: "fake",
        MODEL_REQUIRED: "false",
        RUST_LOG: "warn",
      },
    },
    {
      command: "npm run dev -- --port 3000",
      url: "http://localhost:3000",
      reuseExistingServer: true,
      timeout: 120_000,
      env: { NEXT_PUBLIC_USE_MOCK: "false" },
    },
  ],
});
