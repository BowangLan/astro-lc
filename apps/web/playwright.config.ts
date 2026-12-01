import { defineConfig } from "@playwright/test";

// A separate port avoids changing a developer's existing Studio session.
const baseURL = process.env.ASTRO_BROWSER_BASE_URL ?? "http://127.0.0.1:5181";
export default defineConfig({
  testDir: "./browser-tests",
  testIgnore: "**/rust-wasm-production.spec.ts",
  outputDir: "../../artifacts/browser-debug/results",
  reporter: [
    ["list"],
    ["html", { outputFolder: "../../artifacts/browser-debug/report", open: "never" }],
  ],
  timeout: 60_000,
  expect: { timeout: 20_000 },
  workers: 1,
  fullyParallel: false,
  forbidOnly: Boolean(process.env.CI),
  use: {
    baseURL,
    browserName: "chromium",
    viewport: { width: 1440, height: 1100 },
    trace: "on",
    screenshot: "only-on-failure",
  },
  webServer: process.env.ASTRO_BROWSER_BASE_URL
    ? undefined
    : {
        command: "bun run dev --host 127.0.0.1 --port 5181 --bypass-lock",
        env: {
          ASTRO_BROWSER_TEST: "1",
          VITE_ASTRO_BIN_IMPLEMENTATION: process.env.VITE_ASTRO_BIN_IMPLEMENTATION ?? "typescript",
        },
        url: baseURL,
        reuseExistingServer: !process.env.CI,
        timeout: 30_000,
      },
});
