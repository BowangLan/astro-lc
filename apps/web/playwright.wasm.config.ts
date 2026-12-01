import { defineConfig } from "@playwright/test";
import base from "./playwright.config";

export default defineConfig({
  ...base,
  testMatch: "**/rust-wasm-production.spec.ts",
  testIgnore: [],
  outputDir: "../../artifacts/wasm-production/results",
  reporter: [
    ["list"],
    ["html", { outputFolder: "../../artifacts/wasm-production/report", open: "never" }],
  ],
  use: { ...base.use, baseURL: "http://127.0.0.1:5182" },
  webServer: {
    command: "bun run preview --host 127.0.0.1 --port 5182",
    url: "http://127.0.0.1:5182",
    reuseExistingServer: false,
    timeout: 30_000,
  },
});
