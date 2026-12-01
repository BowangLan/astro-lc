import tailwindcss from "@tailwindcss/vite";
import { tanstackRouter } from "@tanstack/router-plugin/vite";
import react from "@vitejs/plugin-react";
import { readFileSync } from "node:fs";
import { fileURLToPath, URL } from "node:url";
import { defineConfig, loadEnv } from "vite";
import type { Plugin } from "vite";

function numericalLicenseNotices(): Plugin {
  return {
    name: "numerical-license-notices",
    apply: "build",
    generateBundle() {
      const notices = [
        ["Lightkurve — MIT License", "correctors/pldcorrector/LICENSE"],
        ["NumPy — BSD License", "correctors/pldcorrector/NUMPY_LICENSE"],
        ["fbpca — BSD License", "correctors/pldcorrector/FBPCA_LICENSE"],
        ["LAPACK — BSD License", "correctors/pldcorrector/LAPACK_LICENSE"],
        ["SciPy / MINPACK — BSD License", "correctors/sffcorrector/SCIPY_LICENSE"],
        ["Astropy — BSD License", "correctors/sffcorrector/ASTROPY_LICENSE"],
      ].map(
        ([title, filename]) =>
          `${title}\n\n${readFileSync(new URL("./src/lib/" + filename, import.meta.url), "utf8")}`,
      );
      notices.push(
        readFileSync(
          new URL("../../packages/astro-wasm/generated/third-party-notices.txt", import.meta.url),
          "utf8",
        ),
      );
      this.emitFile({
        type: "asset",
        fileName: "pld-third-party-notices.txt",
        source: notices.join("\n\n"),
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  const { API_PROXY_TARGET = "http://127.0.0.1:8000" } = loadEnv(mode, ".", "API_PROXY_TARGET");

  const proxy = {
    "/api/search/": API_PROXY_TARGET,
    "^/(hello|docs|openapi\\.json)(?:\\?|$)": API_PROXY_TARGET,
  };

  return {
    cacheDir: process.env.ASTRO_BROWSER_TEST === "1" ? "../../.cache/vite-browser" : undefined,
    plugins: [
      tanstackRouter({ target: "react", autoCodeSplitting: true }),
      react(),
      tailwindcss(),
      numericalLicenseNotices(),
    ],
    resolve: {
      alias: {
        "@": fileURLToPath(new URL("./src", import.meta.url)),
      },
    },
    server: { port: 5180, strictPort: true, proxy },
    preview: { port: 4173, strictPort: true, proxy },
  };
});
