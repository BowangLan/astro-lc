import tailwindcss from "@tailwindcss/vite";
import { tanstackRouter } from "@tanstack/router-plugin/vite";
import react from "@vitejs/plugin-react";
import { readFileSync } from "node:fs";
import { fileURLToPath, URL } from "node:url";
import { defineConfig, loadEnv } from "vite";
import type { Plugin } from "vite";

function pldLicenseNotices(): Plugin {
  return {
    name: "pld-license-notices",
    apply: "build",
    generateBundle() {
      const directory = "./src/lib/correctors/pldcorrector/";
      const notices = [
        ["Lightkurve — MIT License", "LICENSE"],
        ["NumPy — BSD License", "NUMPY_LICENSE"],
      ].map(
        ([title, filename]) =>
          `${title}\n\n${readFileSync(new URL(directory + filename, import.meta.url), "utf8")}`,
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
    plugins: [
      tanstackRouter({ target: "react", autoCodeSplitting: true }),
      react(),
      tailwindcss(),
      pldLicenseNotices(),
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
