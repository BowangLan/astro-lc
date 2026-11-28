import tailwindcss from "@tailwindcss/vite";
import { tanstackRouter } from "@tanstack/router-plugin/vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath, URL } from "node:url";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const { API_PROXY_TARGET = "http://127.0.0.1:8000" } = loadEnv(mode, ".", "API_PROXY_TARGET");

  const proxy = {
    "/api/search/": API_PROXY_TARGET,
    "^/(hello|docs|openapi\\.json)(?:\\?|$)": API_PROXY_TARGET,
  };

  return {
    plugins: [tanstackRouter({ target: "react", autoCodeSplitting: true }), react(), tailwindcss()],
    resolve: {
      alias: {
        "@": fileURLToPath(new URL("./src", import.meta.url)),
      },
    },
    server: { port: 5180, strictPort: true, proxy },
    preview: { port: 4173, strictPort: true, proxy },
  };
});
