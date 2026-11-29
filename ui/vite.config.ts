import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Keep Vite's base and assetsDir aligned with the server's "/" and "/assets/*" routes.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    assetsDir: "assets",
    emptyOutDir: true,
  },
  server: {
    // `npm run dev` proxies API calls to a locally-running `ragrep serve` so the
    // SPA and the real server are same-origin during development.
    proxy: {
      "/search": "http://localhost:8080",
      "/knowledge": "http://localhost:8080",
      "/admin": "http://localhost:8080",
      "/metrics": "http://localhost:8080",
      "/ready": "http://localhost:8080",
    },
  },
});
