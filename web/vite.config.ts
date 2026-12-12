import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API runs separately:  uv run unde serve
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": { target: "http://127.0.0.1:8000", ws: true } } },
  build: { chunkSizeWarningLimit: 1500 },
});
