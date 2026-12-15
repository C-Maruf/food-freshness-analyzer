import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    // In dev, /api/* is forwarded to Flask so you don't need CORS locally.
    proxy: { "/api": "http://localhost:5000" },
  },
});
