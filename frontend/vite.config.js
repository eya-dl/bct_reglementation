import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// En développement, /api est relayé vers l'API FastAPI (uvicorn api:app --port 8000) :
// le navigateur ne parle qu'à une seule origine, comme derrière nginx en production.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: process.env.API_URL || "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
  test: { environment: "node" },
});
