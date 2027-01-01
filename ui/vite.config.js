import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/query": "http://localhost:8000",
      "/retrieve": "http://localhost:8000",
      "/health": "http://localhost:8000",
      "/metrics": "http://localhost:8000"
    }
  }
});
