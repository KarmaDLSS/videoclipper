import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/upload": "http://localhost:8000",
      "/tasks": "http://localhost:8000",
      "/videos": "http://localhost:8000",
      "/search": "http://localhost:8000",
      "/health": "http://localhost:8000"
    }
  }
});
