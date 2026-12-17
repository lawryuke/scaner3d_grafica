import { defineConfig } from "vite";

// El servidor de la interfaz reenvía HTTP y SSE al procesador (proxy). Así el
// navegador guarda la cookie privada de sus trabajos en su propio origen,
// también en Android.
const target = process.env.NUBE_API_URL || "http://127.0.0.1:8080";
const listener = {
  host: process.env.NUBE_CLIENTE_HOST || "127.0.0.1",
  port: Number(process.env.NUBE_CLIENTE_PUERTO || 5173),
  strictPort: true,
  // Nombres extra por los que se entra (dominio del VPS, nombre de Tailscale),
  // separados por comas. Las direcciones IP se aceptan siempre.
  allowedHosts: (process.env.NUBE_CLIENTE_DOMINIOS || "").split(",").filter(Boolean),
  proxy: Object.fromEntries(
    ["/health", "/jobs", "/demo"].map(path => [path, { target, changeOrigin: true }]),
  ),
};
export default defineConfig({ server: listener, preview: listener });
