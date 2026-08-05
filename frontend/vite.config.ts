import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

/**
 * Vite configuration.
 *
 * The dev server proxies `/api` and `/ws` to the FastAPI backend so the browser
 * only ever talks to one origin. That sidesteps CORS entirely in development
 * and mirrors the production setup, where nginx proxies the same two paths.
 */
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const backend = env.VITE_BACKEND_URL || 'http://localhost:8000'

  return {
    plugins: [react(), tailwindcss()],
    server: {
      port: 5173,
      host: true, // listen on 0.0.0.0 so the app is reachable from other devices
      proxy: {
        '/api': { target: backend, changeOrigin: true },
        '/ws': { target: backend, ws: true, changeOrigin: true },
      },
    },
    preview: { port: 4173 },
    build: {
      outDir: 'dist',
      sourcemap: mode !== 'production',
      rollupOptions: {
        output: {
          // Split React out of the app bundle so it stays cached across deploys.
          manualChunks: { react: ['react', 'react-dom'] },
        },
      },
    },
  }
})
