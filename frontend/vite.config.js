import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// During development the API runs on :8000; Vite proxies /api and /static to it.
const API = process.env.VITE_API_TARGET || 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': API,
      '/static': API,
    },
  },
})
