import { defineConfig } from 'vitest/config'

export default defineConfig({
  // use relative URLs, so the app can be hosted in a subdirectory
  base: './',
  // the worker imports Python code from the root of the repository
  server: { fs: { allow: ['..'] } },
  optimizeDeps: { exclude: ['pyodide'] },
  worker: { format: 'es' },
  build: { target: 'es2023' },
  test: { include: ['tests/unit/**/*.test.ts'] },
})
