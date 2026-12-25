import { defineConfig } from 'vitest/config'

export default defineConfig({
  // use relative URLs, so the app can be hosted in a subdirectory
  base: './',
  // the worker imports Python code from the root of the repository
  server: { fs: { allow: ['..'] } },
  optimizeDeps: { exclude: ['pyodide'] },
  worker: {
    format: 'es',
    // Put all of the worker's code in one file. Otherwise, ONNX Runtime's file imports
    // something from the worker's file, which makes Safari run the worker a second time.
    rolldownOptions: { output: { codeSplitting: false } },
  },
  build: { target: 'es2023' },
  test: { include: ['tests/unit/**/*.test.ts'] },
})
