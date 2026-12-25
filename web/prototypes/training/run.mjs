// Runs the training prototype in a browser, and saves the results.
//
// Usage: node run.mjs DATA_FOLDER BROWSER check|time|train [SEED]
//
// "check" compares single steps, "time" does a few hundred steps, and "train" does all of them.
import { createReadStream, existsSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { dirname, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import playwright from '@playwright/test'

const [dataFolder, browserName, mode, seed = '0'] = process.argv.slice(2)
const here = dirname(fileURLToPath(import.meta.url))
const folders = {
  data: dataFolder,
  ort: join(here, '../../node_modules/onnxruntime-web/dist'),
  code: here,
}
const TYPES = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm' }

const server = createServer((request, response) => {
  if (request.url === '/') {
    response.setHeader('Content-Type', 'text/html')
    response.end('<!doctype html><title>Training</title>')
    return
  }
  const [, folder, name] = request.url.split('/')
  const path = folders[folder] && join(folders[folder], name)
  if (!path || !existsSync(path)) {
    response.statusCode = 404
    response.end()
    return
  }
  response.setHeader('Content-Type', TYPES[extname(path)] ?? 'application/octet-stream')
  createReadStream(path).pipe(response)
})
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))

const browser = await playwright[browserName].launch()
try {
  const page = await browser.newPage()
  page.on('console', (message) => console.log(message.text()))
  await page.goto(`http://127.0.0.1:${server.address().port}/`)
  const { result, error } = await page.evaluate(
    (message) =>
      new Promise((resolve) => {
        const worker = new Worker('/code/worker.js', { type: 'module' })
        worker.onmessage = ({ data }) => resolve(data)
        worker.onerror = (event) => resolve({ error: event.message || 'worker failed to start' })
        worker.postMessage(message)
      }),
    { mode, seed: Number(seed), nSteps: mode === 'time' ? 310 : undefined },
  )
  if (error) throw new Error(error)
  writeFileSync(join(dataFolder, `${browserName}_${mode}${seed}.json`), JSON.stringify(result))
  const speed = result.milliseconds && `${result.milliseconds.toFixed(1)} ms per step`
  console.log(browserName, mode, seed, speed ?? 'done')
} finally {
  await browser.close()
  server.close()
}
