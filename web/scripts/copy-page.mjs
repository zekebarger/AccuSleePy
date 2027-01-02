// Copy the page from dist/ into the Python package, so that it's included when the package is
// built. This leaves out what only the hosted app uses, which is most of it.
import { cp, rm, stat } from 'node:fs/promises'
import { join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

// Python does what most of these are for, and the sample recording is for trying the hosted app
const HOSTED_ONLY = [/^pyodide$/, /^sample$/, /^assets\/ort-.*\.wasm$/, /^assets\/worker-.*\.js$/]

const root = fileURLToPath(new URL('..', import.meta.url))
const source = join(root, 'dist')
const target = join(root, '..', 'accusleepy', 'window', 'page')

await stat(join(source, 'index.html')) // this fails if the page wasn't built
await rm(target, { recursive: true, force: true })
await cp(source, target, {
  recursive: true,
  filter: (path) => {
    const name = relative(source, path).split(sep).join('/')
    return !HOSTED_ONLY.some((pattern) => pattern.test(name))
  },
})
console.log(`Copied the page to ${target}`)
