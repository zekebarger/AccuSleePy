// Put Pyodide and the Python packages we need in public/pyodide, so that the
// app is served entirely from its own origin and works without a CDN.
import { createHash } from 'node:crypto'
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const PACKAGES = ['numpy', 'scipy']
const RUNTIME_FILES = [
  'pyodide.asm.mjs',
  'pyodide.asm.wasm',
  'python_stdlib.zip',
  'pyodide-lock.json',
]

const root = fileURLToPath(new URL('..', import.meta.url))
const source = join(root, 'node_modules', 'pyodide')
const target = join(root, 'public', 'pyodide')

const { version } = JSON.parse(await readFile(join(source, 'package.json'), 'utf8'))
const lock = JSON.parse(await readFile(join(source, 'pyodide-lock.json'), 'utf8'))

/** Add a package's dependencies to the set of packages to download. */
function addWithDependencies(name, names = new Set()) {
  if (!names.has(name)) {
    names.add(name)
    for (const dependency of lock.packages[name].depends) {
      addWithDependencies(dependency, names)
    }
  }
  return names
}

async function hasExpectedHash(path, sha256) {
  try {
    return (
      createHash('sha256')
        .update(await readFile(path))
        .digest('hex') === sha256
    )
  } catch {
    return false
  }
}

async function download(name) {
  const { file_name: fileName, sha256 } = lock.packages[name]
  const path = join(target, fileName)
  if (await hasExpectedHash(path, sha256)) return

  const url = `https://cdn.jsdelivr.net/pyodide/v${version}/full/${fileName}`
  console.log(`Downloading ${url}`)
  const response = await fetch(url)
  if (!response.ok) throw new Error(`${url}: HTTP status ${response.status}`)
  const data = Buffer.from(await response.arrayBuffer())
  if (createHash('sha256').update(data).digest('hex') !== sha256) {
    throw new Error(`${url} does not match the hash in pyodide-lock.json`)
  }
  await writeFile(path, data)
}

await mkdir(target, { recursive: true })
const packages = new Set(PACKAGES.flatMap((name) => [...addWithDependencies(name)]))
await Promise.all([
  ...RUNTIME_FILES.map((file) => copyFile(join(source, file), join(target, file))),
  ...[...packages].map(download),
])
