// Trains a model in a web worker, like the app would. See run.mjs.
import * as ort from '/ort/ort.wasm.min.mjs'

ort.env.wasm.numThreads = 1 // GitHub Pages can't send the headers that threads need
ort.env.wasm.wasmPaths = '/ort/'

const get = async (name) => {
  const response = await fetch(`/data/${name}`)
  if (!response.ok) throw new Error(`${name}: ${response.status}`)
  return response
}
const getJSON = async (name) => (await get(name)).json()
const getBytes = async (name) => (await get(name)).arrayBuffer()

const scalar = (value) => new ort.Tensor('float32', Float32Array.of(value), [])

function toTensors(state) {
  return Object.fromEntries(
    Object.entries(state).map(([name, { shape, data }]) => [
      name,
      new ort.Tensor('float32', Float32Array.from(data), shape),
    ]),
  )
}

const fromTensors = (state) =>
  Object.fromEntries(
    Object.entries(state).map(([name, { dims, data }]) => [
      name,
      { shape: [...dims], data: Array.from(data) },
    ]),
  )

self.onmessage = async ({ data: { mode, seed, nSteps } }) => {
  try {
    self.postMessage({ result: await run(mode, seed, nSteps) })
  } catch (error) {
    self.postMessage({ error: String(error?.stack ?? error) })
  }
}

async function run(mode, seed, nSteps) {
  const manifest = await getJSON('manifest.json')
  const [images, labels, order, graph] = await Promise.all([
    getBytes('images.bin').then((buffer) => new Uint8Array(buffer)),
    getBytes('labels.bin').then((buffer) => new Uint8Array(buffer)),
    getBytes(`order${seed}.bin`).then((buffer) => new Uint32Array(buffer)),
    getBytes('training_step.onnx').then((buffer) => new Uint8Array(buffer)),
  ])
  const { height, epochsPerImage: width, batchSize } = manifest
  const recordings = []
  let offset = 0
  let firstEpoch = 0
  for (const imageWidth of manifest.recordingWidths) {
    recordings.push({ offset, imageWidth, firstEpoch })
    offset += imageWidth * height
    firstEpoch += imageWidth - width + 1
  }
  const nImages = labels.length
  const stepsPerPass = Math.ceil(nImages / batchSize)
  const session = await ort.InferenceSession.create(graph, { executionProviders: ['wasm'] })
  const constants = {
    class_weights: new ort.Tensor('float32', Float32Array.from(manifest.classWeights)),
    learning_rate: scalar(manifest.learningRate),
    momentum: scalar(manifest.momentum),
  }

  function getBatch(step) {
    const start = Math.floor(step / stepsPerPass) * nImages + (step % stepsPerPass) * batchSize
    const end = Math.min(start + batchSize, (Math.floor(step / stepsPerPass) + 1) * nImages)
    const size = end - start
    const batch = new Uint8Array(size * height * width)
    const batchLabels = new BigInt64Array(size)
    let i = 0
    for (let j = 0; j < size; j++) {
      const index = order[start + j]
      batchLabels[j] = BigInt(labels[index])
      const recording = recordings.findLast((r) => r.firstEpoch <= index)
      const column = recording.offset + index - recording.firstEpoch
      for (let row = 0; row < height; row++) {
        const position = column + row * recording.imageWidth
        for (let k = 0; k < width; k++) batch[i++] = images[position + k]
      }
    }
    return {
      images: new ort.Tensor('uint8', batch, [size, 1, height, width]),
      labels: new ort.Tensor('int64', batchLabels, [size]),
    }
  }

  async function takeStep(state, step) {
    const output = await session.run({ ...constants, ...getBatch(step), ...state })
    const newState = Object.fromEntries(
      Object.keys(state).map((name) => [name, output[`${name}.new`]]),
    )
    return { state: newState, loss: output.loss.data[0] }
  }

  if (mode === 'check') {
    const results = {}
    for (const step of manifest.checkedSteps) {
      const before = toTensors(await getJSON(`before${step}.json`))
      const { state, loss } = await takeStep(before, step)
      results[step] = { loss, state: fromTensors(state) }
    }
    return results
  }

  let state = toTensors(await getJSON(`initial${seed}.json`))
  const losses = []
  const total = nSteps ?? stepsPerPass * manifest.passes
  const warmUp = 10
  let start = performance.now()
  for (let step = 0; step < total; step++) {
    if (step === warmUp) start = performance.now()
    const result = await takeStep(state, step)
    state = result.state
    losses.push(result.loss)
  }
  const milliseconds = (performance.now() - start) / (total - warmUp)
  return { milliseconds, losses, state: fromTensors(state) }
}
