// Runs classification models with ONNX Runtime. Its WebAssembly file is only downloaded when
// someone opens a model, since it's large (about 4 MB, compressed) and isn't needed for manual
// scoring.

import wasmURL from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import type { InferenceSession, Tensor } from 'onnxruntime-web/wasm'
// This describes the layers of the model. It was created by scripts/make_model_graph.py.
import graphURL from './ssann.onnx?url&inline'

export type Runtime = typeof import('onnxruntime-web/wasm')

export type Weight = [name: string, shape: number[], values: Float32Array]

/** Number of epochs to process at once */
export const BATCH_SIZE = 256

interface Engine {
  runtime: Runtime
  session: InferenceSession
}

export async function download(url: string): Promise<ArrayBuffer> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`HTTP status ${response.status}`)
  return response.arrayBuffer()
}

/** @param wasm contents of ONNX Runtime's WebAssembly file */
export async function createEngine(wasm: ArrayBuffer): Promise<Engine> {
  const runtime = await import('onnxruntime-web/wasm')
  const { env, InferenceSession } = runtime
  // using more threads requires HTTP headers that GitHub Pages can't send
  env.wasm.numThreads = 1
  env.wasm.wasmBinary = wasm
  const session = await InferenceSession.create(new Uint8Array(await download(graphURL)), {
    executionProviders: ['wasm'],
  })
  return { runtime, session }
}

/** null if ONNX Runtime hasn't started to load, or if it failed to */
let enginePromise: Promise<Engine> | null = null

/** Get ONNX Runtime, downloading it if necessary. */
export function getEngine(): Promise<Engine> {
  if (!enginePromise) {
    // ONNX Runtime can download this file, but if that fails, it won't ever try again
    enginePromise = download(wasmURL).then(createEngine)
    enginePromise.catch(() => {
      // try again next time
      enginePromise = null
    })
  }
  return enginePromise
}

/** A model that can score recordings */
export class ClassificationModel {
  readonly #engine: Engine
  readonly #epochsPerImage: number
  readonly #weights: Record<string, Tensor>

  constructor(engine: Engine, epochsPerImage: number, weights: Weight[]) {
    this.#engine = engine
    this.#epochsPerImage = epochsPerImage
    const { Tensor } = engine.runtime
    this.#weights = Object.fromEntries(
      weights.map(([name, shape, values]) => [name, new Tensor('float32', values, shape)]),
    )
  }

  /**
   * Run the model on a batch of images.
   *
   * @param images one after another, by row
   * @param height number of rows in each image
   * @returns the model's output: [image 0 class 0, image 0 class 1, ...]
   */
  async classify(images: Float32Array, height: number): Promise<Float32Array> {
    const { runtime, session } = this.#engine
    const width = this.#epochsPerImage
    const size = images.length / (height * width)
    const { logits } = await session.run({
      images: new runtime.Tensor('float32', images, [size, 1, height, width]),
      ...this.#weights,
    })
    return logits.data as Float32Array
  }

  /**
   * Run the model on every epoch in a recording.
   *
   * @param image output of format_img() in Python, by row. It includes padding, so it's wider
   *   than the number of epochs in the recording.
   * @param height number of rows
   * @returns the model's output: [epoch 0 class 0, epoch 0 class 1, ...]
   */
  async run(
    image: Uint8Array,
    height: number,
    onProgress: (fraction: number) => void = () => {},
  ): Promise<Float32Array<ArrayBuffer>> {
    const width = this.#epochsPerImage
    const imageWidth = image.length / height
    const nEpochs = imageWidth - width + 1
    let output = new Float32Array()
    for (let start = 0; start < nEpochs; start += BATCH_SIZE) {
      const size = Math.min(BATCH_SIZE, nEpochs - start)
      const batch = new Float32Array(size * height * width)
      let i = 0
      for (let epoch = start; epoch < start + size; epoch++) {
        for (let row = 0; row < height; row++) {
          const offset = row * imageWidth + epoch
          for (let column = 0; column < width; column++) batch[i++] = image[offset + column]
        }
      }
      const logits = await this.classify(batch, height)
      const nClasses = logits.length / size
      if (start === 0) output = new Float32Array(nEpochs * nClasses)
      output.set(logits, start * nClasses)
      onProgress((start + size) / nEpochs)
    }
    return output
  }
}
