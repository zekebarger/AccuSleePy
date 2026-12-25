// Trains classification models with ONNX Runtime. It doesn't have any features for this in
// browsers, so each training step is a graph that takes the model's current state and returns
// the new one.

import type { InferenceSession, Tensor } from 'onnxruntime-web/wasm'
import { download, type Runtime, type Weight } from './inference'
// This describes the training step. It was created by scripts/make_training_graph.py.
import graphURL from './training_step.onnx?url&inline'

export interface TrainingOptions {
  learningRate: number
  momentum: number
  /** how much each class contributes to the loss */
  classWeights: Float32Array
}

/** A model that's being trained */
export class Trainer {
  readonly #runtime: Runtime
  readonly #session: InferenceSession
  readonly #options: Record<string, Tensor>
  /** parameters, their velocities, and batch normalization statistics */
  #state: Record<string, Tensor>

  private constructor(
    runtime: Runtime,
    session: InferenceSession,
    parameters: Weight[],
    { learningRate, momentum, classWeights }: TrainingOptions,
  ) {
    this.#runtime = runtime
    this.#session = session
    const { Tensor } = runtime
    this.#options = {
      learning_rate: new Tensor('float32', [learningRate], []),
      momentum: new Tensor('float32', [momentum], []),
      class_weights: new Tensor('float32', classWeights),
    }
    this.#state = {}
    for (const [name, shape, values] of parameters) {
      this.#state[name] = new Tensor('float32', values, shape)
      const velocity = `${name}.velocity`
      if (session.inputNames.includes(velocity)) {
        this.#state[velocity] = new Tensor('float32', new Float32Array(values.length), shape)
      }
    }
  }

  /** @param parameters output of create_initial_parameters() in Python */
  static async create(
    runtime: Runtime,
    parameters: Weight[],
    options: TrainingOptions,
  ): Promise<Trainer> {
    const graph = new Uint8Array(await download(graphURL))
    const session = await runtime.InferenceSession.create(graph, { executionProviders: ['wasm'] })
    return new Trainer(runtime, session, parameters, options)
  }

  /**
   * Update the model using one batch of images.
   *
   * @param images one after another, by row
   * @param height number of rows in each image
   * @param labels class of each image
   * @returns the loss, from before the update
   */
  async step(images: Uint8Array, height: number, labels: Uint8Array): Promise<number> {
    const { Tensor } = this.#runtime
    const size = labels.length
    const width = images.length / (size * height)
    const output = await this.#session.run({
      images: new Tensor('uint8', images, [size, 1, height, width]),
      labels: new Tensor('int64', BigInt64Array.from(labels, BigInt), [size]),
      ...this.#options,
      ...this.#state,
    })
    this.#state = Object.fromEntries(
      Object.keys(this.#state).map((name) => [name, output[`${name}.new`]]),
    )
    return (output.loss.data as Float32Array)[0]
  }

  /** Get the parameters and batch normalization statistics. */
  get parameters(): Weight[] {
    return Object.entries(this.#state)
      .filter(([name]) => !name.endsWith('.velocity'))
      .map(([name, { dims, data }]) => [name, [...dims], data as Float32Array])
  }
}
