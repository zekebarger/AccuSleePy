// Trains classification models with ONNX Runtime. It doesn't have any features for this in
// browsers, so each training step is a graph that takes the model's current state and returns
// the new one.

import type { InferenceSession, Tensor } from 'onnxruntime-web/wasm'
import type { Hyperparameters } from '../config'
import { download, type Runtime, type Weight } from './inference'
import type { TrainingRecording } from './protocol'
// This describes the training step. It was created by scripts/make_training_graph.py.
import graphURL from './training_step.onnx?url&inline'

export interface TrainingOptions {
  learningRate: number
  momentum: number
  /** how much each class contributes to the loss */
  classWeights: Float32Array
}

interface Batch {
  /** one after another, by row */
  images: Uint8Array
  /** class of each image */
  classes: Uint8Array
}

/** Images of every epoch that can be used for training, from every recording */
export class TrainingImages {
  /** number of rows in each image */
  readonly height: number
  /** class of each image */
  readonly classes: Uint8Array
  readonly #width: number
  readonly #recordings: TrainingRecording[]
  /** where each image comes from */
  readonly #sources: { recording: Uint32Array; epoch: Uint32Array }

  constructor(recordings: TrainingRecording[], epochsPerImage: number) {
    this.#recordings = recordings
    this.#width = epochsPerImage
    // Some sampling rates produce one more row than others. If there's a mixture, leave it out.
    // The last few rows are all the same.
    this.height = Math.min(...recordings.map(({ height }) => height))
    const classes: number[] = []
    const recording: number[] = []
    const epoch: number[] = []
    recordings.forEach((source, i) => {
      source.classes.forEach((label, j) => {
        if (label < 0) return
        classes.push(label)
        recording.push(i)
        epoch.push(j)
      })
    })
    this.classes = Uint8Array.from(classes)
    this.#sources = { recording: Uint32Array.from(recording), epoch: Uint32Array.from(epoch) }
  }

  /** Create a batch, given the positions of images in the list of classes. */
  getBatch(indices: Uint32Array): Batch {
    const { height } = this
    const width = this.#width
    const images = new Uint8Array(indices.length * height * width)
    let position = 0
    for (const index of indices) {
      const { image, height: imageHeight } = this.#recordings[this.#sources.recording[index]]
      const imageWidth = image.length / imageHeight
      // the recording's image has padding, so this epoch will be in the center
      const column = this.#sources.epoch[index]
      for (let row = 0; row < height; row++) {
        const start = row * imageWidth + column
        images.set(image.subarray(start, start + width), position)
        position += width
      }
    }
    return { images, classes: Uint8Array.from(indices, (index) => this.classes[index]) }
  }
}

/** Put values in a random order. This changes the original array. */
function shuffle(values: Uint32Array): Uint32Array {
  for (let i = values.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    const value = values[i]
    values[i] = values[j]
    values[j] = value
  }
  return values
}

/** Randomly divide images into the ones used for training, and for calibration. */
export function splitImages(nImages: number, calibrationFraction: number) {
  const indices = shuffle(Uint32Array.from({ length: nImages }, (_, i) => i))
  const nCalibration = Math.round(nImages * calibrationFraction)
  return { calibration: indices.slice(0, nCalibration), training: indices.slice(nCalibration) }
}

/** Compensate for some classes being less common than others. */
export function getClassWeights(classes: Uint8Array, nClasses: number): Float32Array {
  const counts = new Float32Array(nClasses)
  for (const label of classes) counts[label]++
  if (counts.includes(0)) {
    throw new Error("There aren't enough labels to train a model. Add more recordings.")
  }
  return counts.map((count) => classes.length / count)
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
   * @param height number of rows in each image
   * @returns the loss, from before the update
   */
  async step({ images, classes }: Batch, height: number): Promise<number> {
    const { Tensor } = this.#runtime
    const size = classes.length
    const width = images.length / (size * height)
    const output = await this.#session.run({
      images: new Tensor('uint8', images, [size, 1, height, width]),
      labels: new Tensor('int64', BigInt64Array.from(classes, BigInt), [size]),
      ...this.#options,
      ...this.#state,
    })
    this.#state = Object.fromEntries(
      Object.keys(this.#state).map((name) => [name, output[`${name}.new`]]),
    )
    return (output.loss.data as Float32Array)[0]
  }

  /**
   * Go through the images several times, in a different order each time.
   *
   * @param indices which images to use
   * @param afterStep called with the proportion of the work that's done. If this throws an
   *   error, training stops.
   * @returns number of steps
   */
  async train(
    images: TrainingImages,
    indices: Uint32Array,
    { batch_size: batchSize, training_epochs: nPasses }: Hyperparameters,
    afterStep: (fraction: number) => Promise<void>,
  ): Promise<number> {
    const nSteps = nPasses * Math.ceil(indices.length / batchSize)
    let step = 0
    for (let pass = 0; pass < nPasses; pass++) {
      const order = shuffle(indices.slice())
      for (let start = 0; start < order.length; start += batchSize) {
        const batch = images.getBatch(order.subarray(start, start + batchSize))
        const loss = await this.step(batch, images.height)
        if (!Number.isFinite(loss)) {
          throw new Error(
            'Training failed, since the model became unstable. Use a lower learning rate.',
          )
        }
        await afterStep(++step / nSteps)
      }
    }
    return nSteps
  }

  /** Get the parameters and batch normalization statistics. */
  get parameters(): Weight[] {
    return Object.entries(this.#state)
      .filter(([name]) => !name.endsWith('.velocity'))
      .map(([name, { dims, data }]) => [name, [...dims], data as Float32Array])
  }
}
