import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { createEngine, type Weight } from '../../src/worker/inference'
import type { TrainingRecording } from '../../src/worker/protocol'
import { getClassWeights, splitImages, Trainer, TrainingImages } from '../../src/worker/training'
// created by scripts/make_training_fixture.py
import fixture from '../fixtures/training.json'

const decode = (text: string) => Uint8Array.from(Buffer.from(text, 'base64'))
const decodeAll = (parameters: (string | number[])[][]) =>
  parameters.map(
    ([name, shape, values]) =>
      [name, shape, new Float32Array(decode(values as string).buffer)] as Weight,
  )
const initial = decodeAll(fixture.initial)
const trained = decodeAll(fixture.trained)
const { height, learningRate, momentum } = fixture
const options = { learningRate, momentum, classWeights: Float32Array.from(fixture.classWeights) }

/** Get the size of a list of numbers, as a vector. */
const norm = (values: Float32Array) => Math.hypot(...values)

let runtime: Awaited<ReturnType<typeof createEngine>>['runtime']

beforeAll(async () => {
  const path = createRequire(import.meta.url).resolve('onnxruntime-web/ort-wasm-simd-threaded.wasm')
  runtime = (await createEngine(new Uint8Array(await readFile(path)).buffer)).runtime
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('training', () => {
  it('changes the model in the same way as PyTorch', async () => {
    const trainer = await Trainer.create(runtime, initial, options)
    for (const { images, labels, loss } of fixture.batches) {
      const batch = { images: decode(images), classes: decode(labels) }
      expect(await trainer.step(batch, height)).toBeCloseTo(loss, 4)
    }

    const result = trainer.parameters
    expect(result.map(([name]) => name)).toEqual(trained.map(([name]) => name))
    trained.forEach(([name, , expected], i) => {
      const change = norm(expected.map((value, j) => value - initial[i][2][j]))
      const error = norm(expected.map((value, j) => value - result[i][2][j]))
      if (/^conv\d\.bias$/.test(name)) {
        // batch normalization cancels these out, so they should never change
        expect(error, name).toBeLessThan(1e-6)
      } else {
        expect(change, name).toBeGreaterThan(1e-3)
        expect(error / change, name).toBeLessThan(1e-3)
      }
    })
  })

  it('does not change the original parameters', async () => {
    const before = initial.map(([, , values]) => values.slice())
    const trainer = await Trainer.create(runtime, initial, options)
    const [{ images, labels }] = fixture.batches
    await trainer.step({ images: decode(images), classes: decode(labels) }, height)
    expect(initial.map(([, , values]) => values)).toEqual(before)
  })

  /** Create images where a class is easy to recognize. */
  function makeImages(nEpochs: number): TrainingImages {
    const width = nEpochs + 8
    const classes = Int8Array.from({ length: nEpochs }, (_, i) => Math.floor(i / 10) % 3)
    const image = new Uint8Array(height * width)
    for (let i = 0; i < image.length; i++) {
      const row = Math.floor(i / width)
      const epoch = Math.min(Math.max((i % width) - 4, 0), nEpochs - 1)
      image[i] = (Math.floor(row / 60) === classes[epoch] ? 160 : 60) + ((i * 7919) % 40)
    }
    return new TrainingImages([{ image, height, classes, warnings: [] }], 9)
  }
  const hyperparameters = { batch_size: 16, training_epochs: 4, learning_rate: 0, momentum: 0 }

  it('uses every image in each pass, and improves the model', async () => {
    // Use the same order every time. With some orders, the loss of the last batch is still high.
    let seed = 1
    vi.spyOn(Math, 'random').mockImplementation(() => {
      seed = (seed * 16807) % 2147483647
      return seed / 2147483647
    })
    const trainer = await Trainer.create(runtime, initial, options)
    const images = makeImages(100)
    const indices = Uint32Array.from({ length: 90 }, (_, i) => i)
    const getBatch = vi.spyOn(images, 'getBatch')
    const step = vi.spyOn(trainer, 'step')
    const progress: number[] = []
    const nSteps = await trainer.train(images, indices, hyperparameters, async (fraction) => {
      progress.push(fraction)
    })

    expect(nSteps).toBe(24)
    expect(progress).toEqual(Array.from({ length: 24 }, (_, i) => (i + 1) / 24))
    const passes = [0, 6, 12, 18].map((start) =>
      getBatch.mock.calls.slice(start, start + 6).flatMap(([batch]) => [...batch]),
    )
    for (const pass of passes) {
      expect(pass).not.toEqual([...indices])
      expect(pass.toSorted((a, b) => a - b)).toEqual([...indices])
    }
    expect(passes[0]).not.toEqual(passes[1])
    const losses = await Promise.all(step.mock.results.map(({ value }) => value as Promise<number>))
    expect(losses.at(-1)).toBeLessThan(losses[0] / 5)
  })

  it('stops if it was canceled', async () => {
    const trainer = await Trainer.create(runtime, initial, options)
    const step = vi.spyOn(trainer, 'step')
    const images = makeImages(50)
    const training = trainer.train(images, new Uint32Array(50), hyperparameters, async (done) => {
      if (done > 0.2) throw new Error('canceled')
    })
    await expect(training).rejects.toThrow('canceled')
    expect(step).toHaveBeenCalledTimes(4)
  })

  it('explains what to do if the learning rate is too high', async () => {
    const trainer = await Trainer.create(runtime, initial, { ...options, learningRate: 1e20 })
    const training = trainer.train(
      makeImages(50),
      Uint32Array.from({ length: 50 }, (_, i) => i),
      hyperparameters,
      async () => {},
    )
    await expect(training).rejects.toThrow('lower learning rate')
  })
})

describe('training images', () => {
  /** Create a recording where each value depends on its position: 10 * row + column + start */
  function makeRecording(rows: number, classes: number[], start = 0): TrainingRecording {
    const width = classes.length + 2
    const image = Uint8Array.from(
      { length: rows * width },
      (_, i) => start + 10 * Math.floor(i / width) + (i % width),
    )
    return { image, height: rows, classes: Int8Array.from(classes), warnings: [] }
  }

  it('come from every recording, and only include epochs with labels', () => {
    const images = new TrainingImages(
      [makeRecording(2, [0, -1, 1]), makeRecording(2, [-1, 2], 100)],
      3,
    )
    expect(images.height).toBe(2)
    expect([...images.classes]).toEqual([0, 1, 2])
    const batch = images.getBatch(Uint32Array.of(2, 0, 1))
    expect([...batch.classes]).toEqual([2, 0, 1])
    expect([...batch.images]).toEqual(
      [
        [101, 102, 103, 111, 112, 113],
        [0, 1, 2, 10, 11, 12],
        [2, 3, 4, 12, 13, 14],
      ].flat(),
    )
  })

  it('have the same height, even if the sampling rates were different', () => {
    const images = new TrainingImages([makeRecording(3, [0]), makeRecording(2, [1], 100)], 3)
    expect(images.height).toBe(2)
    expect([...images.getBatch(Uint32Array.of(0, 1)).images]).toEqual(
      [
        [0, 1, 2, 10, 11, 12],
        [100, 101, 102, 110, 111, 112],
      ].flat(),
    )
  })

  it('are randomly divided into two sets', () => {
    const { training, calibration } = splitImages(1000, 0.15)
    expect([training.length, calibration.length]).toEqual([850, 150])
    expect(new Set([...training, ...calibration]).size).toBe(1000)
    // these should come from the whole recording
    expect(Math.min(...calibration)).toBeLessThan(100)
    expect(Math.max(...calibration)).toBeGreaterThan(900)
    expect(splitImages(10, 0).calibration).toHaveLength(0)
  })

  it('have weights that compensate for how common each class is', () => {
    expect([...getClassWeights(Uint8Array.of(0, 1, 1, 1), 2)]).toEqual([4, Math.fround(4 / 3)])
    expect(() => getClassWeights(Uint8Array.of(0, 2), 3)).toThrow("aren't enough labels")
  })
})
