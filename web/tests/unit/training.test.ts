import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { beforeAll, describe, expect, it } from 'vitest'
import { createEngine, type Weight } from '../../src/worker/inference'
import { Trainer } from '../../src/worker/training'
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

describe('training', () => {
  it('changes the model in the same way as PyTorch', async () => {
    const trainer = await Trainer.create(runtime, initial, options)
    for (const { images, labels, loss } of fixture.batches) {
      expect(await trainer.step(decode(images), height, decode(labels))).toBeCloseTo(loss, 4)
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
    await trainer.step(decode(images), height, decode(labels))
    expect(initial.map(([, , values]) => values)).toEqual(before)
  })
})
