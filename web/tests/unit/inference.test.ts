import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { beforeAll, describe, expect, it } from 'vitest'
import { ClassificationModel, createEngine, type Weight } from '../../src/worker/inference'
// created by scripts/make_test_model.py
import fixture from '../fixtures/model.json'

const decode = (text: string) => Uint8Array.from(Buffer.from(text, 'base64'))
const decodeFloats = (text: string) => new Float32Array(decode(text).buffer)
const image = decode(fixture.image)
const expected = decodeFloats(fixture.logits)
const weights = fixture.weights.map(
  ([name, shape, values]) => [name, shape, decodeFloats(values as string)] as Weight,
)
const IMAGE_HEIGHT = image.length / (expected.length / 3 + fixture.epochsPerImage - 1)

let engine: Awaited<ReturnType<typeof createEngine>>

beforeAll(async () => {
  const path = createRequire(import.meta.url).resolve('onnxruntime-web/ort-wasm-simd-threaded.wasm')
  engine = await createEngine(new Uint8Array(await readFile(path)).buffer)
})

describe('classification models', () => {
  it('have the same output as PyTorch', async () => {
    const model = new ClassificationModel(engine, fixture.epochsPerImage, weights)
    const progress: number[] = []
    const output = await model.run(image, IMAGE_HEIGHT, (fraction) => progress.push(fraction))
    expect(output.length).toBe(expected.length)
    const differences = output.map((value, i) => Math.abs(value - expected[i]))
    expect(Math.max(...differences)).toBeLessThan(1e-4)
    // the epochs don't fit in one batch
    expect(progress).toEqual([256 / 300, 1])
  })

  it('fail if the images have the wrong width', async () => {
    const model = new ClassificationModel(engine, 17, weights)
    await expect(model.run(new Uint8Array(IMAGE_HEIGHT * 17), IMAGE_HEIGHT)).rejects.toThrow()
  })
})
