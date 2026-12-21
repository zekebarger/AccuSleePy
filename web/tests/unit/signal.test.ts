import { describe, expect, it } from 'vitest'
import { BLOCK_SIZE, ChunkedSignal, getDisplayScale } from '../../src/signal'

function makeSignal(length: number): ChunkedSignal {
  const signal = new ChunkedSignal()
  // add pieces that don't line up with the blocks
  for (let start = 0; start < length; start += 700_001) {
    const size = Math.min(700_001, length - start)
    signal.append(Float32Array.from({ length: size }, (_, i) => start + i))
  }
  return signal
}

describe('ChunkedSignal', () => {
  const length = 2 * BLOCK_SIZE + 5
  const signal = makeSignal(length)

  it.each([
    [0, 3],
    [BLOCK_SIZE - 2, BLOCK_SIZE],
    [BLOCK_SIZE, BLOCK_SIZE + 2],
    [BLOCK_SIZE - 2, BLOCK_SIZE + 2],
    [BLOCK_SIZE - 1, length],
    [7, 7],
  ])('reads samples %i to %i', (start, stop) => {
    const values = signal.read(start, stop)
    expect(values.length).toBe(stop - start)
    expect(values.every((value, i) => value === start + i)).toBe(true)
  })

  it('rejects ranges that are out of bounds', () => {
    expect(() => signal.read(-1, 2)).toThrow(RangeError)
    expect(() => signal.read(0, length + 1)).toThrow(RangeError)
  })

  it('iterates over every sample', () => {
    const lengths = [...signal.chunks()].map((chunk) => chunk.length)
    expect(lengths).toEqual([BLOCK_SIZE, BLOCK_SIZE, 5])
  })

  it('can be shortened, then lengthened', () => {
    const resized = makeSignal(BLOCK_SIZE + 5)
    resized.resize(BLOCK_SIZE - 1)
    expect(resized.length).toBe(BLOCK_SIZE - 1)
    expect(resized.blocks.length).toBe(1)
    resized.resize(BLOCK_SIZE + 2)
    const last = BLOCK_SIZE - 2
    expect([...resized.read(last - 1, last + 4)]).toEqual([last - 1, last, last, last, last])
  })

  it('can discard samples that are no longer needed', () => {
    const partial = makeSignal(length)
    partial.discardBefore(BLOCK_SIZE + 3)
    expect(partial.blocks.map((block) => block.length)).toEqual([0, BLOCK_SIZE, BLOCK_SIZE])
    expect(partial.read(BLOCK_SIZE + 3, BLOCK_SIZE + 4)[0]).toBe(BLOCK_SIZE + 3)
  })
})

describe('getDisplayScale', () => {
  it('matches the desktop app', () => {
    // see transform_eeg_emg() in accusleepy/gui/manual_scoring.py
    const values = Float32Array.from({ length: 10_000 }, (_, i) => 50 + ((i * 7919) % 10_000) / 100)
    values[5] = 1e5 // an artifact shouldn't make the result less precise
    const signal = new ChunkedSignal()
    signal.append(values)
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length
    const sorted = values.map((value) => Math.abs(value - mean)).sort()

    const { center, scale } = getDisplayScale(signal)
    expect(center).toBeCloseTo(mean, 3)
    expect(1 / scale / 2.2).toBeCloseTo(sorted[9800], 0)
  })

  it('handles flat signals', () => {
    const signal = new ChunkedSignal()
    signal.append(new Float32Array(100).fill(3))
    expect(getDisplayScale(signal)).toEqual({ center: 3, scale: 1 })
  })
})
