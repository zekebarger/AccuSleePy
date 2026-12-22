import { describe, expect, it } from 'vitest'
import { countDecimals, formatTime, truncate } from '../../src/plots/canvas'
import { getStateColor, palette, setPalette } from '../../src/plots/colors'
import { createLevels } from '../../src/plots/spectrogram'
import { decimateForDisplay } from '../../src/plots/trace'

describe('decimateForDisplay', () => {
  it("doesn't change signals with few samples", () => {
    expect(decimateForDisplay(Float32Array.from([1, 2, 3]), 1)).toBeNull()
  })

  it('keeps the extremes of each column', () => {
    const signal = Float32Array.from([0, 5, -1, 0, 2, 3, 9, 1])
    const { min, max } = decimateForDisplay(signal, 2)!
    expect([...min]).toEqual([-1, 1])
    expect([...max]).toEqual([5, 9])
  })

  it('includes every sample if columns have different sizes', () => {
    for (let position = 0; position < 103; position++) {
      const signal = new Float32Array(103)
      signal[position] = 1
      expect(Math.max(...decimateForDisplay(signal, 10)!.max)).toBe(1)
    }
  })
})

describe('createLevels', () => {
  it('averages pairs of columns', () => {
    // 2 frequencies, 513 epochs
    const data = Float32Array.from({ length: 513 * 2 }, (_, i) => i)
    const levels = createLevels(data, 2)
    expect(levels.map(({ nColumns }) => nColumns)).toEqual([513, 257, 129])
    expect([...levels[1].data.slice(0, 4)]).toEqual([1, 2, 5, 6])
    // the last column has nothing to be averaged with
    expect([...levels[1].data.slice(-2)]).toEqual([1024, 1025])
  })
})

describe('getStateColor', () => {
  /** Get the difference between the largest and smallest channel, which is low for grays. */
  const getColorfulness = (color: string) => {
    const channels = [1, 3, 5].map((i) => Number.parseInt(color.slice(i, i + 2), 16))
    return Math.max(...channels) - Math.min(...channels)
  }

  it('only uses gray for undefined epochs', () => {
    const colors = Array.from({ length: 10 }, (_, digit) => getStateColor(digit))
    expect(new Set(colors).size).toBe(10)
    expect(Math.min(...colors.map(getColorfulness))).toBeGreaterThan(50)
    for (const isDark of [true, false]) {
      setPalette(isDark)
      expect(getColorfulness(palette.undefined)).toBeLessThan(20)
    }
  })
})

describe('time formatting', () => {
  it('formats times', () => {
    expect(formatTime(0)).toBe('00:00:00')
    expect(formatTime(3662.5, 1)).toBe('01:01:02.5')
    expect(formatTime(59.999, 1)).toBe('00:01:00.0')
    expect(formatTime(172797.5, 2)).toBe('47:59:57.50')
  })

  it('uses as few decimals as possible', () => {
    expect([4, 2.5, 2.2, 1.25].map(countDecimals)).toEqual([0, 1, 1, 2])
  })
})

describe('truncate', () => {
  // pretend that every character has the same width
  const measure = (text: string) => text.length

  it('only shortens text that is too long', () => {
    expect(truncate('Wake', 4, measure)).toBe('Wake')
    expect(truncate('Transition to REM', 12, measure)).toBe('Transition…')
    expect(truncate('Wake', 0, measure)).toBe('W…')
  })
})
