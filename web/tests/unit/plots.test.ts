import { describe, expect, it } from 'vitest'
import { countDecimals, formatTime, truncate } from '../../src/plots/canvas'
import { getStateColor, palette, setPalette } from '../../src/plots/colors'
import { drawLabels } from '../../src/plots/labels'
import { createLevels, viewAsLog } from '../../src/plots/spectrogram'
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

describe('viewAsLog', () => {
  it('is close to a logarithm', () => {
    const data = Float32Array.from({ length: 1000 }, (_, i) => 1e-3 * 1.03 ** i)
    const logs = viewAsLog(data)
    data.forEach((value, i) => {
      // these are the sizes of the parts of a 32-bit floating point number
      expect(Math.abs(logs[i] / 2 ** 23 - 127 - Math.log2(value))).toBeLessThan(0.09)
      if (i > 0) expect(logs[i]).toBeGreaterThan(logs[i - 1])
    })
  })

  it('puts 0 below every other number', () => {
    const [zero, small] = viewAsLog(Float32Array.of(0, 1e-30))
    expect(zero).toBeLessThan(small)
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

describe('drawLabels', () => {
  /** Get the shapes that are drawn, as [color, x, y, width, height], after the background. */
  const draw = (labels: number[], width: number) => {
    const shapes: unknown[] = []
    const context = {
      fillStyle: '',
      fillRect: (...rect: number[]) => shapes.push([context.fillStyle, ...rect]),
      strokeRect: () => {},
      fillText: () => {},
      measureText: () => ({ width: 0 }),
    }
    const states = [1, 2].map((digit) => ({
      name: `State ${digit}`,
      digit,
      is_scored: true,
      frequency: 0.5,
    }))
    drawLabels(
      context as unknown as CanvasRenderingContext2D,
      { x: 0, y: 0, width, height: 40 },
      { left: 1, right: labels.length - 1 }, // skip the first one
      Int8Array.from(labels),
      states,
      1,
    )
    return shapes.slice(1)
  }

  it('uses a row for each brain state, with the first one at the bottom', () => {
    expect(draw([2, 1, 1, 2, -1], 40)).toEqual([
      [palette.undefined, 30, 0, 10, 40],
      [getStateColor(1), 0, 20, 20, 20],
      [getStateColor(2), 20, 0, 10, 20],
    ])
  })

  it('shows every brain state in a column with multiple epochs', () => {
    expect(draw([1, 1, 2, 1, 1], 2)).toEqual([
      [getStateColor(1), 0, 20, 2, 20],
      [getStateColor(2), 0, 0, 1, 20],
    ])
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
