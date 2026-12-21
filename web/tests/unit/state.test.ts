import { describe, expect, it } from 'vitest'
import { getDigit } from '../../src/scoring'
import { centerRange, ScoringState } from '../../src/state'

const makeState = (nEpochs = 100) => new ScoringState(new Int8Array(nEpochs).fill(-1), 5)

describe('centerRange', () => {
  it.each([
    [50, 5, { left: 48, right: 52 }],
    [50, 4, { left: 48, right: 51 }],
    [1, 5, { left: 0, right: 4 }],
    [99, 5, { left: 95, right: 99 }],
    [50, 100, { left: 0, right: 99 }],
  ])('centers on epoch %i with %i shown', (epoch, count, expected) => {
    expect(centerRange(epoch, count, 100)).toEqual(expected)
  })
})

describe('ScoringState', () => {
  it('stays within the recording', () => {
    const state = makeState(10)
    state.step(-1)
    expect(state.epoch).toBe(0)
    for (let i = 0; i < 20; i++) state.step(1)
    expect(state.epoch).toBe(9)
    expect(state.detail).toEqual({ left: 5, right: 9 })
    state.jump(1000)
    expect(state.epoch).toBe(9)
  })

  it('keeps the current epoch centered in the detailed view', () => {
    const state = makeState()
    state.step(1)
    state.step(1)
    expect(state.detail).toEqual({ left: 0, right: 4 })
    state.step(1)
    expect(state.detail).toEqual({ left: 1, right: 5 })
  })

  it('zooms around the current epoch', () => {
    const state = makeState()
    state.jump(50)
    state.zoom(0.2)
    expect(state.overview).toEqual({ left: 40, right: 59 })
    state.zoom(0.01)
    expect(state.overview).toEqual({ left: 48, right: 52 })
    state.zoom(1000)
    expect(state.overview).toEqual({ left: 0, right: 99 })
  })

  it('accumulates small zoom events, like those from a trackpad', () => {
    const state = makeState()
    for (let i = 0; i < 100; i++) state.zoom(0.999)
    expect(state.overview.right - state.overview.left + 1).toBe(90)
  })

  it('scrolls the overview without changing its width', () => {
    const state = makeState()
    state.zoom(0.2)
    expect(state.overview).toEqual({ left: 0, right: 19 })
    for (let i = 0; i < 99; i++) {
      state.step(1)
      const { overview, detail } = state
      expect(overview.right - overview.left).toBe(19)
      expect(overview.left).toBeLessThanOrEqual(detail.left)
      expect(overview.right).toBeGreaterThanOrEqual(detail.right)
    }
    expect(state.overview.right).toBe(99)
    for (let i = 0; i < 99; i++) state.step(-1)
    expect(state.overview).toEqual({ left: 0, right: 19 })
  })

  it('keeps the zoom level when jumping', () => {
    const state = makeState()
    state.zoom(0.2)
    for (const epoch of [50, 51, 3, 98, 40]) {
      state.jump(epoch)
      expect(state.overview.right - state.overview.left).toBe(19)
    }
  })

  it('tracks changes to labels', () => {
    const state = makeState()
    state.setLabel(2)
    state.setLabel(2)
    expect(state.labelVersion).toBe(1)
    expect(state.labels[0]).toBe(2)
  })

  it('handles recordings shorter than the detailed view', () => {
    const state = makeState(3)
    state.step(1)
    state.zoom(0.5)
    expect(state.detail).toEqual({ left: 0, right: 2 })
    expect(state.overview).toEqual({ left: 0, right: 2 })
  })
})

describe('getDigit', () => {
  it.each([
    ['1', 'Digit1', false, 1],
    ['1', 'Numpad1', false, 1],
    ['&', 'Digit1', false, 1], // French keyboard
    ['!', 'Digit1', true, null],
    ['End', 'Numpad1', false, null],
    ['a', 'KeyA', false, null],
  ])('interprets key %s from %s (shift: %s)', (key, code, shiftKey, expected) => {
    expect(getDigit({ key, code, shiftKey })).toBe(expected)
  })
})
