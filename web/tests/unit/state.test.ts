import { describe, expect, it } from 'vitest'
import { centerRange, ScoringState, UNDO_LIMIT } from '../../src/state'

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
    expect(state.overview).toEqual({ left: 40, right: 60 })
    state.zoom(0.01)
    expect(state.overview).toEqual({ left: 48, right: 52 })
    state.zoom(1000)
    expect(state.overview).toEqual({ left: 0, right: 99 })
  })

  it('accumulates small zoom events, like those from a trackpad', () => {
    const state = makeState()
    for (let i = 0; i < 100; i++) state.zoom(0.999)
    expect(state.overview.right - state.overview.left + 1).toBe(91)
  })

  /**
   * Zoom slowly, tracking how far across the overview an epoch is. This leaves out
   * when the whole recording is visible, since the epoch can't be centered then.
   */
  function getPositionsWhileZooming(epoch: number, nEpochs: number, factors: number[]): number[] {
    const state = new ScoringState(new Int8Array(nEpochs), 5)
    state.jump(epoch)
    return factors.flatMap((factor) => {
      state.zoom(factor)
      const { left, right } = state.overview
      const count = right - left + 1
      return count < nEpochs ? [(epoch + 0.5 - left) / count] : []
    })
  }
  const zoomIn = Array<number>(500).fill(0.99)
  const zoomOut = Array<number>(500).fill(1 / 0.99)

  it.each([100, 101])('keeps the current epoch still while zooming (%i epochs)', (nEpochs) => {
    const positions = getPositionsWhileZooming(50, nEpochs, [...zoomIn, ...zoomOut])
    expect(positions.length).toBeGreaterThan(700)
    expect(new Set(positions)).toEqual(new Set([0.5]))
  })

  it.each([10, 90])('moves epoch %i in one direction while zooming in', (epoch) => {
    const positions = getPositionsWhileZooming(epoch, 100, zoomIn)
    const distances = positions.map((position) => Math.abs(position - 0.5))
    expect(distances).toEqual(distances.toSorted((a, b) => b - a))
    expect(distances.at(-1)).toBe(0)
  })

  it('scrolls the overview without changing its width', () => {
    const state = makeState()
    state.zoom(0.2)
    expect(state.overview).toEqual({ left: 0, right: 20 })
    for (let i = 0; i < 99; i++) {
      state.step(1)
      const { overview, detail } = state
      expect(overview.right - overview.left).toBe(20)
      expect(overview.left).toBeLessThanOrEqual(detail.left)
      expect(overview.right).toBeGreaterThanOrEqual(detail.right)
    }
    expect(state.overview.right).toBe(99)
    for (let i = 0; i < 99; i++) state.step(-1)
    expect(state.overview).toEqual({ left: 0, right: 20 })
  })

  it('keeps the zoom level when jumping', () => {
    const state = makeState()
    state.zoom(0.2)
    for (const epoch of [50, 51, 3, 98, 40]) {
      state.jump(epoch)
      expect(state.overview.right - state.overview.left).toBe(20)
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

describe('history', () => {
  it('undoes and redoes changes, and goes to where they happened', () => {
    const state = makeState()
    state.setLabel(1)
    state.jump(50)
    state.setLabelRange({ left: 40, right: 60 }, 2)
    state.jump(99)

    expect(state.undo()).toBe(true)
    expect(state.epoch).toBe(40)
    expect([...state.labels]).toEqual([1, ...Array(99).fill(-1)])
    expect(state.undo()).toBe(true)
    expect(state.epoch).toBe(0)
    expect(state.labels.every((label) => label === -1)).toBe(true)
    expect(state.undo()).toBe(false)

    expect(state.redo()).toBe(true)
    expect(state.redo()).toBe(true)
    expect(state.redo()).toBe(false)
    expect([...state.labels.slice(39, 62)]).toEqual([-1, ...Array(21).fill(2), -1])
  })

  it("can't redo after a new change", () => {
    const state = makeState()
    state.setLabel(1)
    state.undo()
    state.setLabel(2)
    expect(state.canRedo).toBe(false)
    state.undo()
    expect(state.labels[0]).toBe(-1)
  })

  it('ignores changes that have no effect', () => {
    const state = makeState()
    state.setLabel(1)
    state.undo()
    state.setLabel(-1)
    expect(state.canUndo).toBe(false)
    expect(state.canRedo).toBe(true)
  })

  it('has a limit', () => {
    const state = makeState()
    for (let i = 0; i < UNDO_LIMIT + 5; i++) state.setLabel(i % 2)
    let count = 0
    while (state.undo()) count++
    expect(count).toBe(UNDO_LIMIT)
    expect(state.labels[0]).toBe(0)
  })
})

describe('unsaved changes', () => {
  it('compares labels to the ones that were saved', () => {
    const state = makeState()
    expect(state.hasUnsavedChanges).toBe(false)
    state.setLabelRange({ left: 0, right: 9 }, 1)
    expect(state.hasUnsavedChanges).toBe(true)
    state.undo()
    expect(state.hasUnsavedChanges).toBe(false)
    state.redo()
    state.markSaved(state.labels.slice(), null)
    expect(state.hasUnsavedChanges).toBe(false)
    state.undo()
    expect(state.hasUnsavedChanges).toBe(true)
  })

  it('includes changes made while saving', () => {
    const state = makeState()
    state.setLabel(1)
    const snapshot = state.labels.slice()
    state.setLabel(2)
    state.markSaved(snapshot, null)
    expect(state.hasUnsavedChanges).toBe(true)
    state.setLabel(1)
    expect(state.hasUnsavedChanges).toBe(false)
  })

  it('agrees with a full comparison after random changes', () => {
    const state = makeState()
    let saved = state.labels.slice()
    let seed = 1
    const random = (max: number) => {
      seed = (seed * 48271) % 2147483647
      return seed % max
    }
    for (let i = 0; i < 3000; i++) {
      const action = random(10)
      if (action < 2) state.undo()
      else if (action < 3) state.redo()
      else if (action < 4) {
        saved = state.labels.slice()
        state.markSaved(saved, null)
      } else {
        const left = random(100)
        const right = Math.min(left + random(4), 99)
        state.setLabelRange({ left, right }, random(2))
      }
      expect(state.hasUnsavedChanges).toBe(state.labels.some((label, j) => label !== saved[j]))
    }
  })

  it('treats restored labels as a change', () => {
    const state = makeState(3)
    state.replaceLabels(Int8Array.of(1, 2, 3), null)
    expect(state.hasUnsavedChanges).toBe(true)
    state.undo()
    expect([...state.labels]).toEqual([-1, -1, -1])
    expect(() => state.replaceLabels(new Int8Array(4), null)).toThrow()
  })
})

describe('confidence scores', () => {
  const labels = Int8Array.of(1, 2, 3)
  const scores = Float64Array.of(0.5, 0.75, 1)

  it('are replaced along with the labels, without changing the current epoch', () => {
    const state = makeState(3)
    state.jump(2)
    state.replaceLabels(labels, scores)
    expect(state.confidence).toBe(scores)
    state.setLabel(1)
    expect(state.confidence).toBe(scores)
    state.undo()
    state.jump(1)
    state.undo()
    expect(state.confidence).toBeNull()
    expect([...state.labels]).toEqual([-1, -1, -1])
    state.redo()
    expect(state.confidence).toBe(scores)
    expect(state.epoch).toBe(1)
  })

  it('count as unsaved changes', () => {
    const state = new ScoringState(labels.slice(), 3)
    state.replaceLabels(labels, scores)
    expect(state.canUndo).toBe(true)
    expect(state.hasUnsavedChanges).toBe(true)
    state.markSaved(state.labels.slice(), scores)
    expect(state.hasUnsavedChanges).toBe(false)
    state.undo()
    expect(state.hasUnsavedChanges).toBe(true)
  })
})

describe('jumping between labels', () => {
  const makeLabeled = () => new ScoringState(Int8Array.of(1, 1, -1, 2, 2, -1, 1), 3)

  it('finds different labels', () => {
    const state = makeLabeled()
    const visited = [state.epoch]
    while (state.jumpToDifferent(1)) visited.push(state.epoch)
    expect(visited).toEqual([0, 2, 3, 5, 6])
    expect(state.jumpToDifferent(-1)).toBe(true)
    expect(state.epoch).toBe(5)
  })

  it('finds undefined epochs', () => {
    const state = makeLabeled()
    expect(state.jumpToUndefined(-1)).toBe(false)
    expect(state.epoch).toBe(0)
    expect(state.jumpToUndefined(1) && state.jumpToUndefined(1)).toBe(true)
    expect(state.epoch).toBe(5)
    expect(state.jumpToUndefined(1)).toBe(false)
  })
})

describe('display options', () => {
  it('advances after labeling if autoscroll is on', () => {
    const state = makeState(3)
    state.autoscroll = true
    for (let i = 0; i < 4; i++) state.setLabel(2)
    expect([...state.labels]).toEqual([2, 2, 2])
    expect(state.epoch).toBe(2)
  })

  it('limits the number of epochs in the detailed view', () => {
    const state = makeState()
    state.jump(50)
    state.zoom(0.01)
    state.setEpochsShown(9)
    expect(state.detail).toEqual({ left: 46, right: 54 })
    // the overview always includes the detailed view
    expect(state.overview).toEqual({ left: 46, right: 54 })
    state.setEpochsShown(1)
    expect(state.epochsShown).toBe(3)
    state.setEpochsShown(1000)
    expect(state.epochsShown).toBe(99)
  })

  it('can show the whole recording again', () => {
    const state = makeState()
    state.zoom(0.1)
    state.resetZoom()
    expect(state.overview).toEqual({ left: 0, right: 99 })
    state.zoom(0.5)
    expect(state.overview.right - state.overview.left + 1).toBe(51)
  })
})
