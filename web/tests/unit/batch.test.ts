import { describe, expect, it } from 'vitest'
import { describeButton, describeLabels } from '../../src/batch'
import { DEFAULT_CONFIG } from '../../src/config'

// tests/window/check.py uses this in the native window

const states = DEFAULT_CONFIG.brain_states

describe('scoring multiple recordings', () => {
  it('describes labels', () => {
    expect(describeLabels([1, 1, 2], states)).toBe('REM: 2, Wake: 1, NREM: 0')
    expect(describeLabels([-1, 3], states)).toBe('REM: 0, Wake: 0, NREM: 1, undefined: 1')
  })

  it('says how many recordings will be scored', () => {
    expect(describeButton(0, 0)).toBe('Score')
    expect(describeButton(0, 3)).toBe('Score')
    expect(describeButton(3, 3)).toBe('Score')
    expect(describeButton(1, 4)).toBe('Score 1 of 4 recordings')
  })
})
