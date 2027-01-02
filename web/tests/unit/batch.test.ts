import { describe, expect, it } from 'vitest'
import { describeButton } from '../../src/batch'

// tests/window/check.py uses this in the native window

describe('scoring multiple recordings', () => {
  it('says how many recordings will be scored', () => {
    expect(describeButton(0, 0)).toBe('Score')
    expect(describeButton(0, 3)).toBe('Score')
    expect(describeButton(3, 3)).toBe('Score')
    expect(describeButton(1, 4)).toBe('Score 1 of 4 recordings')
  })
})
