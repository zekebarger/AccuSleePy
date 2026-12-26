import { describe, expect, it } from 'vitest'
import { describeButton, describeLabels } from '../../src/batch'
import { DEFAULT_CONFIG } from '../../src/config'
import type { AddedFile } from '../../src/matching'
import { isMissing, isSameLocation } from '../../src/table'

// tests/window/check.py uses the screen in the native window

const makeFile = (id: string, exists?: boolean): AddedFile => ({
  file: { id, name: 'a.csv', location: `/${id}/a.csv`, size: 0, lastModified: 0, exists },
  folder: '',
  group: '',
})

describe('scoring multiple recordings', () => {
  it('describes labels', () => {
    expect(describeLabels([1, 1, 2], DEFAULT_CONFIG)).toBe('REM: 2, Wake: 1, NREM: 0')
    expect(describeLabels([-1, 3], DEFAULT_CONFIG)).toBe('REM: 0, Wake: 0, NREM: 1, undefined: 1')
  })

  it('says how many recordings will be scored', () => {
    expect(describeButton(0, 0, 0)).toBe('Score')
    expect(describeButton(0, 0, 3)).toBe('Score')
    expect(describeButton(3, 3, 3)).toBe('Score')
    expect(describeButton(1, 3, 4)).toBe('Score 1 of 4 recordings')
    expect(describeButton(0, 3, 4)).toBe('Score again')
  })

  it('recognizes files that are at the same location', () => {
    expect(isSameLocation(makeFile('a'), makeFile('a'))).toBe(true)
    expect(isSameLocation(makeFile('a'), makeFile('b'))).toBe(false)
    expect(isSameLocation(null, makeFile('a'))).toBe(false)
    // browsers don't tell us
    const file: AddedFile = { file: new File([], 'a.csv'), folder: '', group: '' }
    expect(isSameLocation(file, { ...file })).toBe(false)
  })

  it('only knows that files are missing in the native window', () => {
    expect([undefined, true, false].map((exists) => isMissing(makeFile('a', exists).file))).toEqual(
      [false, false, true],
    )
    expect(isMissing(new File([], 'a.csv'))).toBe(false)
  })
})
