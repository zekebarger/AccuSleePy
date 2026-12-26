import { readFileSync } from 'node:fs'
import { describe, expect, it, vi } from 'vitest'
import type { AppFile } from '../../src/backend'
import {
  checkLabels,
  checkLabelsForTraining,
  countEpochs,
  describeLocation,
  describeNames,
  identifyFile,
  isMissing,
  isSameFile,
  isSameLocation,
} from '../../src/checking'
import { DEFAULT_CONFIG } from '../../src/config'
import { makeEdf } from '../edf'

const states = DEFAULT_CONFIG.brain_states
const LABELS = 'brain_state\n1\n'

const fixture = (name: string) =>
  new File([readFileSync(new URL(`../fixtures/${name}`, import.meta.url))], name)

const makeFile = (name: string, contents: BlobPart = '') =>
  new File([contents], name, { lastModified: 0 })

/** Create a file in the native window, which knows where it is. */
const makeLocalFile = (location: string, exists?: boolean): AppFile => ({
  id: location,
  name: location.replace(/^.*[/\\]/, ''),
  location,
  size: 0,
  lastModified: 0,
  exists,
})

const edf = makeEdf(
  [
    { label: 'EEG', samplesPerRecord: 100, getValue: () => 0 },
    { label: 'EMG', samplesPerRecord: 200, getValue: () => 0 },
  ],
  20,
)

describe('identifying files', () => {
  it('recognizes recordings', async () => {
    const usable = { edf: null, nSamples: null, problem: null }
    expect(await identifyFile(makeFile('a.csv', 'time,eeg,emg\n0,1,2\n'))).toEqual(usable)
    expect(await identifyFile(fixture('snappy.parquet'))).toEqual({ ...usable, nSamples: 1000 })
    const contents = await identifyFile(makeFile('a.edf', edf))
    expect(contents).toMatchObject({ nSamples: null, problem: null, edf: { nRecords: 20 } })
  })

  it('uses the contents of files instead of their extensions', async () => {
    const parquet = new File([await fixture('snappy.parquet').arrayBuffer()], 'a.CSV')
    expect(await identifyFile(parquet)).toMatchObject({ nSamples: 1000 })
    expect(await identifyFile(makeFile('a.csv', edf))).toMatchObject({ edf: { nRecords: 20 } })
  })

  it('recognizes labels', async () => {
    expect(await identifyFile(makeFile('a.csv', LABELS))).toBe('labels')
    expect(await identifyFile(makeFile('a.csv', 'brain_state,confidence_score\r\n1,1'))).toBe(
      'labels',
    )
  })

  it('recognizes calibration files', async () => {
    const file = makeFile('a.csv', 'mixture_mean,mixture_sd\n1,2\n')
    expect(await identifyFile(file)).toBe('calibration')
  })

  it.each([
    ['empty.csv', ''],
    ['notes.txt', LABELS],
    // macOS creates these on some external drives
    ['._recording.edf', '\0\x05\x16\x07\0\x02\0\0Mac OS X'],
  ])('ignores other files (%s)', async (name, contents) => {
    expect(await identifyFile(makeFile(name, contents))).toBeNull()
  })

  it('only reads the beginning of a CSV file', async () => {
    const file = makeFile('a.csv', `eeg,emg\n${'1,2\n'.repeat(1e6)}`)
    const slice = vi.spyOn(file, 'slice')
    const stream = vi.spyOn(file, 'stream')
    expect(await identifyFile(file)).toMatchObject({ problem: null })
    expect(stream).not.toHaveBeenCalled()
    for (const [start = 0, end = file.size] of slice.mock.calls) {
      expect(end - start).toBeLessThan(1e5)
    }
  })

  it.each([
    [fixture('no_emg.parquet'), 'no "emg" column'],
    [makeFile('a.csv', 'EEG,EMG\n1,2\n'), 'must be lowercase'],
    [makeFile('a.csv', '"eeg";"emg"\n1;2\n'), 'separated by commas'],
    [makeFile('a.parquet', 'PAR1 but not really'), 'damaged or incomplete'],
    [makeFile('a.edf', edf.slice(0, 300)), 'damaged or incomplete'],
  ])('explains why a recording cannot be used (%#)', async (file, message) => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    expect(await identifyFile(file)).toMatchObject({ problem: expect.stringContaining(message) })
  })
})

describe('comparing files', () => {
  it('uses their locations if they are known', () => {
    const [first, second] = ['/1/a.csv', '/2/a.csv'].map((path) => makeLocalFile(path))
    for (const isSame of [isSameFile, isSameLocation]) {
      expect(isSame(first, makeLocalFile('/1/a.csv'))).toBe(true)
      // everything else about them is the same
      expect(isSame(first, second)).toBe(false)
    }
    expect(isSameLocation(null, null)).toBe(false)
    expect(isSameLocation(null, first)).toBe(false)
  })

  it('guesses whether a file was added twice in browsers', () => {
    const file = makeFile('a.csv', 'abc')
    expect(isSameFile(file, makeFile('a.csv', 'abc'))).toBe(true)
    expect(isSameFile(file, makeFile('a.csv', 'abcd'))).toBe(false)
    expect(isSameFile(file, makeFile('b.csv', 'abc'))).toBe(false)
    // this has to be certain
    expect(isSameLocation(file, makeFile('a.csv', 'abc'))).toBe(false)
    expect(isSameLocation(file, file)).toBe(true)
  })

  it('only knows that files are missing in the native window', () => {
    const files = [undefined, true, false].map((exists) => makeLocalFile('/a.csv', exists))
    expect(files.map(isMissing)).toEqual([false, false, true])
    expect(isMissing(makeFile('a.csv'))).toBe(false)
  })

  it('describes where they are', () => {
    expect(describeLocation(makeLocalFile('/1/a.csv'))).toBe('/1/a.csv')
    expect(describeLocation(makeFile('a.csv'))).toBe('a.csv')
  })
})

describe('naming recordings', () => {
  const describePaths = (paths: string[]) => describeNames(paths.map((path) => makeLocalFile(path)))

  it('only includes folders if they are necessary', () => {
    expect(describePaths([])).toEqual([])
    expect(describePaths(['/data/1/a.csv', '/data/2/b.csv'])).toEqual(['a.csv', 'b.csv'])
    expect(
      describePaths(['/data/1/a.csv', '/data/2/a.csv', '/data/2/b.csv', 'C:\\data\\3\\a.csv']),
    ).toEqual(['1/a.csv', '2/a.csv', 'b.csv', '3/a.csv'])
  })

  it('uses as many folders as it needs to', () => {
    const paths = ['/M1/Day1/a.csv', '/M2/Day1/a.csv', '/M1/Day2/a.csv']
    expect(describePaths(paths)).toEqual(['M1/Day1/a.csv', 'M2/Day1/a.csv', 'Day2/a.csv'])
    // one is at the end of the other
    expect(describePaths(['/a.csv', '/1/a.csv'])).toEqual(['/a.csv', '1/a.csv'])
  })

  it('numbers them if there is no other difference', () => {
    expect(describePaths(['/a.csv', '/a.csv', '/b.csv'])).toEqual(['a.csv', 'a.csv (2)', 'b.csv'])
    const files = ['a.csv', 'b.csv', 'a.csv'].map((name) => makeFile(name))
    expect(describeNames(files)).toEqual(['a.csv', 'b.csv', 'a.csv (2)'])
  })
})

describe('checking labels', () => {
  it('counts epochs', async () => {
    expect(countEpochs({ edf: null, nSamples: null }, 100, 2)).toBeNull()
    // like in Python, half of an epoch is enough
    expect(countEpochs({ edf: null, nSamples: 1099 }, 100, 2)).toBe(5)
    expect(countEpochs({ edf: null, nSamples: 1100 }, 100, 2)).toBe(6)
    const contents = await identifyFile(makeFile('a.edf', edf))
    if (!contents || typeof contents === 'string') throw new Error('not a recording')
    // the sampling rate comes from the file
    expect(countEpochs(contents, NaN, 2.5)).toBe(8)
  })

  const labels = [1, 1, 1, 2, 2, 2, 3, 3, 3, -1]

  it('accepts ones that can be used or corrected', () => {
    for (const nEpochs of [null, 9, 10, 11]) {
      expect(checkLabelsForTraining(labels, states, nEpochs)).toBeNull()
    }
  })

  it.each([
    [labels, 8, 'has 10 epochs, but the recording has 8'],
    [labels, 12, 'has 10 epochs, but the recording has 12'],
    [[...labels, 4], null, 'Epoch 11 is labeled 4'],
    [[NaN, ...labels], null, "epoch 1 isn't a number"],
    [labels.slice(1, 7), null, 'only 2 of REM and 1 of NREM'],
    [[], null, 'only 0 of REM and 0 of Wake and 0 of NREM'],
  ])('explains problems (%#)', (values, nEpochs, message) => {
    expect(checkLabelsForTraining(values, states, nEpochs)).toContain(message)
  })

  it('only needs every brain state for training', () => {
    expect(checkLabels([], states, null)).toBeNull()
    expect(checkLabels([1, -1], states, 5)).toContain('has 2 epochs')
  })
})
