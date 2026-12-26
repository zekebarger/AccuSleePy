import { readFileSync } from 'node:fs'
import { describe, expect, it, vi } from 'vitest'
import { DEFAULT_CONFIG } from '../../src/config'
import {
  type AddedFile,
  checkLabels,
  checkLabelsForTraining,
  countEpochs,
  describeLocation,
  getPath,
  identifyFile,
  isSameFile,
  matchCalibration,
  matchLabels,
  sortFiles,
} from '../../src/matching'
import { makeEdf } from '../edf'

const states = DEFAULT_CONFIG.brain_states
const LABELS = 'brain_state\n1\n'
const RECORDING = 'eeg,emg\n1,2\n'

const fixture = (name: string) =>
  new File([readFileSync(new URL(`../fixtures/${name}`, import.meta.url))], name)

/** Create a file in a folder that the user added, or without a folder. */
function makeFile(path: string, contents: BlobPart = ''): File {
  const file = new File([contents], path.split('/').at(-1)!, { lastModified: 0 })
  const webkitRelativePath = path.includes('/') ? path : ''
  return Object.defineProperty(file, 'webkitRelativePath', { value: webkitRelativePath })
}

/** Create files that were added at the same time. */
const add = (paths: string[], batch = 0): AddedFile[] =>
  paths.map((path) => {
    const folder = path.split('/').slice(0, -1).join('/')
    return { file: makeFile(path), folder, group: `${batch}/${folder}` }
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

  it('finds everything in a folder', async () => {
    const files = [
      makeFile('data/Mouse10/recording.csv', RECORDING),
      makeFile('data/Mouse2/recording.csv', RECORDING),
      makeFile('data/Mouse2/labels.csv', LABELS),
      makeFile('data/notes.csv', 'text\n'),
      makeFile('mouse.csv', RECORDING),
    ]
    const chosen = files.map((file) => ({
      file,
      folder: file.webkitRelativePath.split('/').slice(0, -1).join('/'),
    }))
    const contents = await Promise.all(files.map(identifyFile))
    const { recordings, labels, unrecognized } = sortFiles(chosen, contents, 3)
    expect(recordings.map(getPath)).toEqual([
      'data/Mouse2/recording.csv',
      'data/Mouse10/recording.csv',
      'mouse.csv',
    ])
    expect(labels.map(getPath)).toEqual(['data/Mouse2/labels.csv'])
    expect(labels[0].group).toBe(recordings[0].group)
    expect(labels[0].group).not.toBe(recordings[1].group)
    expect(unrecognized.map(({ name }) => name)).toEqual(['notes.csv'])
  })
})

describe('matching labels', () => {
  /** Get the path of the labels chosen for each recording. */
  const match = (recordings: AddedFile[], labels: AddedFile[]) =>
    recordings.map((recording) => {
      const result = matchLabels(recording, recordings, labels)
      return result && getPath(result)
    })

  it('uses the only label file in the same folder', () => {
    const recordings = add(['data/1/recording.csv', 'data/2/recording.csv', 'data/3/a.csv'])
    const labels = add(['data/1/x.csv', 'data/2/x.csv', 'data/x.csv'])
    expect(match(recordings, labels)).toEqual(['data/1/x.csv', 'data/2/x.csv', null])
  })

  it('does not guess if there are several', () => {
    expect(match(add(['1/a.csv']), add(['1/labels.csv', '1/labels4.csv']))).toEqual([null])
    expect(match(add(['1/a.csv', '1/b.csv']), add(['1/labels.csv']))).toEqual([null, null])
  })

  it('uses names based on the recording', () => {
    const recordings = add(['1/a.b.edf', '1/c.csv', '2/c.csv'])
    const labels = add(['1/a.b_labels.csv', '1/c_labels.csv', '1/other.csv'])
    expect(match(recordings, labels)).toEqual(['1/a.b_labels.csv', '1/c_labels.csv', null])
  })

  it('works with individual files', () => {
    // each pair was added separately
    const recordings = [...add(['recording.csv'], 1), ...add(['recording.csv'], 2)]
    const labels = [...add(['labels.csv'], 1), ...add(['labels.csv'], 2)]
    expect(matchLabels(recordings[0], recordings, labels)).toBe(labels[0])
    expect(matchLabels(recordings[1], recordings, labels)).toBe(labels[1])
    // the labels were added later
    expect(match(add(['a.csv', 'b.csv'], 1), add(['b_labels.csv', 'c.csv'], 2))).toEqual([
      null,
      'b_labels.csv',
    ])
  })

  it('does not guess if individual files have the same name', () => {
    const recordings = [...add(['a.csv'], 1), ...add(['a.csv'], 2)]
    expect(match(recordings, add(['a_labels.csv'], 3))).toEqual([null, null])
    const labels = [...add(['a_labels.csv'], 3), ...add(['a_labels.csv'], 4)]
    expect(match(add(['a.csv'], 1), labels)).toEqual([null])
  })

  it('does not confuse folders that have the same name', () => {
    const recordings = [...add(['Day1/a.csv'], 1), ...add(['Day1/a.csv'], 2)]
    const labels = add(['Day1/a_labels.csv'], 2)
    expect(match(recordings, labels)).toEqual([null, 'Day1/a_labels.csv'])
  })

  it('only uses calibration files with matching names', () => {
    const recordings = add(['1/a.csv', '2/b.csv', '3/c.csv'])
    const files = add(['1/a_calibration.csv', '2/calibration.csv', 'c_calibration.csv'])
    expect(recordings.map((r) => matchCalibration(r, recordings, files))).toEqual([
      files[0],
      null,
      null,
    ])
  })

  it('uses the locations of files if they are known', () => {
    const addLocal = (location: string, batch: number) => {
      const name = location.replace(/^.*[/\\]/, '')
      const file = { id: location, name, location, size: 0, lastModified: 0 }
      const contents = name.includes('calibration')
        ? 'calibration'
        : { edf: null, nSamples: 5, problem: null }
      const { recordings, calibration } = sortFiles([{ file, folder: '' }], [contents], batch)
      return [...recordings, ...calibration][0]
    }
    // these were added separately
    const recordings = ['/1/a.csv', '/2/a.csv', 'C:\\1\\a.csv'].map((path, i) => addLocal(path, i))
    const files = ['/2/a_calibration.csv', 'C:\\1\\a_calibration.csv'].map((path) =>
      addLocal(path, 3),
    )
    expect(recordings.map((r) => matchCalibration(r, recordings, files))).toEqual([
      null,
      files[0],
      files[1],
    ])
    expect(recordings.map(describeLocation)).toEqual(['/1/a.csv', '/2/a.csv', 'C:\\1\\a.csv'])
    // everything except their locations is the same
    expect(isSameFile(recordings[0], recordings[1])).toBe(false)
    expect(isSameFile(recordings[0], addLocal('/1/a.csv', 4))).toBe(true)
  })

  it('recognizes a file that was added twice', () => {
    const [first] = add(['1/a.csv'], 1)
    expect(isSameFile(first, add(['1/a.csv'], 2)[0])).toBe(true)
    expect(isSameFile(first, add(['2/a.csv'], 2)[0])).toBe(false)
    expect(isSameFile(first, { ...first, file: makeFile('1/a.csv', 'new') })).toBe(false)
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
