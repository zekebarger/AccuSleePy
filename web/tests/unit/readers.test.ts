import { readFileSync } from 'node:fs'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { parseNumber, readCsv } from '../../src/readers/csv'
import { formatLabels, readLabels } from '../../src/readers/labels'
import { readRecording } from '../../src/readers/recording'

const encoder = new TextEncoder()
const ignoreProgress = () => {}

afterEach(() => {
  vi.unstubAllGlobals()
})

function fixture(name: string): File {
  return new File([readFileSync(new URL(`../fixtures/${name}`, import.meta.url))], name)
}

/** Read a CSV file that arrives in pieces of a certain size. */
async function read(text: string, columns: string[], chunkSize = 1e6): Promise<number[][]> {
  const bytes = encoder.encode(text)
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < bytes.length; i += chunkSize) {
        controller.enqueue(bytes.slice(i, i + chunkSize))
      }
      controller.close()
    },
  })
  const output: number[][] = columns.map(() => [])
  await readCsv(
    stream,
    () => columns,
    (values) => values.forEach((v, i) => output[i].push(...v)),
  )
  return output
}

describe('parseNumber', () => {
  it.each(['0', '-0.5', '+3', '12.', '.25', '123.456', '1e-05', '-3.2E4', ' 7 ', '"8.5"', '-1'])(
    'parses %s',
    (text) => {
      const bytes = encoder.encode(text)
      expect(parseNumber(bytes, 0, bytes.length)).toBe(Number(text.replaceAll('"', '')))
    },
  )

  it.each(['', ' ', '""', 'NaN', 'abc', '1.2.3', '-', '.', '1-2'])('rejects "%s"', (text) => {
    const bytes = encoder.encode(text)
    expect(parseNumber(bytes, 0, bytes.length)).toBeNaN()
  })

  it('is precise enough for numbers with many digits', () => {
    for (let i = 0; i < 2000; i++) {
      const value = (Math.sin(i) * 1000) / (i + 1)
      const bytes = encoder.encode(String(value))
      const parsed = parseNumber(bytes, 0, bytes.length)
      expect(Math.fround(parsed)).toBe(Math.fround(value))
    }
  })
})

describe('readCsv', () => {
  const text = 'time,emg,note,eeg\n0,1,a,2\n1,-3.5,"b,c",4\n2,,d,6\n'

  it.each([1, 2, 7, 1000])('reads files in chunks of %i bytes', async (chunkSize) => {
    expect(await read(text, ['eeg', 'emg'], chunkSize)).toEqual([
      [2, 4, 6],
      [1, -3.5, NaN],
    ])
  })

  it('handles variations in formatting', async () => {
    const variations = [
      text.replaceAll('\n', '\r\n'),
      text.trimEnd(),
      `\uFEFF${text}`,
      text.replace('time,emg', '"time","emg"'),
      `${text}\n\n`,
    ]
    for (const variation of variations) {
      expect(await read(variation, ['eeg'])).toEqual([[2, 4, 6]])
    }
  })

  it.each(['"time, s"', '"a ""b, c"" d"', '\uFEFF"time, s"'])(
    'handles commas in a column name: %s',
    async (name) => {
      const contents = `${name},eeg,emg,other\n0,1,2,3\n"4,5",6,7,8\n`
      expect(await read(contents, ['eeg', 'emg'])).toEqual([
        [1, 6],
        [2, 7],
      ])
    },
  )

  it('explains which columns are missing', async () => {
    await expect(read(text, ['EEG'])).rejects.toThrow('no "EEG" column')
    await expect(read('', ['eeg'])).rejects.toThrow('empty')
  })
})

describe('readRecording', () => {
  // these files were created with pyarrow
  it('reads parquet files with multiple row groups', async () => {
    let progress = 0
    const { eeg, emg } = await readRecording(fixture('snappy.parquet'), null, (p) => (progress = p))
    expect(progress).toBe(1)
    expect(eeg.length).toBe(1000)
    expect(eeg.read(0, 1000).every((value, i) => value === i / 8)).toBe(true)
    expect(emg.read(0, 1000).every((value, i) => value === -i / 8)).toBe(true)
  })

  it('reports errors while converting data', async () => {
    let failed = false
    class LimitedArray extends Float32Array {
      constructor(length: number) {
        // the first row group has 300 samples
        if (length === 300 && !failed) {
          failed = true
          throw new RangeError('Array buffer allocation failed')
        }
        super(length)
      }
    }
    vi.stubGlobal('Float32Array', LimitedArray)
    await expect(readRecording(fixture('snappy.parquet'), null, ignoreProgress)).rejects.toThrow(
      'allocation failed',
    )
    expect(failed).toBe(true)
  })

  it('reads integers, single precision, and other compression methods', async () => {
    const { eeg, emg } = await readRecording(fixture('zstd_int.parquet'), null, ignoreProgress)
    expect(eeg.read(0, 1000).every((value, i) => value === i / 8)).toBe(true)
    expect(emg.read(0, 1000).every((value, i) => value === i)).toBe(true)
  })

  it('reads csv files', async () => {
    const { eeg, emg } = await readRecording(
      new File(['eeg,emg\n1,2\n3,4\n'], 'a.CSV'),
      null,
      ignoreProgress,
    )
    expect([...eeg.read(0, 2), ...emg.read(0, 2)]).toEqual([1, 3, 2, 4])
  })

  it('handles files with the wrong extension', async () => {
    const parquet = new File([await fixture('snappy.parquet').arrayBuffer()], 'a.csv')
    expect((await readRecording(parquet, null, ignoreProgress)).eeg.length).toBe(1000)
    const csv = new File(['eeg,emg\n1,2\n'], 'a.parquet')
    expect((await readRecording(csv, null, ignoreProgress)).eeg.length).toBe(1)
  })

  it.each([
    [fixture('missing.parquet'), 'The EEG has 1 missing or invalid value. The first is sample 2'],
    [fixture('no_emg.parquet'), 'no "emg" column'],
    [new File(['eeg,emg\n1,2\n3,x\n5,\n'], 'a.csv'), 'The EMG has 2 missing or invalid values'],
    [new File(['eeg,emg\n'], 'a.csv'), 'empty'],
    [new File([''], 'a.txt'), 'must be a .csv, .parquet, or .edf'],
    [new File(['eeg;emg\n1;2\n'], 'a.csv'), 'separated by commas'],
    [new File(['EEG,EMG\n1,2\n'], 'a.csv'), 'must be lowercase'],
    [new File(['PAR1 but not really'], 'a.parquet'), 'damaged or incomplete'],
  ])('rejects invalid files (%#)', async (file, message) => {
    await expect(readRecording(file, null, ignoreProgress)).rejects.toThrow(message)
  })
})

describe('labels', () => {
  it('can be read after they are saved', async () => {
    const file = new File([formatLabels([1, -1, 3])], 'labels.csv')
    expect(await file.text()).toBe('brain_state\n1\n-1\n3\n')
    const { labels, confidence } = await readLabels(file)
    expect([...labels]).toEqual([1, -1, 3])
    expect(confidence).toBeNull()
  })

  it('can include confidence scores', async () => {
    const file = new File(['brain_state,confidence_score\n1,0.5\n2,0.75\n'], 'labels.csv')
    const { labels, confidence } = await readLabels(file)
    expect([...labels]).toEqual([1, 2])
    expect([...confidence!]).toEqual([0.5, 0.75])
    expect(formatLabels(labels, confidence)).toBe(await file.text())
  })

  it('keeps missing confidence scores', () => {
    expect(formatLabels([1, 2], [0.5, NaN])).toBe('brain_state,confidence_score\n1,0.5\n2,\n')
  })
})
