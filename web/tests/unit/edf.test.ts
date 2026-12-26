import { describe, expect, it } from 'vitest'
import { describeChannel, findChannel, guessChannel } from '../../src/channels'
import { readEdfHeader } from '../../src/readers/edf'
import { readRecording } from '../../src/readers/recording'
import { makeEdf, type TestChannel, type TestFileOptions } from '../edf'

const N_RECORDS = 50
const channels: TestChannel[] = [
  { label: 'Temp', samplesPerRecord: 1, getValue: () => 370, unit: 'degC' },
  { label: 'EEG Fpz-Cz', samplesPerRecord: 200, getValue: (i) => i - 5000, unit: 'µV' },
  { label: 'EMG', samplesPerRecord: 100, getValue: (i) => -i },
]
const choice = { eeg: 1, emg: 2 }

const makeFile = (options?: TestFileOptions, name = 'a.edf') =>
  new File([makeEdf(channels, N_RECORDS, options)], name)

const read = (file: File, selected: typeof choice | null = choice) =>
  readRecording(file, selected, () => {})

describe('readEdfHeader', () => {
  it('describes the channels', async () => {
    const header = await readEdfHeader(makeFile({ type: 'EDF+C', recordDuration: 0.5 }))
    expect(header.channels.map(describeChannel)).toEqual([
      'Temp (2 Hz, degC)',
      'EEG Fpz-Cz (400 Hz, µV)',
      'EMG (200 Hz, uV)',
    ])
    expect(header.nRecords).toBe(N_RECORDS)
  })

  it.each([
    [new File(['eeg,emg\n1,2\n'], 'a.edf'), "isn't an EDF file"],
    [new File([''], 'a.edf'), "isn't an EDF file"],
    [new File([makeEdf(channels, 1).slice(0, 300)], 'a.edf'), 'damaged or incomplete'],
    [new File([makeEdf(channels, 1, { recordDuration: 0 })], 'a.edf'), 'damaged or incomplete'],
    [new File([makeEdf([], 0, { type: 'EDF+C' })], 'a.edf'), "doesn't contain any signals"],
  ])('rejects invalid files (%#)', async (file, message) => {
    await expect(readEdfHeader(file)).rejects.toThrow(message)
  })
})

describe('readRecording', () => {
  it.each(['', 'EDF+C', 'EDF+D'])('reads channels with different rates (%s)', async (type) => {
    const { eeg, emg, samplingRates, hasAnnotations, warnings } = await read(makeFile({ type }))
    expect(hasAnnotations).toBe(false)
    expect(samplingRates).toEqual({ eeg: 200, emg: 100 })
    expect(warnings).toEqual([])
    expect([eeg.length, emg.length]).toEqual([N_RECORDS * 200, N_RECORDS * 100])
    const eegValues = eeg.read(0, eeg.length)
    expect(eegValues.every((v, i) => Math.abs(v - (i - 5000) / 10) < 1e-3)).toBe(true)
    const emgValues = emg.read(0, emg.length)
    expect(emgValues.every((v, i) => Math.abs(v + i / 10) < 1e-3)).toBe(true)
  })

  it('reads files in several pieces', async () => {
    // each record is 2 MB, and about 8 MB are read at once
    const large = [
      { label: 'EEG', samplesPerRecord: 500_000, getValue: (i: number) => i % 30_011 },
      { label: 'EMG', samplesPerRecord: 500_000, getValue: (i: number) => -(i % 20_011) },
    ]
    const file = new File([makeEdf(large, 11, { recordDuration: 1000 })], 'a.edf')
    const { eeg, emg } = await read(file, { eeg: 0, emg: 1 })
    expect([eeg.length, emg.length]).toEqual([5_500_000, 5_500_000])
    for (const start of [0, 1_999_990, 3_999_990, 5_499_980]) {
      eeg.read(start, start + 20).forEach((value, i) => {
        expect(value).toBeCloseTo(((start + i) % 30_011) / 10, 2)
      })
      emg.read(start, start + 20).forEach((value, i) => {
        expect(value).toBeCloseTo(-((start + i) % 20_011) / 10, 2)
      })
    }
  })

  it('checks the contents of files with the wrong extension', async () => {
    expect((await read(makeFile({}, 'a.csv'))).eeg.length).toBe(N_RECORDS * 200)
  })

  it('handles an unknown number of records', async () => {
    const { eeg, warnings } = await read(makeFile({ nRecordsExpected: -1 }))
    expect(eeg.length).toBe(N_RECORDS * 200)
    expect(warnings).toEqual([])
  })

  it('warns about missing records, and ignores one that is incomplete', async () => {
    const bytes = makeEdf(channels, N_RECORDS, { recordDuration: 360 })
    const { eeg, warnings } = await read(new File([bytes.slice(0, -10)], 'a.edf'))
    expect(eeg.length).toBe((N_RECORDS - 1) * 200)
    expect(warnings).toEqual([expect.stringContaining('last 0.10 hours are missing')])
  })

  it('allows small errors in start times, but not gaps', async () => {
    const options = { type: 'EDF+D', recordDuration: 360 }
    const jitter = (record: number) => 100 + record * 360 + (record % 2) / 10
    expect((await read(makeFile({ ...options, getStartTime: jitter }))).eeg.length).toBe(10_000)
    const gap = (record: number) => record * 360 + (record < 20 ? 0 : 60)
    await expect(read(makeFile({ ...options, getStartTime: gap }))).rejects.toThrow(
      'The first one is 2.00 hours after the start',
    )
  })

  it.each(['EDF+C', 'EDF+D'])('finds annotations (%s)', async (type) => {
    const getAnnotation = (record: number) => (record === 30 ? 'Sleep stage W' : undefined)
    const { hasAnnotations, eeg } = await read(makeFile({ type, getAnnotation }))
    expect(hasAnnotations).toBe(true)
    expect(eeg.length).toBe(N_RECORDS * 200)
  })

  it('explains other problems', async () => {
    await expect(read(makeFile(), null)).rejects.toThrow('Choose the EEG and EMG')
    const flat = { ...channels[1], physicalMin: 0, physicalMax: 0 }
    const file = new File([makeEdf([flat], 5)], 'a.edf')
    await expect(read(file, { eeg: 0, emg: 0 })).rejects.toThrow('invalid range of values')
  })
})

describe('guessChannel', () => {
  const makeChannels = (...labels: string[]) => labels.map((label) => ({ label }))

  it('uses the names of the channels', () => {
    const options = makeChannels('EOG', 'EMG chin', 'eeg1', 'EEG2')
    expect(guessChannel(options, 'eeg')).toBe(2)
    expect(guessChannel(options, 'emg')).toBe(1)
    expect(guessChannel(makeChannels('C3-A2'), 'eeg')).toBe(-1)
  })

  it('prefers the channel that was used last time', () => {
    const options = makeChannels('EEG1', 'EEG2', 'EMG')
    expect(guessChannel(options, 'eeg', 'EEG2')).toBe(1)
    expect(guessChannel(options, 'eeg', 'EEG3')).toBe(0)
  })
})

it('channels in lists are only used if it is clear which one it is', () => {
  const options = ['EEG 1', 'EEG 2', 'EMG', 'EMG'].map((label) => ({ label }))
  expect(findChannel(options, 'EEG 2')).toBe(1)
  expect(findChannel(options, 'EEG 3')).toBeNull()
  expect(findChannel(options, '')).toBeNull()
  expect(findChannel(options, 'EMG')).toBeNull()
})
