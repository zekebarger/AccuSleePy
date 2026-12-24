// Creates small EDF files for testing

export interface TestChannel {
  label: string
  samplesPerRecord: number
  /** stored value of a sample, given its position in the whole signal */
  getValue: (sample: number) => number
  unit?: string
  physicalMin?: number
  physicalMax?: number
}

export interface TestFileOptions {
  recordDuration?: number
  /** number of data records, according to the header */
  nRecordsExpected?: number
  /** start of the first reserved field. If this is "EDF+C" or "EDF+D", there are annotations. */
  type?: string
  getStartTime?: (record: number) => number
  /** text of an annotation at the start of a record, if there is one */
  getAnnotation?: (record: number) => string | undefined
}

const ANNOTATION_SAMPLES = 32

/** Create an EDF file. By default, physical values are 1/10 of the stored values. */
export function makeEdf(
  channels: TestChannel[],
  nRecords: number,
  options: TestFileOptions = {},
): Uint8Array<ArrayBuffer> {
  const { recordDuration = 1, nRecordsExpected = nRecords, type = '' } = options
  const { getStartTime = (record) => record * recordDuration } = options
  const signals: TestChannel[] = type.startsWith('EDF+')
    ? // put this first, to check that the positions of other channels are correct
      [
        { label: 'EDF Annotations', samplesPerRecord: ANNOTATION_SAMPLES, getValue: () => 0 },
        ...channels,
      ]
    : channels
  const field = (value: string | number, width: number) => String(value).padEnd(width)
  const fields = (getField: (signal: TestChannel) => string | number, width: number) =>
    signals.map((signal) => field(getField(signal), width)).join('')
  const header = [
    field(0, 8),
    field('X X X X', 80),
    field('Startdate X X X X', 80),
    '01.01.2600.00.00',
    field(256 * (signals.length + 1), 8),
    field(type, 44),
    field(nRecordsExpected, 8),
    field(recordDuration, 8),
    field(signals.length, 4),
    fields(({ label }) => label, 16),
    fields(() => '', 80),
    fields(({ unit = 'uV' }) => unit, 8),
    fields(({ physicalMin = -3276.8 }) => physicalMin, 8),
    fields(({ physicalMax = 3276.7 }) => physicalMax, 8),
    fields(() => -32768, 8),
    fields(() => 32767, 8),
    fields(() => '', 80),
    fields(({ samplesPerRecord }) => samplesPerRecord, 8),
    fields(() => '', 32),
  ].join('')

  const recordSamples = signals.reduce((total, signal) => total + signal.samplesPerRecord, 0)
  const samples = new Int16Array(recordSamples * nRecords)
  const bytes = new Uint8Array(samples.buffer)
  let position = 0
  for (let record = 0; record < nRecords; record++) {
    for (const { label, samplesPerRecord, getValue } of signals) {
      if (label === 'EDF Annotations') {
        const time = getStartTime(record)
        const text = options.getAnnotation?.(record)
        const event = text ? `+${time}\x15${recordDuration}\x14${text}\x14\0` : ''
        const annotation = `+${time}\x14\x14\0${event}`
        bytes.set(new TextEncoder().encode(annotation), position * 2)
      } else {
        for (let i = 0; i < samplesPerRecord; i++) {
          samples[position + i] = getValue(record * samplesPerRecord + i)
        }
      }
      position += samplesPerRecord
    }
  }
  // the header can contain characters like "µ", which are one byte each
  const output = new Uint8Array(header.length + bytes.length)
  output.set(Uint8Array.from(header, (character) => character.charCodeAt(0)))
  output.set(bytes, header.length)
  return output
}
