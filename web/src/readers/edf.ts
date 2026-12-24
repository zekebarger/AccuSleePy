// Reads EDF and EDF+ files. The specifications are at https://www.edfplus.info/specs/
import { ChunkedSignal } from '../signal'

/** One of the signals in a file */
export interface EdfChannel {
  label: string
  /** e.g., "uV". This might be empty. */
  unit: string
  samplingRate: number
  samplesPerRecord: number
  /** location within each data record, in samples */
  offset: number
  /** physical value = gain * stored value + baseline */
  gain: number
  baseline: number
}

export interface EdfHeader {
  /** channels that contain signals, instead of annotations */
  channels: EdfChannel[]
  /** location of each group of annotations within a data record, in samples. The first
   * one begins with the record's start time. */
  annotations: { start: number; end: number }[]
  /** whether there might be gaps between data records */
  discontinuous: boolean
  headerBytes: number
  nRecords: number
  /** in seconds */
  recordDuration: number
  /** total size of a data record, in samples */
  recordSamples: number
  /** number of data records that should be in the file, but aren't */
  nMissingRecords: number
}

/** Which channels to use, as positions in the header's list of channels */
export interface ChannelChoice {
  eeg: number
  emg: number
}

export interface EdfRecording {
  eeg: ChunkedSignal
  emg: ChunkedSignal
  samplingRates: { eeg: number; emg: number }
  /** whether there are any annotations, besides the start times of data records */
  hasAnnotations: boolean
  warnings: string[]
}

const BYTES_PER_SAMPLE = 2
/** Size of the header's first section, and of the part that describes each channel */
const HEADER_BLOCK = 256
/** Approximate amount of data to read at once, in bytes */
const CHUNK_SIZE = 2 ** 23
const ANNOTATIONS_LABEL = 'EDF Annotations'
/**
 * How much the start time of a data record can differ from what we'd expect if there
 * were no gaps, in seconds. The header only has 8 characters for the duration of a
 * record, so rounding errors can add up in long recordings.
 */
const MAX_TIME_ERROR = 0.5

const DAMAGED = "This EDF file can't be read. It might be damaged or incomplete."

// some files have units like "µV", even though the header should be ASCII
const decoder = new TextDecoder('latin1')

const readBytes = async (file: Blob, start: number, end: number) =>
  new Uint8Array(await file.slice(start, end).arrayBuffer())

/** Check the contents of a file, since it might have the wrong extension. */
export async function isEdf(file: Blob): Promise<boolean> {
  return decoder.decode(await readBytes(file, 0, 8)) === '0       '
}

/** Read consecutive fields from the header. */
class FieldReader {
  readonly #text: string
  #position: number

  constructor(bytes: Uint8Array, position = 0) {
    this.#text = decoder.decode(bytes)
    this.#position = position
  }

  text(length: number): string {
    const field = this.#text.slice(this.#position, this.#position + length)
    this.#position += length
    return field.replaceAll('\0', ' ').trim()
  }

  /** Read a number, or NaN if it's missing or invalid. */
  number(length: number): number {
    // some programs use the local decimal separator
    const text = this.text(length).replace(',', '.')
    return text === '' ? NaN : Number(text)
  }
}

/** Find out what's in an EDF file, without reading any signals. */
export async function readEdfHeader(file: Blob): Promise<EdfHeader> {
  if (!(await isEdf(file))) throw new Error("This isn't an EDF file")
  // skip the version, patient, recording, date, time, and size of the header
  const main = new FieldReader(await readBytes(file, 0, HEADER_BLOCK), 192)
  const discontinuous = main.text(44).startsWith('EDF+D')
  const nRecordsExpected = main.number(8)
  const recordDuration = main.number(8)
  const nChannels = main.number(4)
  if (!Number.isInteger(nChannels) || nChannels < 1) throw new Error(DAMAGED)
  const headerBytes = HEADER_BLOCK * (nChannels + 1)
  if (file.size < headerBytes) throw new Error(DAMAGED)

  const fields = new FieldReader(await readBytes(file, HEADER_BLOCK, headerBytes))
  // the header has one property of every channel, then the next property, etc.
  const readAll = <T>(read: () => T): T[] => Array.from({ length: nChannels }, read)
  const labels = readAll(() => fields.text(16))
  readAll(() => fields.text(80)) // type of electrode
  const units = readAll(() => fields.text(8))
  const physicalMin = readAll(() => fields.number(8))
  const physicalMax = readAll(() => fields.number(8))
  const digitalMin = readAll(() => fields.number(8))
  const digitalMax = readAll(() => fields.number(8))
  readAll(() => fields.text(80)) // filters
  const sizes = readAll(() => fields.number(8))
  if (sizes.some((size) => !Number.isInteger(size) || size < 0)) throw new Error(DAMAGED)

  const channels: EdfChannel[] = []
  const annotations: EdfHeader['annotations'] = []
  let recordSamples = 0
  labels.forEach((label, i) => {
    const samplesPerRecord = sizes[i]
    if (label === ANNOTATIONS_LABEL) {
      annotations.push({ start: recordSamples, end: recordSamples + samplesPerRecord })
    } else if (samplesPerRecord > 0) {
      const gain = (physicalMax[i] - physicalMin[i]) / (digitalMax[i] - digitalMin[i])
      channels.push({
        label: label || `Channel ${i + 1}`,
        unit: units[i],
        samplingRate: samplesPerRecord / recordDuration,
        samplesPerRecord,
        offset: recordSamples,
        gain,
        baseline: physicalMin[i] - gain * digitalMin[i],
      })
    }
    recordSamples += samplesPerRecord
  })
  // this is allowed for files that only contain annotations
  if (channels.length === 0) throw new Error("This EDF file doesn't contain any signals")
  if (!(recordDuration > 0)) throw new Error(DAMAGED)

  // the expected number is -1 if the recording didn't end normally
  const nRecordsFound = Math.floor((file.size - headerBytes) / (recordSamples * BYTES_PER_SAMPLE))
  const nRecords = nRecordsExpected >= 0 ? Math.min(nRecordsExpected, nRecordsFound) : nRecordsFound
  return {
    channels,
    annotations,
    discontinuous,
    headerBytes,
    nRecords,
    recordDuration,
    recordSamples,
    nMissingRecords: nRecordsExpected > nRecords ? nRecordsExpected - nRecords : 0,
  }
}

/** Get the time when a data record starts, in seconds, from its first annotation. */
function parseStartTime(record: Uint8Array): number {
  // the time always has a sign, and is followed by a control character
  const [time] = decoder.decode(record.subarray(0, 32)).split(/[^-+.\d]/)
  return /^[-+]\d/.test(time) ? Number(time) : NaN
}

/**
 * Check for annotations that contain text.
 *
 * Byte 20 comes before and after the text of each annotation, and the last one is
 * followed by 0. The annotation for a record's start time doesn't have any text.
 */
function containsText(annotations: Uint8Array): boolean {
  return annotations.some((byte, i) => {
    const next = annotations[i + 1] ?? 0
    return byte === 20 && next !== 20 && next !== 0
  })
}

/** Read two signals from an EDF file. */
export async function readEdfRecording(
  file: Blob,
  choice: ChannelChoice | null,
  onProgress: (fraction: number) => void,
): Promise<EdfRecording> {
  const header = await readEdfHeader(file)
  const { headerBytes, nRecords, recordSamples, recordDuration, annotations } = header
  if (!choice) throw new Error('Choose the EEG and EMG channels')
  const outputs = [choice.eeg, choice.emg].map((index) => {
    const channel = header.channels[index]
    if (!Number.isFinite(channel.baseline) || channel.gain === 0) {
      throw new Error(`The "${channel.label}" channel has an invalid range of values`)
    }
    return { channel, signal: new ChunkedSignal() }
  })
  if (header.discontinuous && annotations.length === 0) {
    throw new Error("This recording might have gaps, but it doesn't say where they are")
  }

  const recordBytes = recordSamples * BYTES_PER_SAMPLE
  const chunkRecords = Math.max(Math.floor(CHUNK_SIZE / recordBytes), 1)
  let firstTime = 0
  let hasAnnotations = false
  for (let first = 0; first < nRecords; first += chunkRecords) {
    const count = Math.min(chunkRecords, nRecords - first)
    const start = headerBytes + first * recordBytes
    const bytes = await readBytes(file, start, start + count * recordBytes)

    if (header.discontinuous) {
      for (let i = 0; i < count; i++) {
        const position = i * recordBytes + annotations[0].start * BYTES_PER_SAMPLE
        const time = parseStartTime(bytes.subarray(position, (i + 1) * recordBytes))
        if (Number.isNaN(time)) throw new Error(DAMAGED)
        if (first + i === 0) firstTime = time
        const elapsed = (first + i) * recordDuration
        if (Math.abs(time - firstTime - elapsed) > MAX_TIME_ERROR) {
          throw new Error(
            "This recording has gaps in it, which aren't supported. " +
              `The first one is ${(elapsed / 3600).toFixed(2)} hours after the start.`,
          )
        }
      }
    }

    for (let i = 0; i < count && !hasAnnotations; i++) {
      const position = i * recordBytes
      hasAnnotations = annotations.some(({ start, end }) =>
        containsText(
          bytes.subarray(position + start * BYTES_PER_SAMPLE, position + end * BYTES_PER_SAMPLE),
        ),
      )
    }

    // Samples are little-endian, like every computer that runs a supported browser
    const samples = new Int16Array(bytes.buffer)
    for (const { channel, signal } of outputs) {
      const { samplesPerRecord, offset, gain, baseline } = channel
      const values = new Float32Array(count * samplesPerRecord)
      for (let i = 0; i < count; i++) {
        const input = i * recordSamples + offset
        const output = i * samplesPerRecord
        for (let j = 0; j < samplesPerRecord; j++) {
          values[output + j] = gain * samples[input + j] + baseline
        }
      }
      signal.append(values)
    }
    onProgress((first + count) / nRecords)
  }

  const warnings: string[] = []
  if (header.nMissingRecords > 0) {
    const missing = (header.nMissingRecords * recordDuration) / 3600
    warnings.push(
      `The recording is incomplete. The last ${missing.toFixed(2)} hours are missing from the file.`,
    )
  }
  const [eeg, emg] = outputs
  return {
    eeg: eeg.signal,
    emg: emg.signal,
    samplingRates: { eeg: eeg.channel.samplingRate, emg: emg.channel.samplingRate },
    hasAnnotations,
    warnings,
  }
}
