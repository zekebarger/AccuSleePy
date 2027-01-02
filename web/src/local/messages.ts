// Reads the response from Python when a recording is opened, or when it finishes a task. See
// send_message() in accusleepy/window/server.py.
import type { PreparedRecording, Stage } from '../worker/protocol'

type ArrayName = 'eeg' | 'emg' | 'spectrogram' | 'emgPower' | 'labels' | 'confidence'

/** Parts of a recording that aren't sent as arrays */
type SignalInfo = Omit<PreparedRecording['eeg'], 'blocks'>
export type RecordingInfo = Omit<PreparedRecording, ArrayName> & {
  eeg: SignalInfo
  emg: SignalInfo
}

export type ServerMessage =
  | { type: 'progress'; stage: Stage; fraction: number }
  /** signals are sent as several arrays, in order */
  | { type: 'array'; name: ArrayName; values: ArrayBuffer }
  | { type: 'opened'; recording: RecordingInfo }
  | { type: 'error'; message: string }

/** Types of arrays in the output of a task, with their names in numpy */
const ARRAY_TYPES = { int8: Int8Array, uint8: Uint8Array, float64: Float64Array }

/** Messages about a task */
export type TaskMessage =
  | { type: 'progress'; fraction: number }
  | { type: 'array'; name: string; format: keyof typeof ARRAY_TYPES; values: ArrayBuffer }
  /** everything in the output that isn't an array */
  | { type: 'done'; output: object }
  | { type: 'error'; message: string }

/** Python closed the connection before it was finished. */
export class IncompleteResponseError extends Error {
  constructor() {
    super('The connection to Python was interrupted. Try again.')
  }
}

/** Gets a specific number of bytes at a time from a stream. */
class ByteReader {
  readonly #reader: ReadableStreamDefaultReader<Uint8Array>
  /** part of the last chunk that hasn't been used yet */
  #remainder: Uint8Array = new Uint8Array(0)

  constructor(stream: ReadableStream<Uint8Array>) {
    this.#reader = stream.getReader()
  }

  /** @returns null if the stream ended, and there was nothing left */
  async read(length: number): Promise<Uint8Array<ArrayBuffer> | null> {
    // this is always a new buffer, so arrays with larger elements can use it too
    const output = new Uint8Array(length)
    let position = 0
    while (position < length) {
      if (this.#remainder.length === 0) {
        const { done, value } = await this.#reader.read()
        if (done && position === 0) return null
        if (done) throw new IncompleteResponseError()
        this.#remainder = value
      }
      const part = this.#remainder.subarray(0, length - position)
      output.set(part, position)
      position += part.length
      this.#remainder = this.#remainder.subarray(part.length)
    }
    return output
  }

  cancel(): Promise<void> {
    return this.#reader.cancel()
  }
}

/**
 * Get each message when it arrives.
 *
 * Each one has the size of its header (4 bytes), the header (as JSON), and then the values if
 * it's an array. The header says how many bytes those need.
 */
export async function* readMessages<Message = ServerMessage>(
  stream: ReadableStream<Uint8Array>,
): AsyncGenerator<Message> {
  const reader = new ByteReader(stream)
  const decoder = new TextDecoder()
  const readOrFail = async (length: number) => {
    const bytes = await reader.read(length)
    if (!bytes && length > 0) throw new IncompleteResponseError()
    return bytes!
  }
  try {
    for (;;) {
      const size = await reader.read(4)
      if (!size) return
      const headerSize = new DataView(size.buffer).getUint32(0, true)
      const { bytes, ...header } = JSON.parse(decoder.decode(await readOrFail(headerSize)))
      if (header.type === 'array') header.values = (await readOrFail(bytes)).buffer
      yield header
    }
  } finally {
    // stop reading if there was an error
    await reader.cancel().catch(() => {})
  }
}

/** Combine all of the messages about a recording. This throws an error if it can't be opened. */
export async function receiveRecording(
  stream: ReadableStream<Uint8Array>,
  onProgress: (stage: Stage, fraction: number) => void,
): Promise<PreparedRecording> {
  const arrays: Partial<Record<ArrayName, ArrayBuffer[]>> = {}
  for await (const message of readMessages(stream)) {
    switch (message.type) {
      case 'progress':
        onProgress(message.stage, message.fraction)
        break
      case 'array':
        arrays[message.name] = [...(arrays[message.name] ?? []), message.values]
        break
      case 'error':
        throw new Error(message.message)
      case 'opened': {
        const { recording } = message
        const getBlocks = (name: 'eeg' | 'emg') =>
          arrays[name]!.map((block) => new Float32Array(block))
        return {
          ...recording,
          eeg: { ...recording.eeg, blocks: getBlocks('eeg') },
          emg: { ...recording.emg, blocks: getBlocks('emg') },
          spectrogram: new Float32Array(arrays.spectrogram![0]),
          emgPower: new Float32Array(arrays.emgPower![0]),
          labels: new Int8Array(arrays.labels![0]),
          confidence: arrays.confidence ? new Float64Array(arrays.confidence[0]) : null,
        }
      }
    }
  }
  throw new IncompleteResponseError()
}

/** Wait for the output of a task. This throws an error if it fails. */
export async function receiveOutput<Output>(
  stream: ReadableStream<Uint8Array>,
  onProgress: (fraction: number) => void,
): Promise<Output> {
  const arrays: Record<string, InstanceType<(typeof ARRAY_TYPES)[keyof typeof ARRAY_TYPES]>> = {}
  for await (const message of readMessages<TaskMessage>(stream)) {
    switch (message.type) {
      case 'progress':
        onProgress(message.fraction)
        break
      case 'array':
        arrays[message.name] = new ARRAY_TYPES[message.format](message.values)
        break
      case 'error':
        throw new Error(message.message)
      case 'done':
        return { ...message.output, ...arrays } as Output
    }
  }
  throw new IncompleteResponseError()
}
