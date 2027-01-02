import { afterEach, describe, expect, test, vi } from 'vitest'
import { formatInput, LocalBackend } from '../../src/local/backend'
import { IncompleteResponseError, receiveOutput, receiveRecording } from '../../src/local/messages'
import { LocalServerStorage } from '../../src/storage'

/** Create part of the response, in the same way as send_message() in Python. */
function encode(message: object, values: ArrayBuffer = new ArrayBuffer(0)): Uint8Array {
  const header = new TextEncoder().encode(JSON.stringify({ ...message, bytes: values.byteLength }))
  const output = new Uint8Array(4 + header.length + values.byteLength)
  new DataView(output.buffer).setUint32(0, header.length, true)
  output.set(header, 4)
  output.set(new Uint8Array(values), 4 + header.length)
  return output
}

/** Divide the response into chunks, like the network does. */
function makeStream(parts: Uint8Array[], chunkSize: number): ReadableStream<Uint8Array> {
  const bytes = new Uint8Array(parts.flatMap((part) => [...part]))
  let position = 0
  return new ReadableStream({
    pull(controller) {
      if (position >= bytes.length) controller.close()
      else controller.enqueue(bytes.slice(position, position + chunkSize))
      position += chunkSize
    },
  })
}

const array = (name: string, values: { buffer: ArrayBufferLike }) =>
  encode({ type: 'array', name }, values.buffer as ArrayBuffer)

const signal = { length: 3, samplesPerEpoch: 1, display: { center: 0, scale: 1 } }
const RESPONSE = [
  encode({ type: 'progress', stage: 'read', fraction: 0.5 }),
  array('eeg', new Float32Array([1, 2])),
  array('eeg', new Float32Array([3])),
  array('emg', new Float32Array([4, 5, 6])),
  array('spectrogram', new Float32Array([7, 8])),
  array('emgPower', new Float32Array([9])),
  array('labels', new Int8Array([1, -1, 2])),
  encode({ type: 'opened', recording: { eeg: signal, emg: signal, warnings: ['é'] } }),
]

describe('receiveRecording', () => {
  test.each([1, 7, 10_000])('combine the messages, with chunks of %i bytes', async (size) => {
    const onProgress = vi.fn()
    const recording = await receiveRecording(makeStream(RESPONSE, size), onProgress)
    expect(onProgress.mock.calls).toEqual([['read', 0.5]])
    expect(recording.eeg).toEqual({
      ...signal,
      blocks: [Float32Array.of(1, 2), Float32Array.of(3)],
    })
    expect(recording.emg.blocks).toEqual([Float32Array.of(4, 5, 6)])
    expect(recording.spectrogram).toEqual(Float32Array.of(7, 8))
    expect(recording.emgPower).toEqual(Float32Array.of(9))
    expect(recording.labels).toEqual(Int8Array.of(1, -1, 2))
    expect(recording.confidence).toBeNull()
    expect(recording.warnings).toEqual(['é'])
  })

  test('include confidence scores', async () => {
    const parts = RESPONSE.toSpliced(-1, 0, array('confidence', new Float64Array([0.5, NaN, 1])))
    const { confidence } = await receiveRecording(makeStream(parts, 5), () => {})
    expect(confidence).toEqual(Float64Array.of(0.5, NaN, 1))
  })

  test('show errors from Python', async () => {
    const parts = [...RESPONSE.slice(0, 3), encode({ type: 'error', message: 'Too short' })]
    await expect(receiveRecording(makeStream(parts, 9), () => {})).rejects.toThrow('Too short')
  })

  test('notice if the response is incomplete', async () => {
    const parts = RESPONSE.slice(0, 4)
    const partial = [...parts, RESPONSE[4].slice(0, -3)]
    for (const response of [parts, partial]) {
      await expect(receiveRecording(makeStream(response, 9), () => {})).rejects.toThrow(
        IncompleteResponseError,
      )
    }
  })
})

describe('tasks', () => {
  const labels = Int8Array.of(1, -1)
  const confidence = Float64Array.of(0.5, NaN)
  const parts = [
    encode({ type: 'progress', fraction: 0.5 }),
    encode({ type: 'array', name: 'labels', format: 'int8' }, labels.buffer),
    encode({ type: 'array', name: 'confidence', format: 'float64' }, confidence.buffer),
    encode({ type: 'done', output: { id: 1 } }),
  ]

  test.each([1, 7, 10_000])('combine the output, with chunks of %i bytes', async (size) => {
    const onProgress = vi.fn()
    const output = await receiveOutput(makeStream(parts, size), onProgress)
    expect(output).toEqual({ id: 1, labels, confidence })
    expect(onProgress.mock.calls).toEqual([[0.5]])
  })

  test('show errors from Python', async () => {
    const failed = [parts[0], encode({ type: 'error', message: 'Not a model' })]
    await expect(receiveOutput(makeStream(failed, 9), () => {})).rejects.toThrow('Not a model')
    await expect(receiveOutput(makeStream(parts.slice(0, 2), 9), () => {})).rejects.toThrow(
      IncompleteResponseError,
    )
  })

  test('send arrays as lists', () => {
    const input = { labels, calibration: { means: Float64Array.of(0.1) }, file: { id: 'a' } }
    expect(JSON.parse(formatInput(input))).toEqual({
      labels: [1, -1],
      calibration: { means: [0.1] },
      file: { id: 'a' },
    })
    expect(formatInput(labels)).toBe('[1,-1]')
  })
})

describe('requests', () => {
  afterEach(() => vi.unstubAllGlobals())

  /** Act like Python, and send part of a response. It stays open unless it's canceled. */
  function stubFetch(parts: Uint8Array[]) {
    const fetch = vi.fn(async (_path: string, { signal }: RequestInit) => {
      const body = new ReadableStream({
        start(controller) {
          for (const part of parts) controller.enqueue(part)
          signal?.addEventListener('abort', () => controller.error(signal.reason))
        },
      })
      return new Response(body)
    })
    vi.stubGlobal('fetch', fetch)
    return fetch
  }

  test('receive a model', async () => {
    const file = Uint8Array.of(80, 75, 255)
    const fetch = stubFetch([
      encode({ type: 'array', name: 'file', format: 'uint8' }, file.buffer),
      encode({ type: 'done', output: { agreement: null } }),
    ])
    const request = { recordings: [{ id: 3, warnings: [] }], epochLength: 4 }
    const output = await new LocalBackend().tasks.run('train', request as never)
    expect(output).toEqual({ file, agreement: null })
    expect(fetch.mock.calls[0][0]).toBe('./api/task/train')
    expect(JSON.parse(fetch.mock.calls[0][1].body as string)).toEqual(request)
  })

  describe('open a recording', () => {
    const request = { recording: { id: 'a' }, labels: null, config: {} } as never
    const partial = [...RESPONSE.slice(0, 2), RESPONSE[2].slice(0, -3)]
    const failed = [encode({ type: 'error', message: 'Too short' })]

    /** Send these responses, in order, and then try to open a recording. */
    function open(...responses: Uint8Array[][]) {
      const fetch = vi.fn(async () => new Response(makeStream(responses.shift()!, 9)))
      vi.stubGlobal('fetch', fetch)
      return { fetch, result: new LocalBackend().open(request, () => {}) }
    }

    test('try again if the connection is interrupted', async () => {
      const { fetch, result } = open(partial, RESPONSE)
      const { eeg } = await result
      // nothing is left from the first time
      expect(eeg.blocks).toEqual([Float32Array.of(1, 2), Float32Array.of(3)])
      expect(fetch).toHaveBeenCalledTimes(2)
    })

    test('only try twice', async () => {
      const { fetch, result } = open(partial, partial)
      await expect(result).rejects.toThrow('Try again')
      expect(fetch).toHaveBeenCalledTimes(2)
    })

    test('don’t try again after other errors', async () => {
      const { fetch, result } = open(failed)
      await expect(result).rejects.toThrow('Too short')
      expect(fetch).toHaveBeenCalledOnce()
    })
  })

  test('cancel a task', async () => {
    stubFetch([encode({ type: 'progress', fraction: 0.5 })])
    const controller = new AbortController()
    // cancel it after it starts
    const onProgress = vi.fn(() => controller.abort())
    const { tasks } = new LocalBackend()
    const run = tasks.run('prepare-training', null, onProgress, controller.signal)
    await expect(run).rejects.toThrow('aborted')
    expect(controller.signal.aborted).toBe(true)
    expect(onProgress).toHaveBeenCalledOnce()
  })
})

test('replace local storage', () => {
  const store = vi.fn()
  const storage = new LocalServerStorage({ a: '1' }, store)
  expect(storage.getItem('a')).toBe('1')
  expect(storage.getItem('b')).toBeNull()
  storage.setItem('b', '2')
  expect([storage.length, storage.key(0), storage.key(1), storage.key(2)]).toEqual([
    2,
    'a',
    'b',
    null,
  ])
  storage.removeItem('a')
  storage.removeItem('a')
  expect(storage.getItem('a')).toBeNull()
  expect(store.mock.calls).toEqual([
    ['b', '2'],
    ['a', null],
  ])
})
