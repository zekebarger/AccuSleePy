// Reads and preprocesses recordings, so that the interface stays responsive.
import { readLabels } from '../readers/labels'
import { readRecording } from '../readers/recording'
import { ChunkedSignal, getDisplayScale } from '../signal'
import type {
  FrequencyRange,
  OpenRequest,
  PreparedRecording,
  Stage,
  WorkerMessage,
  WorkerRequest,
} from './protocol'
import { type Bridge, describeError, loadBridge } from './python'

declare const self: DedicatedWorkerGlobalScope

function post(message: WorkerMessage, transfer: Transferable[] = []): void {
  self.postMessage(message, transfer)
}

let pyodideURL: string
/** null if Python hasn't started to load, or if it failed to */
let bridgePromise: Promise<Bridge> | null = null

/** Get the Python functions, loading them if necessary. */
function getBridge(): Promise<Bridge> {
  if (bridgePromise) return bridgePromise
  const start = performance.now()
  const promise = loadBridge(pyodideURL)
  bridgePromise = promise
  promise.then(
    () => post({ type: 'ready', milliseconds: performance.now() - start }),
    () => {
      // try again next time
      bridgePromise = null
    },
  )
  return promise
}

async function open(request: OpenRequest): Promise<PreparedRecording> {
  const { epochLength } = request
  const config = JSON.stringify(request.config)
  const timings: PreparedRecording['timings'] = {}
  const warnings: string[] = []

  /** Run part of the process, keeping track of its progress and duration. */
  async function run<T>(
    stage: Stage,
    action: (onProgress: (fraction: number) => void) => T | Promise<T>,
  ): Promise<T> {
    const start = performance.now()
    let lastUpdate = 0
    post({ type: 'progress', stage, fraction: 0 })
    const result = await action((fraction) => {
      const now = performance.now()
      if (now - lastUpdate < 50) return
      lastUpdate = now
      post({ type: 'progress', stage, fraction })
    })
    timings[stage] = performance.now() - start
    return result
  }

  /** Mention which file has a problem. */
  const describe = (name: string) => (error: unknown) => {
    const message = describeError(error)
    throw new Error(`${name}: ${message}`, { cause: error })
  }

  // read the labels first, since they're small and might have errors
  const labelFile = request.labels
    ? await readLabels(request.labels).catch(describe('Label file'))
    : null
  let { eeg, emg } = await run('read', (onProgress) =>
    readRecording(request.recording, onProgress).catch(describe('Recording')),
  )
  const bridge = await run('start', () =>
    getBridge().catch((error) => {
      throw new Error(
        "Python couldn't be loaded. Check your internet connection and try again. " +
          "If that doesn't help, reload the page.",
        { cause: error },
      )
    }),
  )

  const nSamples = eeg.length
  const [nResampled, samplingRate, length, nEpochs] = bridge.plan_recording(
    nSamples,
    request.samplingRate,
    epochLength,
    config,
  )

  let labels = new Int8Array(nEpochs).fill(-1)
  let confidence: PreparedRecording['confidence'] = null
  if (labelFile) {
    const [checkedLabels, checkedConfidence, message] = bridge.check_labels(
      labelFile.labels,
      labelFile.confidence ?? undefined,
      length,
      samplingRate,
      epochLength,
      config,
    )
    labels = checkedLabels
    confidence = checkedConfidence ?? null
    if (message) warnings.push(message)
  }

  if (samplingRate !== request.samplingRate) {
    /** Resample one signal, freeing the memory used by the original as we go. */
    const resample = (signal: ChunkedSignal, onProgress: (fraction: number) => void) => {
      const output = new ChunkedSignal()
      bridge.resample(
        (start, stop) => {
          signal.discardBefore(start)
          return signal.read(start, stop)
        },
        nSamples,
        nResampled,
        (chunk) => {
          output.append(chunk)
          onProgress(output.length / nResampled)
        },
      )
      return output
    }
    await run('resample', (onProgress) => {
      eeg = resample(eeg, (fraction) => onProgress(fraction / 2))
      emg = resample(emg, (fraction) => onProgress(0.5 + fraction / 2))
    })
  }
  eeg.resize(length)
  emg.resize(length)

  const [spectrogram, frequencyRanges] = await run('spectrogram', (onProgress) =>
    bridge.make_spectrogram(
      (start, stop) => eeg.read(start, stop),
      length,
      samplingRate,
      epochLength,
      onProgress,
    ),
  )
  const [defaultRange, allFrequencies] = frequencyRanges.map(
    ([maxFrequency, nFrequencies, colorMin, colorMax]): FrequencyRange => ({
      maxFrequency,
      nFrequencies,
      colorRange: [colorMin, colorMax],
    }),
  )
  const emgPower = await run('emg', (onProgress) =>
    bridge.make_emg_power(
      (start, stop) => emg.read(start, stop),
      length,
      samplingRate,
      epochLength,
      config,
      onProgress,
    ),
  )

  return {
    eeg: { blocks: eeg.blocks, length, display: getDisplayScale(eeg) },
    emg: { blocks: emg.blocks, length, display: getDisplayScale(emg) },
    samplingRate,
    samplesPerEpoch: length / nEpochs,
    epochLength,
    labels,
    confidence,
    warnings,
    spectrogram,
    frequencyRanges: { default: defaultRange, all: allFrequencies },
    emgPower,
    timings,
  }
}

self.onmessage = async ({ data }: MessageEvent<WorkerRequest>) => {
  if (data.type === 'load') {
    pyodideURL = data.pyodideURL
    // if this fails, the error is reported when we need it
    getBridge().catch(() => {})
    return
  }
  try {
    const recording = await open(data.request)
    const buffers = [
      ...recording.eeg.blocks,
      ...recording.emg.blocks,
      recording.spectrogram,
      recording.emgPower,
      recording.labels,
      ...(recording.confidence ? [recording.confidence] : []),
    ].map((array) => array.buffer)
    post({ type: 'opened', recording }, buffers)
  } catch (error) {
    console.error(error)
    post({ type: 'error', message: describeError(error) })
  }
}
