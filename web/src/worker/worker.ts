// Reads and preprocesses recordings, so that the interface stays responsive.
import { WORKER_CONFIG } from '../config'
import { readLabels } from '../readers/labels'
import { readRecording } from '../readers/recording'
import { ChunkedSignal, getDisplayScale } from '../signal'
import type {
  OpenRequest,
  PreparedRecording,
  Stage,
  WorkerMessage,
  WorkerRequest,
} from './protocol'
import { type Bridge, describeError, loadBridge } from './python'

declare const self: DedicatedWorkerGlobalScope

const config = JSON.stringify(WORKER_CONFIG)

function post(message: WorkerMessage, transfer: Transferable[] = []): void {
  self.postMessage(message, transfer)
}

let bridgePromise: Promise<Bridge>

/** Start loading Python. If this fails, the error is reported when we need it. */
function load(pyodideURL: string): void {
  const start = performance.now()
  bridgePromise = loadBridge(pyodideURL)
  bridgePromise.then(
    () => post({ type: 'ready', milliseconds: performance.now() - start }),
    () => {},
  )
}

async function open(request: OpenRequest): Promise<PreparedRecording> {
  const { epochLength } = request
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

  // read the labels first, since they're small and might have errors
  const labelFile = request.labels ? await readLabels(request.labels) : null
  let { eeg, emg } = await run('read', (onProgress) => readRecording(request.recording, onProgress))
  const bridge = await run('start', () => bridgePromise)

  const nSamples = eeg.length
  const [nResampled, samplingRate, length, nEpochs] = bridge.plan_recording(
    nSamples,
    request.samplingRate,
    epochLength,
    config,
  )

  let labels = new Int8Array(nEpochs).fill(-1)
  if (labelFile) {
    const [checkedLabels, message] = bridge.check_labels(
      labelFile.labels,
      labelFile.confidence ?? undefined,
      length,
      samplingRate,
      epochLength,
      config,
    )
    labels = checkedLabels
    if (message) warnings.push(message)
    if (labelFile.confidence) {
      warnings.push("This label file has confidence scores. They won't be included when you save.")
    }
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

  const [spectrogram, nFrequencies, colorMin, colorMax] = await run('spectrogram', (onProgress) =>
    bridge.make_spectrogram(
      (start, stop) => eeg.read(start, stop),
      length,
      samplingRate,
      epochLength,
      onProgress,
    ),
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
    warnings,
    spectrogram,
    nFrequencies,
    colorRange: [colorMin, colorMax],
    emgPower,
    timings,
  }
}

self.onmessage = async ({ data }: MessageEvent<WorkerRequest>) => {
  if (data.type === 'load') {
    load(data.pyodideURL)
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
    ].map((array) => array.buffer)
    post({ type: 'opened', recording }, buffers)
  } catch (error) {
    console.error(error)
    post({ type: 'error', message: describeError(error) })
  }
}
