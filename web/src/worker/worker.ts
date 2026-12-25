// Reads and preprocesses recordings, so that the interface stays responsive.
import { readCalibration } from '../readers/calibration'
import { readLabels } from '../readers/labels'
import { readRecording } from '../readers/recording'
import { ChunkedSignal, getDisplayScale } from '../signal'
import { ClassificationModel, getEngine } from './inference'
import type {
  FrequencyRange,
  OpenRequest,
  PreparedRecording,
  Stage,
  TaskName,
  Tasks,
  TransferredSignal,
  WorkerMessage,
  WorkerRequest,
} from './protocol'
import { type Bridge, describeError, loadBridge, parseModelInfo } from './python'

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

/** Get the Python functions, or explain why they aren't available. */
const requireBridge = () =>
  getBridge().catch((error) => {
    throw new Error(
      "Python couldn't be loaded. Check your internet connection and try again. " +
        "If that doesn't help, reload the page.",
      { cause: error },
    )
  })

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
  const recording = await run('read', (onProgress) =>
    readRecording(request.recording, request.channels, onProgress).catch(describe('Recording')),
  )
  let { eeg, emg } = recording
  warnings.push(...recording.warnings)
  // otherwise, the user might think that their labels were lost
  if (recording.hasAnnotations && !labelFile) {
    warnings.push("This file contains annotations, which can't be imported as labels.")
  }
  const bridge = await run('start', requireBridge)

  const originalRates = recording.samplingRates ?? {
    eeg: request.samplingRate,
    emg: request.samplingRate,
  }
  const [nEpochs, eegPlan, emgPlan] = bridge.plan_recording(
    eeg.length,
    originalRates.eeg,
    emg.length,
    originalRates.emg,
    epochLength,
    config,
  )
  // these might differ slightly from the original rates, so that epochs have equal lengths
  const [eegResampled, eegRate, eegLength] = eegPlan
  const [emgResampled, emgRate, emgLength] = emgPlan

  let labels = new Int8Array(nEpochs).fill(-1)
  let confidence: PreparedRecording['confidence'] = null
  if (labelFile) {
    const [checkedLabels, checkedConfidence, message] = bridge.check_labels(
      labelFile.labels,
      labelFile.confidence ?? undefined,
      eegLength,
      eegRate,
      epochLength,
    )
    labels = checkedLabels
    confidence = checkedConfidence ?? null
    if (message) warnings.push(message)
  }

  /** Resample one signal, freeing the memory used by the original as we go. */
  const resample = (
    signal: ChunkedSignal,
    nResampled: number,
    onProgress: (fraction: number) => void,
  ) => {
    const output = new ChunkedSignal()
    bridge.resample(
      (start, stop) => {
        signal.discardBefore(start)
        return signal.read(start, stop)
      },
      signal.length,
      nResampled,
      (chunk) => {
        output.append(chunk)
        onProgress(output.length / nResampled)
      },
    )
    return output
  }
  const resampleEeg = eegRate !== originalRates.eeg
  const resampleEmg = emgRate !== originalRates.emg
  if (resampleEeg || resampleEmg) {
    await run('resample', (onProgress) => {
      if (resampleEeg) eeg = resample(eeg, eegResampled, (fraction) => onProgress(fraction / 2))
      if (resampleEmg) {
        emg = resample(emg, emgResampled, (fraction) => onProgress(0.5 + fraction / 2))
      }
    })
  }
  eeg.resize(eegLength)
  emg.resize(emgLength)

  const [spectrogram, frequencyRanges] = await run('spectrogram', (onProgress) =>
    bridge.make_spectrogram(
      (start, stop) => eeg.read(start, stop),
      eegLength,
      eegRate,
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
      emgLength,
      emgRate,
      epochLength,
      config,
      onProgress,
    ),
  )

  const describeSignal = (signal: ChunkedSignal): TransferredSignal => ({
    blocks: signal.blocks,
    length: signal.length,
    samplesPerEpoch: signal.length / nEpochs,
    display: getDisplayScale(signal),
  })
  return {
    eeg: describeSignal(eeg),
    emg: describeSignal(emg),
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

/** Models that were opened. They're small, and there are rarely more than one or two. */
const models: { model: ClassificationModel; epochsPerImage: number }[] = []

let lastRun: Promise<unknown> = Promise.resolve()

/** Only run one model at a time. The user can start again before the last run is finished. */
function runModel(...args: [ClassificationModel, ...Parameters<ClassificationModel['run']>]) {
  const [model, ...inputs] = args
  const run = lastRun.then(() => model.run(...inputs))
  lastRun = run.catch(() => {})
  return run
}

type TaskHandlers = {
  [Name in TaskName]: (
    input: Tasks[Name]['input'],
    onProgress: (fraction: number) => void,
  ) => Promise<Tasks[Name]['output']>
}

const tasks: TaskHandlers = {
  /** Read a classification model, and make sure that it runs. */
  async 'open-model'(file) {
    // these can be downloaded at the same time
    const enginePromise = getEngine().catch((error) => {
      throw new Error(
        "The software for automatic scoring couldn't be downloaded. Check your internet " +
          'connection and try again.',
        { cause: error },
      )
    })
    const [contents, bridge, engine] = await Promise.all([
      file.arrayBuffer(),
      requireBridge(),
      enginePromise,
    ])
    const [infoJSON, imageHeight, weights] = bridge.read_model(new Uint8Array(contents))
    const info = parseModelInfo(infoJSON)
    const { epochsPerImage } = info
    const model = new ClassificationModel(engine, epochsPerImage, weights)
    // this fails if the sizes of the layers don't match
    const image = new Uint8Array(imageHeight * epochsPerImage)
    await runModel(model, image, imageHeight).catch((error) => {
      throw new Error("This model can't be used, because its layers have unexpected sizes.", {
        cause: error,
      })
    })
    const id = models.push({ model, epochsPerImage }) - 1
    return { id, info }
  },

  async 'open-calibration'(file) {
    const bridge = await requireBridge()
    const calibration = await readCalibration(file)
    bridge.check_calibration(calibration.means, calibration.sds)
    return calibration
  },

  async 'create-calibration'(labels) {
    const bridge = await requireBridge()
    const [means, sds] = bridge.create_calibration(labels)
    return { means, sds }
  },

  async score(request, onProgress) {
    const bridge = await requireBridge()
    const { model, epochsPerImage } = models[request.modelId]
    const { means, sds } = request.calibration
    const [image, height] = bridge.create_model_image(means, sds, epochsPerImage)
    const [labels, confidence] = bridge.create_labels(
      await runModel(model, image, height, onProgress),
      request.labels,
      request.onlyOverwriteUndefined,
      request.minBoutLength,
    )
    return { labels, confidence }
  },
}

async function runTask<Name extends TaskName>(
  id: number,
  name: Name,
  input: Tasks[Name]['input'],
): Promise<void> {
  try {
    const output = await tasks[name](input, (fraction) =>
      post({ type: 'task-progress', id, fraction }),
    )
    post({ type: 'task-done', id, output })
  } catch (error) {
    console.error(error)
    post({ type: 'task-error', id, message: describeError(error) })
  }
}

self.onmessage = async ({ data }: MessageEvent<WorkerRequest>) => {
  if (data.type === 'load') {
    pyodideURL = data.pyodideURL
    // if this fails, the error is reported when we need it
    getBridge().catch(() => {})
    return
  }
  if (data.type === 'task') {
    await runTask(data.id, data.name, data.input)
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
