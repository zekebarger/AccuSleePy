// Reads and preprocesses recordings, so that the interface stays responsive.
import { readCalibration } from '../readers/calibration'
import { type ChunkedSignal, getDisplayScale } from '../signal'
import { BATCH_SIZE, ClassificationModel, getEngine } from './inference'
import { prepareSignals, type StageRunner } from './preparation'
import type {
  FrequencyRange,
  OpenRequest,
  PreparedRecording,
  Stage,
  TaskName,
  Tasks,
  TrainedModel,
  TransferredSignal,
  WorkerMessage,
  WorkerRequest,
} from './protocol'
import { type Bridge, describeError, loadBridge, parseModelInfo } from './python'
import { getClassWeights, splitImages, Trainer, TrainingImages } from './training'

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

/** Get ONNX Runtime, or explain why it isn't available. */
const requireEngine = () =>
  getEngine().catch((error) => {
    throw new Error(
      "The software for running models couldn't be downloaded. Check your internet " +
        'connection and try again.',
      { cause: error },
    )
  })

let lastPreparation: Promise<unknown> = Promise.resolve()

/** Only prepare one recording at a time, since Python can't keep track of more than that. */
function prepareInOrder<T>(action: () => Promise<T>): Promise<T> {
  const preparation = lastPreparation.then(action)
  lastPreparation = preparation.catch(() => {})
  return preparation
}

async function open(request: OpenRequest): Promise<PreparedRecording> {
  const timings: PreparedRecording['timings'] = {}
  const run: StageRunner = async (stage, action) => {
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

  const signals = await prepareSignals(request, requireBridge, run)
  const { eeg, emg, nEpochs, labels, confidence, warnings } = signals
  const [spectrogram, frequencyRanges] = await signals.makeSpectrogram()
  const [defaultRange, allFrequencies] = frequencyRanges.map(
    ([maxFrequency, nFrequencies, colorMin, colorMax]): FrequencyRange => ({
      maxFrequency,
      nFrequencies,
      colorRange: [colorMin, colorMax],
    }),
  )
  const emgPower = await signals.makeEmgPower()

  const describeSignal = (signal: ChunkedSignal): TransferredSignal => ({
    blocks: signal.blocks,
    length: signal.length,
    samplesPerEpoch: signal.length / nEpochs,
    display: getDisplayScale(signal),
  })
  return {
    eeg: describeSignal(eeg),
    emg: describeSignal(emg),
    epochLength: request.epochLength,
    labels,
    confidence,
    warnings,
    spectrogram,
    frequencyRanges: { default: defaultRange, all: allFrequencies },
    emgPower,
    timings,
  }
}

const channel = new MessageChannel()
const waiting: (() => void)[] = []
channel.port1.onmessage = () => waiting.shift()?.()

/**
 * Give the worker a chance to find out that a task was canceled. Browsers can make timers wait
 * for much longer than they should, especially if the page isn't visible, so don't use those.
 */
const receiveMessages = () =>
  new Promise<void>((resolve) => {
    waiting.push(resolve)
    channel.port2.postMessage(null)
  })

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
    signal: AbortSignal,
  ) => Promise<Tasks[Name]['output']>
}

/** When each stage starts, and how long it takes, as a proportion of the total */
const PROCESSING_STAGES: Record<Stage, { start: number; size: number }> = {
  read: { start: 0, size: 0.2 },
  start: { start: 0.2, size: 0 },
  resample: { start: 0.2, size: 0.1 },
  spectrogram: { start: 0.3, size: 0.6 },
  emg: { start: 0.9, size: 0.1 },
}

const tasks: TaskHandlers = {
  /** Read a classification model, and make sure that it runs. */
  async 'open-model'(file) {
    // these can be downloaded at the same time
    const [contents, bridge, engine] = await Promise.all([
      file.arrayBuffer(),
      requireBridge(),
      requireEngine(),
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

  async 'prepare-training'() {
    await Promise.all([requireBridge(), requireEngine()])
    return null
  },

  /** Convert a recording and its labels to images. Nothing else is kept. */
  'process-recording'(request, onProgress, signal) {
    const run: StageRunner = async (stage, action) => {
      const { start, size } = PROCESSING_STAGES[stage]
      await receiveMessages()
      signal.throwIfAborted()
      return action((fraction) => onProgress(start + size * fraction))
    }
    return prepareInOrder(async () => {
      const signals = await prepareSignals(request, requireBridge, run, true)
      const { bridge, eeg, emg, labels, warnings } = signals
      await signals.makeSpectrogram()
      eeg.resize(0)
      await signals.makeEmgPower()
      emg.resize(0)
      const [image, height, classes, hadZeroVariance] = bridge.create_training_image(
        labels,
        request.epochsPerImage,
      )
      if (hadZeroVariance) {
        warnings.push('Part of the EEG or EMG never changes, so one of them might be empty.')
      }
      return { image, height, classes, warnings }
    })
  },

  async train(request, onProgress, signal) {
    const { epochLength, epochsPerImage, brainStates, hyperparameters } = request
    if (request.modelType !== 'default')
      throw new Error('Use the desktop app for this type of model')
    const nClasses = brainStates.filter((state) => state.is_scored).length
    const [bridge, engine] = await Promise.all([requireBridge(), requireEngine()])
    const images = new TrainingImages(request.recordings, epochsPerImage)
    const { training, calibration } = splitImages(
      images.classes.length,
      request.calibrationFraction,
    )
    const trainingClasses = Uint8Array.from(training, (index) => images.classes[index])
    const trainer = await Trainer.create(engine.runtime, bridge.create_parameters(nClasses), {
      learningRate: hyperparameters.learning_rate,
      momentum: hyperparameters.momentum,
      classWeights: getClassWeights(trainingClasses, nClasses),
    })
    const nSteps = await trainer.train(images, training, hyperparameters, async (fraction) => {
      onProgress(fraction)
      await receiveMessages()
      signal.throwIfAborted()
    })

    const { parameters } = trainer
    let temperature: number | undefined
    let agreement: TrainedModel['agreement'] = null
    if (request.calibrationFraction > 0) {
      const weights = bridge.convert_parameters(parameters)
      const model = new ClassificationModel(engine, epochsPerImage, weights)
      const logits = new Float32Array(calibration.length * nClasses)
      for (let start = 0; start < calibration.length; start += BATCH_SIZE) {
        const batch = images.getBatch(calibration.subarray(start, start + BATCH_SIZE))
        const output = await model.classify(Float32Array.from(batch.images), images.height)
        logits.set(output, start * nClasses)
      }
      const calibrationClasses = Uint8Array.from(calibration, (index) => images.classes[index])
      const [best, correct, total] = bridge.calibrate_model(logits, calibrationClasses, nClasses)
      temperature = best
      agreement = total.map((count, i) => ({ correct: correct[i], total: count }))
    }
    const file = bridge.write_model(
      parameters,
      temperature,
      nSteps,
      epochLength,
      epochsPerImage,
      JSON.stringify(brainStates),
    )
    return { file, agreement }
  },
}

/** Tasks that haven't finished */
const controllers = new Map<number, AbortController>()

async function runTask<Name extends TaskName>(
  id: number,
  name: Name,
  input: Tasks[Name]['input'],
): Promise<void> {
  const controller = new AbortController()
  controllers.set(id, controller)
  const { signal } = controller
  try {
    const onProgress = (fraction: number) => post({ type: 'task-progress', id, fraction })
    const output = await tasks[name](input, onProgress, signal)
    post({ type: 'task-done', id, output })
  } catch (error) {
    // the page already knows if it was canceled
    if (signal.aborted) return
    console.error(error)
    post({ type: 'task-error', id, message: describeError(error) })
  } finally {
    controllers.delete(id)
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
  if (data.type === 'cancel-task') {
    controllers.get(data.id)?.abort()
    return
  }
  try {
    const recording = await prepareInOrder(() => open(data.request))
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
