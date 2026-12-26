import { loadPyodide } from 'pyodide'
import type { ModelInfo } from '../model'
import bridgeSource from './bridge.py?raw'
import type { Weight } from './inference'

// Parts of the Python package to include. These only depend on numpy and scipy.
const sources = import.meta.glob<string>(
  '../../../accusleepy/{__init__,bouts,brain_state_set,constants,inference,model_file,multitaper,preprocessing,training,validation}.py',
  { query: '?raw', import: 'default', eager: true },
)

type Reader = (start: number, stop: number) => Float32Array
type ProgressHandler = (fraction: number) => void
type Floats = Float32Array<ArrayBuffer>
type FrequencyRangeTuple = [
  maxFrequency: number,
  nFrequencies: number,
  colorMin: number,
  colorMax: number,
]

type SignalPlan = [nResampled: number, samplingRate: number, length: number]

/** Functions defined in bridge.py */
export interface Bridge {
  plan_recording(
    eegSamples: number,
    eegSamplingRate: number,
    emgSamples: number,
    emgSamplingRate: number,
    epochLength: number,
    config: string,
    forTraining: boolean,
  ): [nEpochs: number, eeg: SignalPlan, emg: SignalPlan]
  resample(
    read: Reader,
    nSamples: number,
    nResampled: number,
    onChunk: (chunk: Floats) => void,
  ): void
  check_labels(
    labels: Float64Array,
    confidence: Float64Array | undefined,
    nSamples: number,
    samplingRate: number,
    epochLength: number,
  ): [
    labels: Int8Array<ArrayBuffer>,
    confidence: Float64Array<ArrayBuffer> | undefined,
    message: string | undefined,
  ]
  make_spectrogram(
    read: Reader,
    nSamples: number,
    samplingRate: number,
    epochLength: number,
    onProgress: ProgressHandler,
  ): [spectrogram: Floats, ranges: [base: FrequencyRangeTuple, all: FrequencyRangeTuple]]
  make_emg_power(
    read: Reader,
    nSamples: number,
    samplingRate: number,
    epochLength: number,
    config: string,
    onProgress: ProgressHandler,
  ): Floats
  /** @returns metadata as JSON, the height of the model's input, and its weights */
  read_model(contents: Uint8Array): [info: string, imageHeight: number, weights: Weight[]]
  create_calibration(
    labels: Int8Array,
  ): [means: Float64Array<ArrayBuffer>, sds: Float64Array<ArrayBuffer>]
  /** @throws if the values can't be used */
  check_calibration(means: Float64Array, sds: Float64Array): void
  create_model_image(
    means: Float64Array,
    sds: Float64Array,
    epochsPerImage: number,
  ): [image: Uint8Array, height: number]
  create_labels(
    logits: Float32Array,
    existingLabels: Int8Array,
    onlyOverwriteUndefined: boolean,
    minBoutLength: number,
  ): [labels: Int8Array<ArrayBuffer>, confidence: Float64Array<ArrayBuffer>]
  /** @throws if there aren't enough of them to use the recording for training */
  check_training_labels(labels: Int8Array): void
  create_training_image(
    labels: Int8Array,
    epochsPerImage: number,
  ): [
    image: Uint8Array<ArrayBuffer>,
    height: number,
    classes: Int8Array<ArrayBuffer>,
    hadZeroVariance: boolean,
  ]
  create_parameters(nClasses: number): Weight[]
  convert_parameters(parameters: Weight[]): Weight[]
  calibrate_model(
    logits: Float32Array,
    classes: Uint8Array,
    nClasses: number,
  ): [temperature: number, correct: number[], total: number[]]
  /** @param temperature undefined if the model wasn't calibrated */
  write_model(
    parameters: Weight[],
    temperature: number | undefined,
    nSteps: number,
    epochLength: number,
    epochsPerImage: number,
    brainStates: string,
  ): Uint8Array<ArrayBuffer>
}

export const parseModelInfo = (info: string): ModelInfo => JSON.parse(info)

/** Start Python and import everything we need. */
export async function loadBridge(indexURL: string): Promise<Bridge> {
  const pyodide = await loadPyodide({ indexURL, packageBaseUrl: indexURL })
  await pyodide.loadPackage(['numpy', 'scipy'], { messageCallback: () => {} })

  pyodide.FS.mkdirTree('/app/accusleepy')
  for (const [path, source] of Object.entries(sources)) {
    pyodide.FS.writeFile(`/app/accusleepy/${path.split('/').pop()}`, source)
  }
  pyodide.FS.writeFile('/app/bridge.py', bridgeSource)
  // scipy.signal is imported lazily, but it's slow, so do it ahead of time
  pyodide.runPython('import sys; sys.path.insert(0, "/app"); import scipy.signal')
  return pyodide.pyimport('bridge') as Bridge
}

const OUT_OF_MEMORY = 'There is not enough memory for this recording'

/** Convert an exception to a message to show the user. */
export function describeError(error: unknown): string {
  if (error instanceof RangeError && /alloc|memory|length/i.test(error.message)) {
    return OUT_OF_MEMORY
  }
  const message = error instanceof Error ? error.message : String(error)
  if (!(error instanceof Error) || error.name !== 'PythonError') return message
  if (message.includes('MemoryError')) return OUT_OF_MEMORY
  // keep only the last line of the traceback, without the exception's type
  const lastLine = message.trimEnd().split('\n').pop() ?? message
  return lastLine.replace(/^ValueError: /, '')
}
