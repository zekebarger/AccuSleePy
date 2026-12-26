import type { BrainState, Hyperparameters, WorkerConfig } from '../config'
import type { ModelInfo } from '../model'
import type { ChannelChoice } from '../readers/edf'
import type { DisplayScale } from '../signal'

/**
 * Settings and files needed to open a recording. In the native window, the files stay outside of
 * the page (see local/server.ts).
 */
export interface OpenRequest<FileType = File> {
  recording: FileType
  labels: FileType | null
  /** ignored if the recording is an EDF file, since those contain the sampling rate */
  samplingRate: number
  /** only for EDF files */
  channels: ChannelChoice | null
  epochLength: number
  config: WorkerConfig
}

/** The mean and standard deviation of each feature, for one subject */
export interface Calibration {
  means: Float64Array<ArrayBuffer>
  sds: Float64Array<ArrayBuffer>
}

export interface ScoringRequest {
  /** from the "open-model" task */
  modelId: number
  calibration: Calibration
  /** the current labels */
  labels: Int8Array
  onlyOverwriteUndefined: boolean
  /** seconds */
  minBoutLength: number
}

/** Settings and files needed to use a recording to train a model */
export interface ProcessingRequest<FileType = File> extends OpenRequest<FileType> {
  labels: FileType
  epochsPerImage: number
}

/** A recording that's ready to be used for training. It's about 1 MB for 4 hours. */
export interface TrainingRecording {
  /** output of format_img() in Python, by row. It includes padding. */
  image: Uint8Array<ArrayBuffer>
  /** number of rows in the image */
  height: number
  /** the class of each epoch, or -1 if it shouldn't be used */
  classes: Int8Array<ArrayBuffer>
  /** things the user should know about, that didn't prevent it from being processed */
  warnings: string[]
}

/**
 * Where the epoch that a model scores is in each image. It's in the center by default, or at the end
 * for real-time scoring.
 */
export type ModelType = 'default' | 'real-time'

export interface TrainingRequest<RecordingType = TrainingRecording> {
  recordings: RecordingType[]
  epochLength: number
  /** must be the same as when the recordings were processed */
  epochsPerImage: number
  brainStates: BrainState[]
  hyperparameters: Hyperparameters
  /** proportion of epochs to use for calibrating confidence scores, instead of training */
  calibrationFraction: number
  /** The hosted app can only train models with the "default" type. */
  modelType: ModelType
}

export interface TrainedModel {
  /** contents of a .pth file */
  file: Uint8Array<ArrayBuffer>
  /**
   * How often the model agreed with the labels in the calibration set, for each brain state
   * that's scored. null if there wasn't a calibration set.
   */
  agreement: { correct: number; total: number }[] | null
}

/**
 * Things the worker can do, with their inputs and outputs. All of them need a recording to be
 * open, except for the ones related to training. Those would interfere with it.
 *
 * In the native window, Python does these instead (see accusleepy/window/server.py). It has its own
 * types of files and processed recordings.
 */
export interface Tasks<FileType = File, RecordingType = TrainingRecording> {
  'open-model': { input: Blob | FileType; output: { id: number; info: ModelInfo } }
  'open-calibration': { input: FileType; output: Calibration }
  /** the input is the current labels */
  'create-calibration': { input: Int8Array; output: Calibration }
  score: {
    input: ScoringRequest
    output: { labels: Int8Array<ArrayBuffer>; confidence: Float64Array<ArrayBuffer> }
  }
  /** download everything that's needed for training, to find problems early */
  'prepare-training': { input: null; output: null }
  'process-recording': { input: ProcessingRequest<FileType>; output: RecordingType }
  train: { input: TrainingRequest<RecordingType>; output: TrainedModel }
}

export type TaskName = keyof Tasks

/** Messages to the worker */
export type WorkerRequest =
  | { type: 'load'; pyodideURL: string }
  | { type: 'open'; request: OpenRequest }
  | { type: 'task'; id: number; name: TaskName; input: Tasks[TaskName]['input'] }
  | { type: 'cancel-task'; id: number }

export type Stage = 'start' | 'read' | 'resample' | 'spectrogram' | 'emg'

/** A signal, in a form that can be sent between threads without copying it */
export interface TransferredSignal {
  blocks: Float32Array<ArrayBuffer>[]
  length: number
  /** the signals can have different sampling rates, but this is always an integer */
  samplesPerEpoch: number
  display: DisplayScale
}

/** Part of the spectrogram, starting from 0 Hz */
export interface FrequencyRange {
  /** in Hz */
  maxFrequency: number
  nFrequencies: number
  /** power at the ends of the colormap */
  colorRange: [number, number]
}

export interface PreparedRecording {
  eeg: TransferredSignal
  emg: TransferredSignal
  epochLength: number
  labels: Int8Array<ArrayBuffer>
  /** how confident the classification model was in each label, from 0 to 1 */
  confidence: Float64Array<ArrayBuffer> | null
  /** things the user should know about, that didn't prevent the file from opening */
  warnings: string[]
  /** power in each epoch: [epoch 0 frequency 0, epoch 0 frequency 1, ...] */
  spectrogram: Float32Array<ArrayBuffer>
  /** what the spectrogram can display. These are the same if the sampling rate is very low. */
  frequencyRanges: { default: FrequencyRange; all: FrequencyRange }
  emgPower: Float32Array<ArrayBuffer>
  /** milliseconds spent on each stage */
  timings: Partial<Record<Stage, number>>
}

/** Messages from the worker */
export type WorkerMessage =
  | { type: 'ready'; milliseconds: number }
  | { type: 'progress'; stage: Stage; fraction: number }
  | { type: 'opened'; recording: PreparedRecording }
  | { type: 'error'; message: string }
  | { type: 'task-progress'; id: number; fraction: number }
  | { type: 'task-done'; id: number; output: Tasks[TaskName]['output'] }
  | { type: 'task-error'; id: number; message: string }
