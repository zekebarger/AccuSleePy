import type { WorkerConfig } from '../config'
import type { ModelInfo } from '../model'
import type { ChannelChoice } from '../readers/edf'
import type { DisplayScale } from '../signal'

/** Settings and files needed to open a recording */
export interface OpenRequest {
  recording: File
  labels: File | null
  /** ignored if the recording is an EDF file, since those contain the sampling rate */
  samplingRate: number
  /** only for EDF files */
  channels: ChannelChoice | null
  epochLength: number
  config: WorkerConfig
}

/** Messages to the worker */
export type WorkerRequest =
  | { type: 'load'; pyodideURL: string }
  | { type: 'open'; request: OpenRequest }
  | { type: 'open-model'; file: File }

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
  | { type: 'model-opened'; model: ModelInfo }
  | { type: 'model-error'; message: string }
