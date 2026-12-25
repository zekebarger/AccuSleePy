// Reads recordings and labels, and does everything that has to happen before they're plotted or
// used for training
import { readLabels } from '../readers/labels'
import { readRecording } from '../readers/recording'
import { ChunkedSignal } from '../signal'
import type { OpenRequest, Stage } from './protocol'
import { type Bridge, describeError } from './python'

type ProgressHandler = (fraction: number) => void
/** Runs part of the process, and reports its progress */
export type StageRunner = <T>(
  stage: Stage,
  action: (onProgress: ProgressHandler) => T | Promise<T>,
) => Promise<T>

export interface PreparedSignals {
  bridge: Bridge
  eeg: ChunkedSignal
  emg: ChunkedSignal
  nEpochs: number
  labels: Int8Array<ArrayBuffer>
  confidence: Float64Array<ArrayBuffer> | null
  warnings: string[]
  /** These have to be called in this order. The signals can be discarded afterwards. */
  makeSpectrogram: () => Promise<ReturnType<Bridge['make_spectrogram']>>
  makeEmgPower: () => Promise<ReturnType<Bridge['make_emg_power']>>
}

/** Mention which file has a problem. */
const describe = (name: string) => (error: unknown) => {
  const message = describeError(error)
  throw new Error(`${name}: ${message}`, { cause: error })
}

/** Resample one signal, freeing the memory used by the original as we go. */
function resample(
  bridge: Bridge,
  signal: ChunkedSignal,
  nResampled: number,
  onProgress: ProgressHandler,
): ChunkedSignal {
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

/**
 * Read a recording and its labels, and make sure that every epoch has the same length.
 *
 * Python keeps track of one recording at a time, so finish using it before calling this again.
 */
export async function prepareSignals(
  request: OpenRequest,
  loadBridge: () => Promise<Bridge>,
  run: StageRunner,
  forTraining = false,
): Promise<PreparedSignals> {
  const { epochLength } = request
  const config = JSON.stringify(request.config)
  const warnings: string[] = []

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
  const bridge = await run('start', loadBridge)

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
    forTraining,
  )
  // these might differ slightly from the original rates, so that epochs have equal lengths
  const [eegResampled, eegRate, eegLength] = eegPlan
  const [emgResampled, emgRate, emgLength] = emgPlan

  let labels = new Int8Array(nEpochs).fill(-1)
  let confidence: PreparedSignals['confidence'] = null
  if (labelFile) {
    const [checkedLabels, checkedConfidence, message] = bridge.check_labels(
      labelFile.labels,
      // these don't affect training, so it doesn't matter if they're invalid
      (forTraining ? null : labelFile.confidence) ?? undefined,
      eegLength,
      eegRate,
      epochLength,
    )
    labels = checkedLabels
    confidence = checkedConfidence ?? null
    if (message) warnings.push(message)
  }
  if (forTraining) bridge.check_training_labels(labels)

  const resampleEeg = eegRate !== originalRates.eeg
  const resampleEmg = emgRate !== originalRates.emg
  if (resampleEeg || resampleEmg) {
    await run('resample', (onProgress) => {
      if (resampleEeg) {
        eeg = resample(bridge, eeg, eegResampled, (fraction) => onProgress(fraction / 2))
      }
      if (resampleEmg) {
        emg = resample(bridge, emg, emgResampled, (fraction) => onProgress(0.5 + fraction / 2))
      }
    })
  }
  eeg.resize(eegLength)
  emg.resize(emgLength)

  return {
    bridge,
    eeg,
    emg,
    nEpochs,
    labels,
    confidence,
    warnings,
    makeSpectrogram: () =>
      run('spectrogram', (onProgress) =>
        bridge.make_spectrogram(
          (start, stop) => eeg.read(start, stop),
          eegLength,
          eegRate,
          epochLength,
          onProgress,
        ),
      ),
    makeEmgPower: () =>
      run('emg', (onProgress) =>
        bridge.make_emg_power(
          (start, stop) => emg.read(start, stop),
          emgLength,
          emgRate,
          epochLength,
          config,
          onProgress,
        ),
      ),
  }
}
