import './style.css'
import { DEFAULT_EPOCH_LENGTH } from './config'
import { ScoringScreen } from './scoring'
import type { PreparedRecording, Stage, WorkerMessage, WorkerRequest } from './worker/protocol'

const STAGE_NAMES: Record<Stage, string> = {
  read: 'Reading the recording',
  start: 'Loading Python',
  resample: 'Resampling',
  spectrogram: 'Creating the spectrogram',
  emg: 'Processing the EMG',
}

const form = document.querySelector<HTMLFormElement>('#open')!
const recordingInput = form.querySelector<HTMLInputElement>('#recording')!
const labelsInput = form.querySelector<HTMLInputElement>('#labels')!
const samplingRateInput = form.querySelector<HTMLInputElement>('#sampling-rate')!
const epochLengthInput = form.querySelector<HTMLInputElement>('#epoch-length')!
const fieldset = form.querySelector<HTMLFieldSetElement>('fieldset')!
const progress = form.querySelector<HTMLElement>('#progress')!
const progressBar = progress.querySelector('progress')!
const progressText = progress.querySelector('span')!
const errorText = form.querySelector<HTMLElement>('#error')!
const scoring = document.querySelector<HTMLElement>('#scoring')!

/** Show measurements of how fast the app is, for testing. */
const showPerformance = new URLSearchParams(location.search).has('performance')
let loadTime = 0
let openedAt = 0

epochLengthInput.value = String(DEFAULT_EPOCH_LENGTH)

const worker = new Worker(new URL('./worker/worker.ts', import.meta.url), { type: 'module' })
const send = (request: WorkerRequest) => worker.postMessage(request)
send({ type: 'load', pyodideURL: new URL('pyodide/', document.baseURI).href })

function showError(message: string): void {
  errorText.textContent = message
  errorText.hidden = false
  progress.hidden = true
  fieldset.disabled = false
}

worker.onmessage = ({ data }: MessageEvent<WorkerMessage>) => {
  switch (data.type) {
    case 'ready':
      loadTime = data.milliseconds
      break
    case 'progress':
      progressText.textContent = `${STAGE_NAMES[data.stage]}…`
      progressBar.value = data.fraction
      break
    case 'opened':
      showScoringScreen(data.recording)
      break
    case 'error':
      showError(data.message)
      break
  }
}
worker.onerror = (event) => showError(event.message || 'The background process failed to start')

form.addEventListener('submit', (event) => {
  event.preventDefault()
  const recording = recordingInput.files?.[0]
  if (!recording) return
  errorText.hidden = true
  progress.hidden = false
  fieldset.disabled = true
  openedAt = performance.now()
  send({
    type: 'open',
    request: {
      recording,
      labels: labelsInput.files?.[0] ?? null,
      samplingRate: samplingRateInput.valueAsNumber,
      epochLength: epochLengthInput.valueAsNumber,
    },
  })
})

function showScoringScreen(recording: PreparedRecording): void {
  const recordingName = recordingInput.files![0].name
  const labelName =
    labelsInput.files?.[0]?.name ?? `${recordingName.replace(/\.[^.]*$/, '')}_labels.csv`
  document.querySelector('#recording-name')!.textContent = recordingName
  const warnings = document.querySelector<HTMLElement>('#warnings')!
  warnings.textContent = recording.warnings.join(' ')
  warnings.hidden = recording.warnings.length === 0

  form.hidden = true
  scoring.hidden = false
  const screen = new ScoringScreen(recording, labelName)
  if (showPerformance) reportPerformance(screen, recording)
}

function reportPerformance(screen: ScoringScreen, { timings }: PreparedRecording): void {
  const element = document.querySelector<HTMLElement>('#performance')!
  const openTime = performance.now() - openedAt
  const seconds = (milliseconds: number) => `${(milliseconds / 1000).toFixed(1)} s`
  const stages = Object.entries(timings).map(([stage, time]) => `${stage} ${seconds(time)}`)
  element.hidden = false
  Object.assign(window, {
    accusleepy: { screen, loadTime, openTime, timings },
  })
  setInterval(() => {
    const { count, ...values } = screen.timer.statistics
    const updates = Object.entries(values).map(([name, time]) => `${name} ${time.toFixed(1)}`)
    element.textContent =
      `Python loaded in ${seconds(loadTime)} | opened in ${seconds(openTime)}: ` +
      `${stages.join(', ')} | last ${count} updates (ms): ${updates.join(', ')}`
  }, 500)
}
