import './style.css'
import { AutomaticScoringDialog } from './automatic'
import type { AppOpenRequest, Backend } from './backend'
import { BatchScreen } from './batch'
import { ChannelPicker } from './channels'
import { type Config, DEFAULT_CONFIG, loadConfig } from './config'
import { clearFocusWhenDialogsClose, getElement, openDialog, showFilename } from './dom'
import { LocalBackend } from './local/backend'
import { connectDrops } from './local/drop'
import { connectLocalPage } from './local/page'
import { isLocal } from './local/server'
import { encodeConfidence, RecoveryStore } from './recovery'
import { canOverwriteFiles, LabelSaver, type SaveLocation } from './save'
import { ScoringScreen } from './scoring'
import { SettingsDialog } from './settings'
import { connectSplitter } from './splitter'
import { getStorage } from './storage'
import { connectTheme } from './theme'
import { TrainingScreen } from './training'
import { WorkerBackend } from './worker/backend'
import type { PreparedRecording, Stage } from './worker/protocol'

const STAGE_NAMES: Record<Stage, string> = {
  read: 'Reading the recording',
  start: 'Loading Python',
  resample: 'Resampling',
  spectrogram: 'Creating the spectrogram',
  emg: 'Processing the EMG',
}

/** Settings for the files in public/sample */
const SAMPLE = { samplingRate: 256, epochLength: 2.5 }

const start = getElement('start')
const form = getElement<HTMLFormElement>('open')
const recordingInput = getElement<HTMLInputElement>('recording')
const labelsInput = getElement<HTMLInputElement>('labels')
const samplingRateInput = getElement<HTMLInputElement>('sampling-rate')
const epochLengthInput = getElement<HTMLInputElement>('epoch-length')
const fieldset = form.querySelector('fieldset')!
const progress = getElement('progress')
const progressBar = progress.querySelector('progress')!
const progressText = progress.querySelector('span')!
const errorText = getElement('error')
const guide = getElement<HTMLDialogElement>('guide')
const training = getElement('training')
const batch = getElement('batch')

/** Keys in local storage that are set after the user dismisses these messages */
const WELCOME_KEY = 'accusleepy.welcome-dismissed'
const HINTS_KEY = 'accusleepy.hints-dismissed'

/** Show measurements of how fast the app is, for testing. */
const showPerformance = new URLSearchParams(location.search).has('performance')
let openedAt = 0

const backend: Backend = isLocal() ? new LocalBackend() : new WorkerBackend(showError)
if (isLocal()) {
  const fileInputs = [
    'recording',
    'labels',
    'model-file',
    'calibration-file',
    'add-files',
    'add-folder',
    'batch-add-files',
    'batch-add-folder',
    'batch-model-file',
    'open-list',
  ]
  connectLocalPage(
    fileInputs.map((id) => getElement<HTMLInputElement>(id)),
    ({ message }) => {
      if (!training.hidden) trainingScreen.showError(message)
      else if (!batch.hidden) batchScreen?.showError(message)
      else showError(message)
    },
  )
  connectDrops()
}

const channelPicker = new ChannelPicker(backend)
let config: Config = loadConfig((problem) => {
  // hosted settings can only be damaged by a new version of the app, but this file can be edited
  if (!isLocal()) return
  showError(
    `The settings in config.json can’t be used, so these are the defaults. ${problem.replace(/\.$/, '')}. ` +
      'Saving new settings will replace that file.',
  )
})

function showError(message: string): void {
  errorText.textContent = message
  errorText.hidden = false
  progress.hidden = true
  fieldset.disabled = false
}

/** @param fraction null if the duration is unknown */
function showProgress(text: string, fraction: number | null): void {
  // changing this only when necessary avoids repeating it to screen readers
  if (progressText.textContent !== text) progressText.textContent = text
  if (fraction === null) progressBar.removeAttribute('value')
  else progressBar.value = fraction
}

function startOpening(): void {
  errorText.hidden = true
  progress.hidden = false
  fieldset.disabled = true
  openedAt = performance.now()
}

async function open(request: AppOpenRequest): Promise<void> {
  try {
    const recording = await backend.open(request, (stage, fraction) =>
      // we can't tell how much of Python has loaded
      showProgress(`${STAGE_NAMES[stage]}…`, stage === 'start' ? null : fraction),
    )
    const labelLocation = request.labels && (await backend.getLabelLocation(request.labels))
    showScoringScreen(recording, request, labelLocation)
  } catch (error) {
    console.error(error)
    showError(error instanceof Error ? error.message : String(error))
  }
}

recordingInput.addEventListener('change', () =>
  channelPicker.setFile(backend.getFile(recordingInput)),
)

form.addEventListener('submit', async (event) => {
  event.preventDefault()
  // the user might have to choose channels, if the recording was only just selected
  await channelPicker.ready
  const recording = backend.getFile(recordingInput)
  if (!recording || fieldset.disabled || !form.reportValidity()) return
  startOpening()
  channelPicker.remember()
  await open({
    recording,
    labels: backend.getFile(labelsInput) ?? null,
    samplingRate: samplingRateInput.valueAsNumber,
    channels: channelPicker.choice,
    epochLength: epochLengthInput.valueAsNumber,
    config,
  })
})

getElement('open-sample').addEventListener('click', async () => {
  startOpening()
  showProgress('Downloading the sample recording…', null)
  try {
    const { recording, labels } = await backend.getSample()
    const { samplingRate, epochLength } = SAMPLE
    // the user's brain states might not match the ones in the sample
    const sampleConfig = {
      ...config,
      brain_states: DEFAULT_CONFIG.brain_states,
      emg_filter: DEFAULT_CONFIG.emg_filter,
    }
    await open({
      recording,
      labels,
      samplingRate,
      channels: null,
      epochLength,
      config: sampleConfig,
    })
  } catch (error) {
    console.error(error)
    showError("The sample recording couldn't be downloaded. Check your internet connection.")
  }
})

/** Show a message above the plots, or hide it if there's nothing to say. */
function showWarnings(messages: string[]): void {
  const warnings = getElement('warnings')
  warnings.querySelector('span')!.textContent = messages.join(' ')
  warnings.hidden = messages.length === 0
}

/** @param labelLocation the label file, if we can update it */
function showScoringScreen(
  recording: PreparedRecording,
  request: AppOpenRequest,
  labelLocation: SaveLocation | null,
): void {
  const { recording: file, labels: labelFile, epochLength, config: openedConfig } = request
  const name = file.name.replace(/\.[^.]*$/, '')
  const labelName = labelFile?.name ?? `${name}_labels.csv`
  // browsers don't tell us which folders these are in
  showFilename('recording-name', file.name)
  showFilename('label-name', labelFile?.name ?? 'New labels')
  showWarnings(recording.warnings)

  start.hidden = true
  getElement('scoring').hidden = false
  const saver = new LabelSaver(labelName, labelLocation)
  const digits = openedConfig.brain_states.map(({ digit }) => digit)
  const recovery = new RecoveryStore(file, epochLength, recording.labels.length, digits)
  const screen = new ScoringScreen(recording, openedConfig, saver, recovery)
  connectBackButton(screen)
  const getLabels = () => screen.state.labels
  new AutomaticScoringDialog(
    backend,
    { name, epochLength, config: openedConfig, getLabels },
    ({ labels, confidence, warning }) => {
      if (warning !== null) showWarnings([warning])
      screen.applyScores(labels, confidence)
    },
  )
  offerRecovery(screen, recovery)
  if (showPerformance) reportPerformance(screen, recording)
}

/**
 * Go back to the start, but ask first if there are unsaved changes.
 *
 * Browsers also show a warning when the page closes, but it asks about reloading or
 * leaving the site, which is confusing after pressing this button.
 */
function connectBackButton(screen: ScoringScreen): void {
  const dialog = getElement<HTMLDialogElement>('confirm-close')
  getElement('close-recording').addEventListener('click', (event) => {
    if (screen.state.hasUnsavedChanges) openDialog(dialog, event)
    else screen.close()
  })
  getElement('keep-scoring').addEventListener('click', () => dialog.close())
  getElement('close-anyway').addEventListener('click', () => screen.close())
}

/** If the page closed before labels were saved last time, offer to restore them. */
function offerRecovery(screen: ScoringScreen, recovery: RecoveryStore): void {
  const { labels, confidence } = screen.state
  const recovered = recovery.find()
  if (!recovered) return
  const hasSameConfidence =
    recovered.confidence === undefined ||
    encodeConfidence(recovered.confidence) === encodeConfidence(confidence)
  if (hasSameConfidence && recovered.labels.every((label, i) => label === labels[i])) {
    recovery.clear()
    return
  }
  const dialog = getElement<HTMLDialogElement>('recover')
  getElement('recover-time').textContent = new Date(recovered.time).toLocaleString([], {
    dateStyle: 'medium',
    timeStyle: 'short',
  })
  getElement('recover-restore').addEventListener('click', () => {
    dialog.close()
    screen.restoreLabels(recovered.labels, recovered.confidence)
  })
  getElement('recover-discard').addEventListener('click', () => {
    dialog.close()
    recovery.clear()
  })
  // new changes would replace the stored labels, so the user has to choose
  dialog.addEventListener('cancel', (event) => event.preventDefault())
  dialog.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') event.preventDefault()
  })
  dialog.showModal()
}

/** Close a dialog if the user clicks outside of it. Not every browser can do this yet. */
function closeOnOutsideClick(dialog: HTMLDialogElement): void {
  const isOutside = ({ clientX: x, clientY: y }: MouseEvent) => {
    const { left, right, top, bottom } = dialog.getBoundingClientRect()
    return x < left || x > right || y < top || y > bottom
  }
  // ignore drags that start inside, since the user might be selecting text
  let startedOutside = false
  dialog.addEventListener('pointerdown', (event) => {
    startedOutside = isOutside(event)
  })
  dialog.addEventListener('click', (event) => {
    if (startedOutside && isOutside(event)) dialog.close()
    startedOutside = false
  })
}

/** Show a message, unless the user dismissed it before. */
function connectDismissibleMessage(message: HTMLElement, key: string): void {
  const button = message.querySelector<HTMLElement>('.dismiss')!
  button.addEventListener('click', () => {
    // otherwise, WebKit can keep the focus on the hidden button
    button.blur()
    message.hidden = true
    try {
      getStorage().setItem(key, 'true')
    } catch (error) {
      console.warn("Couldn't remember that the message was dismissed:", error)
    }
  })
  try {
    message.hidden = getStorage().getItem(key) !== null
  } catch {
    // storage can be disabled
    message.hidden = false
  }
}

/** Open the guide. A button can have the ID of the section to show first. */
function openGuide(event: MouseEvent): void {
  const section = (event.currentTarget as HTMLElement).dataset.guide
  openDialog(guide, event)
  guide.scrollTop = 0
  if (section) getElement(section).scrollIntoView()
}

epochLengthInput.value = String(config.default_epoch_length)
const settings = new SettingsDialog(config, (newConfig) => {
  // keep what the user entered for this recording, unless they changed the default
  if (newConfig.default_epoch_length !== config.default_epoch_length) {
    epochLengthInput.value = String(newConfig.default_epoch_length)
  }
  config = newConfig
  trainingScreen.setConfig(newConfig)
  batchScreen?.setConfig(newConfig)
})
for (const button of document.querySelectorAll('[data-settings]')) {
  button.addEventListener('click', () => settings.open())
}

const trainingScreen = new TrainingScreen(backend, config, () => {
  training.hidden = true
  start.hidden = false
})
getElement('open-training').addEventListener('click', () => {
  start.hidden = true
  training.hidden = false
  scrollTo(0, 0)
  trainingScreen.open(samplingRateInput.value)
})

// browsers can't save labels next to recordings
const batchScreen = isLocal()
  ? new BatchScreen(backend, config, () => {
      batch.hidden = true
      start.hidden = false
    })
  : null
getElement('open-batch').addEventListener('click', () => {
  start.hidden = true
  batch.hidden = false
  scrollTo(0, 0)
  batchScreen?.open(samplingRateInput.value)
})

for (const button of document.querySelectorAll<HTMLElement>('[data-guide]')) {
  button.addEventListener('click', openGuide)
}
clearFocusWhenDialogsClose()
getElement('close-guide').addEventListener('click', () => guide.close())
closeOnOutsideClick(guide)
for (const button of document.querySelectorAll('[data-dismiss]')) {
  button.addEventListener('click', () => {
    button.closest<HTMLElement>('.notice')!.hidden = true
  })
}
getElement('copies-only').hidden = canOverwriteFiles()
connectDismissibleMessage(getElement('welcome'), WELCOME_KEY)
connectDismissibleMessage(getElement('hints'), HINTS_KEY)
connectSplitter()
connectTheme()

if (/mac/i.test(navigator.platform)) {
  for (const element of document.querySelectorAll('.mod')) element.textContent = '⌘'
}

function reportPerformance(screen: ScoringScreen, { timings }: PreparedRecording): void {
  const element = getElement('performance')
  const openTime = performance.now() - openedAt
  const seconds = (milliseconds: number) => `${(milliseconds / 1000).toFixed(1)} s`
  const stages = Object.entries(timings).map(([stage, time]) => `${stage} ${seconds(time)}`)
  element.hidden = false
  Object.assign(window, {
    accusleepy: { screen, loadTime: backend.loadTime, openTime, timings },
  })
  setInterval(() => {
    const { count, ...values } = screen.timer.statistics
    const updates = Object.entries(values).map(([name, time]) => `${name} ${time.toFixed(1)}`)
    element.textContent =
      `Python loaded in ${seconds(backend.loadTime)} | opened in ${seconds(openTime)}: ` +
      `${stages.join(', ')} | last ${count} updates (ms): ${updates.join(', ')}`
  }, 500)
}
