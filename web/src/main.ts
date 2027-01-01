import './style.css'
import { AutomaticScoringDialog } from './automatic'
import type { AppOpenRequest, Backend } from './backend'
import { ChannelPicker } from './channels'
import { type Config, DEFAULT_CONFIG, loadConfig, type SettingsGroup } from './config'
import {
  clearFocusWhenDialogsClose,
  getElement,
  openDialog,
  showFilename,
  updateProgress,
} from './dom'
import { LocalBackend } from './local/backend'
import { connectDrops } from './local/drop'
import { connectLocalPage } from './local/page'
import { isLocal } from './local/server'
import type { Row } from './recordings'
import { encodeConfidence, RecoveryStore } from './recovery'
import { canOverwriteFiles, LabelSaver, type SaveLocation } from './save'
import { ScoringScreen } from './scoring'
import { SettingsDialog } from './settings'
import { connectSplitter } from './splitter'
import { getStorage } from './storage'
import { connectTheme } from './theme'
import { connectUpdates } from './updates'
import { fetchSample, WorkerBackend } from './worker/backend'
import type { PreparedRecording, Stage } from './worker/protocol'
import { type ProgressHandler, Workspace } from './workspace'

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
const errorText = getElement('error')

/** Keys in local storage that are set after the user dismisses these messages */
const WELCOME_KEY = 'accusleepy.welcome-dismissed'
const HINTS_KEY = 'accusleepy.hints-dismissed'

/** Show measurements of how fast the app is, for testing. */
const showPerformance = new URLSearchParams(location.search).has('performance')
let openedAt = 0

const backend: Backend = isLocal() ? new LocalBackend() : new WorkerBackend(showError)

const channelPicker = new ChannelPicker(backend)
let configProblem: string | null = null
let config: Config = loadConfig((problem) => {
  // hosted settings can only be damaged by a new version of the app, but this file can be edited
  if (!isLocal()) return
  configProblem =
    `The settings in config.json can’t be used, so these are the defaults. ${problem.replace(/\.$/, '')}. ` +
    'Saving new settings will replace that file.'
})

function showError(message: string): void {
  errorText.textContent = message
  errorText.hidden = false
  progress.hidden = true
  fieldset.disabled = false
}

/** Open a recording from the start page. If this fails, the error is shown there. */
async function runOnStartPage(action: (onProgress: ProgressHandler) => Promise<void>) {
  errorText.hidden = true
  progress.hidden = false
  fieldset.disabled = true
  try {
    await action((text, fraction) => updateProgress(progress, text, fraction))
  } catch (error) {
    console.error(error)
    showError(error instanceof Error ? error.message : String(error))
  }
}

/** @param row where the recording is in the list. The hosted app doesn't have one. */
async function open(
  request: AppOpenRequest,
  onProgress: ProgressHandler,
  row: Row | null = null,
): Promise<void> {
  openedAt = performance.now()
  const recording = await backend.open(request, (stage, fraction) =>
    // we can't tell how much of Python has loaded
    onProgress(`${STAGE_NAMES[stage]}…`, stage === 'start' ? null : fraction),
  )
  // the label file in the list might not exist yet
  const labels = row?.labels ?? request.labels
  const labelLocation = labels && (await backend.getLabelLocation(labels))
  showScoringScreen(recording, { ...request, labels }, labelLocation, row)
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
  channelPicker.remember()
  const request = {
    recording,
    labels: backend.getFile(labelsInput) ?? null,
    samplingRate: samplingRateInput.valueAsNumber,
    channels: channelPicker.choice,
    epochLength: epochLengthInput.valueAsNumber,
    config,
  }
  await runOnStartPage((onProgress) => open(request, onProgress))
})

async function openSample(onProgress: ProgressHandler): Promise<void> {
  onProgress('Downloading the sample recording…', null)
  const { recording, labels } = await fetchSample().catch((error) => {
    throw new Error(
      "The sample recording couldn't be downloaded. Check your internet connection.",
      { cause: error },
    )
  })
  const { samplingRate, epochLength } = SAMPLE
  // the user's brain states might not match the ones in the sample
  const sampleConfig = {
    ...config,
    brain_states: DEFAULT_CONFIG.brain_states,
    emg_filter: DEFAULT_CONFIG.emg_filter,
  }
  const request = {
    recording,
    labels,
    samplingRate,
    channels: null,
    epochLength,
    config: sampleConfig,
  }
  await open(request, onProgress)
}

getElement('open-sample').addEventListener('click', () => void runOnStartPage(openSample))

/** Show a message above the plots, or hide it if there's nothing to say. */
function showWarnings(messages: string[]): void {
  const warnings = getElement('warnings')
  warnings.querySelector('span')!.textContent = messages.join(' ')
  warnings.hidden = messages.length === 0
}

/**
 * @param labelLocation the label file, if we can update it
 * @param row where the recording is in the list. This keeps track of the files that are saved.
 */
function showScoringScreen(
  recording: PreparedRecording,
  request: AppOpenRequest,
  labelLocation: SaveLocation | null,
  row: Row | null,
): void {
  const { recording: file, labels: labelFile, epochLength, config: openedConfig } = request
  const name = file.name.replace(/\.[^.]*$/, '')
  const labelName = labelFile?.name ?? `${name}_labels.csv`
  // browsers don't tell us which folders these are in
  showFilename('recording-name', file.name)
  showFilename('label-name', labelFile?.name ?? 'New labels')
  showWarnings(recording.warnings)

  start.hidden = true
  workspace.hide()
  getElement('scoring').hidden = false
  const saver = new LabelSaver(labelName, labelLocation, ({ file }) => {
    if (row && file) row.labels = file
  })
  const digits = openedConfig.brain_states.map(({ digit }) => digit)
  const recovery = new RecoveryStore(file, epochLength, recording.labels.length, digits)
  const screen = new ScoringScreen(recording, openedConfig, saver, recovery)
  connectBackButton(screen)
  const getLabels = () => screen.state.labels
  new AutomaticScoringDialog(
    backend,
    {
      name,
      epochLength,
      config: openedConfig,
      getLabels,
      onCalibrationSaved: (calibration) => {
        if (row) row.calibration = calibration
      },
    },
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

/** Open one of the guides. A button has its ID, and can have the ID of the section to show first. */
function openGuide(event: MouseEvent): void {
  const { guide: id, section } = (event.currentTarget as HTMLElement).dataset
  const guide = getElement<HTMLDialogElement>(id!)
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
  workspace.setConfig(newConfig)
})
// a button can have the group of settings to show first
for (const button of document.querySelectorAll<HTMLElement>('[data-settings]')) {
  const group = (button.dataset.settings || undefined) as SettingsGroup | undefined
  button.addEventListener('click', () => settings.open(group))
}

if (isLocal()) {
  const fileInputs = [
    'add-recordings',
    'open-list',
    'choose-labels',
    'choose-calibration',
    'batch-model-file',
    'model-file',
    'calibration-file',
  ]
  connectLocalPage(
    fileInputs.map((id) => getElement<HTMLInputElement>(id)),
    (error) => workspace.showError(error),
  )
}

const workspace = new Workspace({
  backend,
  config,
  onOpen: (request, row) =>
    workspace.run((onProgress) => open({ ...request, config }, onProgress, row), {
      canCancel: false,
      row,
    }),
  onClose: () => {
    start.hidden = false
  },
})
if (isLocal()) {
  connectDrops(
    (files) => workspace.addDroppedFiles(files),
    (error) => workspace.showError(error),
  )
  // this is the first screen, so it needs the links from the start page
  getElement('workspace').append(start.querySelector('nav')!)
  const version = globalThis.accusleepyVersion
  if (version) {
    getElement('version').textContent = `Version ${version}`
    getElement('installed-version').textContent = `You have version ${version}.`
  }
  connectUpdates(workspace)
  start.hidden = true
  workspace.show()
  // the page is reloaded after closing a recording, but this only has to be explained once
  if (configProblem !== null && !workspace.isRestored) workspace.showError(configProblem)
} else {
  getElement('open-training').addEventListener('click', () => {
    start.hidden = true
    scrollTo(0, 0)
    workspace.show(samplingRateInput.value)
  })
}

for (const button of document.querySelectorAll<HTMLElement>('[data-guide]')) {
  button.addEventListener('click', openGuide)
}
clearFocusWhenDialogsClose()
for (const guide of document.querySelectorAll<HTMLDialogElement>('dialog.guide')) {
  guide.querySelector('[data-close-guide]')!.addEventListener('click', () => guide.close())
  closeOnOutsideClick(guide)
}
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
