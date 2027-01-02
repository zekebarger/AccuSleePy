// The screen with a list of recordings, and the things that can be done with it. This is the first
// screen in the native window. In the hosted app, it's only for training models.
import { type AppFile, type AppOpenRequest, type Backend, getOpenConfig } from './backend'
import { BatchScoring } from './batch'
import { checkLabelsForTraining, countEpochs, isMissing } from './checking'
import type { Config } from './config'
import {
  closeConfirmation,
  confirmChoice,
  getElement,
  getFormValues,
  setFormValues,
  updateProgress,
} from './dom'
import { runTask } from './local/backend'
import { isLocal } from './local/server'
import { type Log, type MessageKind, MessageLog, type StoredMessage } from './message-log'
import { getName, type ListState, RecordingList, type Row, type RowStatus } from './recordings'
import { ModelTraining } from './training'

/** Where to keep everything while the page reloads. It's gone after the window closes. */
const STORAGE_KEY = 'accusleepy.workspace'

/** @param fraction null if the duration is unknown */
export type ProgressHandler = (text: string, fraction: number | null) => void

/** The parts of this screen that scoring and training both need */
export interface ActionContext {
  backend: Backend
  list: RecordingList
  log: Log
  getConfig(): Config
  /** Get the epoch length that the user entered. This isn't a number if it's empty. */
  getEpochLength(): number
  /** Check everything again, after something changes. */
  update(): void
  /** Do something that takes a while. If it fails, the error is shown. */
  run(action: (onProgress: ProgressHandler, signal: AbortSignal) => Promise<void>): Promise<void>
}

/** Something that can be done with every recording in the list */
interface Action {
  /** Check whether a recording can be used, without reading the signals. It always has a file. */
  getStatus(row: Row): RowStatus
  /** Called after checking the recordings, or if the settings of the action change. */
  update(usable: Row[], isReady: boolean): void
}

type ActionName = 'batch' | 'training'

/** What has to be stored to show the same thing after the page is reloaded */
interface WorkspaceState {
  list: ListState
  fields: Record<string, string | boolean>
  action: ActionName
  batch: ReturnType<BatchScoring['getState']>
  messages: StoredMessage[]
}

interface WorkspaceOptions {
  backend: Backend
  config: Config
  /** Called when the user wants to score a recording manually. */
  onOpen: (request: Omit<AppOpenRequest, 'config'>, row: Row) => void
  /** Called when the user goes back to the start page. Only the hosted app has one. */
  onClose: () => void
}

export class Workspace {
  readonly #options: WorkspaceOptions
  readonly #screen = getElement('workspace')
  readonly #form = getElement<HTMLFormElement>('workspace-form')
  readonly #fieldsets = this.#form.querySelectorAll('fieldset')
  readonly #epochLength = getElement<HTMLInputElement>('workspace-epoch-length')
  readonly #samplingRate = getElement<HTMLInputElement>('workspace-sampling-rate')
  readonly #progress = getElement('workspace-progress')
  readonly #messages = new MessageLog((row) => this.#list.focusOn(row))
  readonly #list: RecordingList
  readonly #batch: BatchScoring
  readonly #training: ModelTraining
  readonly #actions: Record<ActionName, Action>
  #config: Config
  #action: ActionName = isLocal() ? 'batch' : 'training'
  /** for canceling whatever is happening now, if there is anything */
  #controller: AbortController | null = null
  /** whether the page was reloaded, so this isn't the first time that it's shown */
  readonly isRestored: boolean = isLocal() && sessionStorage.getItem(STORAGE_KEY) !== null

  constructor(options: WorkspaceOptions) {
    const { backend, config } = options
    this.#options = options
    this.#config = config
    const log: Log = (...message) => this.#log(...message)
    // Firefox can remember what was in the form before the page was reloaded
    this.#form.reset()
    this.#epochLength.value = String(config.default_epoch_length)
    this.#list = new RecordingList({
      backend,
      samplingRate: this.#samplingRate,
      onChange: () => this.#update(),
      onOpen: (row) => this.#open(row),
      onCreateCalibration: (row) => void this.#createCalibration(row),
      log,
    })
    const context: ActionContext = {
      backend,
      list: this.#list,
      log,
      getConfig: () => this.#config,
      getEpochLength: () => this.#epochLength.valueAsNumber,
      update: () => this.#update(),
      run: (action) => this.run(action),
    }
    this.#batch = new BatchScoring(context)
    this.#training = new ModelTraining(context, (file) => this.#batch.hasSavedLabels(file))
    this.#actions = { batch: this.#batch, training: this.#training }

    this.#connectTabs()
    // this includes the fields in the panel
    this.#form.addEventListener('input', () => this.#update())
    // pressing enter in a field shouldn't start anything
    this.#form.addEventListener('submit', (event) => event.preventDefault())
    getElement('cancel-action').addEventListener('click', () => this.#controller?.abort())
    getElement('close-workspace').addEventListener('click', () => void this.#close())
    window.addEventListener('beforeunload', (event) => {
      if (this.#controller || this.#training.hasUnsavedModel) event.preventDefault()
    })
    if (isLocal()) {
      this.#restoreState()
      // closing a recording reloads the page
      window.addEventListener('pagehide', () => this.#storeState())
    }
    this.#showAction(this.#action)
  }

  #connectTabs(): void {
    for (const name of ['batch', 'training'] as const) {
      const tab = getElement(`${name}-tab`)
      tab.addEventListener('click', () => this.#showAction(name))
      tab.addEventListener('keydown', ({ key }) => {
        if (key !== 'ArrowLeft' && key !== 'ArrowRight') return
        const other = name === 'batch' ? 'training' : 'batch'
        this.#showAction(other)
        getElement(`${other}-tab`).focus()
      })
    }
  }

  #showAction(name: ActionName): void {
    this.#action = name
    for (const other of ['batch', 'training'] as const) {
      const tab = getElement(`${other}-tab`)
      tab.setAttribute('aria-selected', String(other === name))
      tab.tabIndex = other === name ? 0 : -1
      getElement(`${other}-panel`).hidden = other !== name
    }
    this.#update()
  }

  #storeState(): void {
    const state: WorkspaceState = {
      list: this.#list.getState(),
      fields: getFormValues(this.#form),
      action: this.#action,
      batch: this.#batch.getState(),
      messages: this.#messages.getState(this.#list.rows),
    }
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  }

  #restoreState(): void {
    const text = sessionStorage.getItem(STORAGE_KEY)
    if (text === null) return
    const state: WorkspaceState = JSON.parse(text)
    this.#action = state.action
    // choosing a model file also changes one of the fields
    this.#batch.restoreModelFile(state.batch)
    setFormValues(this.#form, state.fields)
    this.#list.restoreState(state.list)
    this.#batch.restoreResults(state.batch)
    this.#messages.restoreState(state.messages, this.#list.rows)
  }

  /** @param samplingRate what the user entered on the start page, which might be empty */
  show(samplingRate = ''): void {
    this.#screen.hidden = false
    if (this.#samplingRate.value === '') {
      this.#samplingRate.value = samplingRate
      this.#samplingRate.dispatchEvent(new Event('input', { bubbles: true }))
    }
  }

  hide(): void {
    this.#screen.hidden = true
  }

  /** Use new settings. This can't happen while something else is happening. */
  setConfig(config: Config): void {
    const previous = this.#config
    this.#config = config
    // keep what the user entered, unless they changed the default
    if (config.default_epoch_length !== previous.default_epoch_length) {
      this.#epochLength.value = String(config.default_epoch_length)
    }
    this.#batch.changeDefaults(previous)
    this.#update()
  }

  /** Add a message. If it's about a recording, it starts with the recording's name. */
  #log(kind: MessageKind, text: string, row: Row | null = null): void {
    this.#messages.add(kind, row ? `${getName(row)}: ${text}` : text, row)
    // The user is waiting for this. Otherwise, they might be reading the previous messages.
    if (this.#controller) return
    if (kind === 'info') this.#messages.scrollToEnd()
    else this.#messages.reveal()
  }

  /** @param row the recording that caused it, if there is one */
  showError(error: unknown, row: Row | null = null): void {
    this.#log('error', error instanceof Error ? error.message : String(error), row)
    this.#messages.reveal()
  }

  /** Add files that were dropped on the window. */
  addDroppedFiles(files: AppFile[]): Promise<void> {
    return this.#list.addFiles(files)
  }

  /**
   * Do something that takes a while. If it fails, the error is shown.
   *
   * @param options.canCancel whether to show a button for canceling it
   * @param options.row the recording that it's about, if there's only one
   */
  async run(
    action: (onProgress: ProgressHandler, signal: AbortSignal) => Promise<void>,
    { canCancel = true, row = null }: { canCancel?: boolean; row?: Row | null } = {},
  ): Promise<void> {
    if (this.#controller) return
    const controller = new AbortController()
    this.#controller = controller
    this.#messages.scrollToEnd()
    this.#setDisabled(true)
    getElement('cancel-action').hidden = !canCancel
    const onProgress: ProgressHandler = (text, fraction) => {
      updateProgress(this.#progress, text, fraction)
      if (!this.#progress.hidden) return
      this.#progress.hidden = false
      this.#messages.reveal()
    }
    try {
      await action(onProgress, controller.signal)
    } catch (error) {
      if (controller.signal.aborted) this.#log('info', 'Canceled.')
      else this.showError(error, row)
    } finally {
      this.#controller = null
      this.#setDisabled(false)
      this.#progress.hidden = true
      // it might be asking whether to stop
      closeConfirmation()
      this.#update()
    }
  }

  /** The list and the messages can always be used. */
  #setDisabled(isDisabled: boolean): void {
    for (const fieldset of this.#fieldsets) fieldset.disabled = isDisabled
  }

  /** Whether something is running, like scoring or training. Only one thing can at a time. */
  get isBusy(): boolean {
    return this.#controller !== null
  }

  async #open(row: Row): Promise<void> {
    // the list still works while something else is happening
    if (this.#controller) return
    const problem = this.#checkEpochLength() ?? this.#list.getProblem(row)
    if (problem) {
      this.showError(problem, row)
      return
    }
    // opening a recording loses the current model, if there is one
    if (!(await this.#training.confirmDiscard())) return
    this.#list.rememberChannels([row])
    const { recording, labels } = row
    const request = {
      recording: recording!.file,
      // the file might not have been created yet
      labels: labels && isMissing(labels) ? null : labels,
      samplingRate: this.#list.getSamplingRate(row),
      channels: this.#list.getChannels(row),
      epochLength: this.#epochLength.valueAsNumber,
    }
    this.#options.onOpen(request, row)
  }

  /** Find out why a recording's labels can't be used for calibration, if there's a problem. */
  #getCalibrationProblem(row: Row): string | null {
    const problem = this.#checkEpochLength() ?? this.#list.getProblem(row)
    if (problem) return problem
    const { recording, labels } = row
    if (!labels || isMissing(labels)) {
      return (
        'To create a calibration file, choose a label file first. It needs at least a few minutes ' +
        'of each brain state.'
      )
    }
    const contents = this.#list.getLabelContents(labels)
    // if they're still being read, Python finds any problems
    if (!contents) return null
    if ('error' in contents) return contents.error
    const epochLength = this.#epochLength.valueAsNumber
    const nEpochs = countEpochs(recording!, this.#list.getSamplingRate(row), epochLength)
    return checkLabelsForTraining(contents.labels, this.#config.brain_states, nEpochs)
  }

  /** Create a calibration file from a recording's labels, without opening it. */
  async #createCalibration(row: Row): Promise<void> {
    const problem = this.#getCalibrationProblem(row)
    if (problem) {
      this.showError(problem, row)
      return
    }
    await this.run(
      async (onProgress, signal) => {
        const file = await this.#list.chooseNewFile(row, 'calibration')
        if (!file) return
        const text = 'Creating the calibration file…'
        onProgress(text, 0)
        this.#list.rememberChannels([row])
        const { warnings } = await runTask<{ warnings: string[] }>(
          'create-calibration-file',
          {
            recording: row.recording!.file,
            labels: row.labels,
            calibration: file,
            samplingRate: row.recording!.edf ? 0 : this.#list.getSamplingRate(row),
            channels: this.#list.getChannels(row),
            epochLength: this.#epochLength.valueAsNumber,
            config: getOpenConfig(this.#config),
          },
          (fraction) => onProgress(text, fraction),
          signal,
        )
        file.exists = true
        this.#list.setCalibration(row, file)
        this.#log('info', `Saved a calibration file to ${file.location}`, row)
        for (const text of warnings) this.#log('warning', text, row)
      },
      { row },
    )
  }

  async #close(): Promise<void> {
    if (this.#controller) {
      const stop = await confirmChoice(
        'Stop training?',
        'The model isn’t finished yet, so you’ll have to start again.',
        ['Keep training', 'Stop training'],
      )
      if (!stop) return
      this.#controller?.abort()
    } else if (!(await this.#training.confirmDiscard())) {
      return
    }
    this.hide()
    this.#options.onClose()
  }

  #checkEpochLength(): string | null {
    return this.#epochLength.valueAsNumber > 0 ? null : 'Enter the epoch length'
  }

  #getStatus(row: Row, action: Action): RowStatus {
    // the panel already shows that there isn't a file
    if (!row.recording) return { usable: false, text: '' }
    const problem = this.#list.getProblem(row) ?? this.#checkEpochLength()
    return problem === null ? action.getStatus(row) : { usable: false, text: problem }
  }

  /** Check everything again, after something changes. */
  #update(): void {
    // this can be called while the list is being created
    const action = this.#actions?.[this.#action]
    if (!action) return
    this.#messages.update(this.#list.rows)
    const { usable, isReady } = this.#list.update((row) => this.#getStatus(row, action))
    action.update(usable, isReady)
  }
}
