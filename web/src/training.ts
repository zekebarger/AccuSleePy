// The screen for training a classification model
import type { AppTrainingRecording, Backend } from './backend'
import type { Config } from './config'
import {
  closeConfirmation,
  confirmChoice,
  createListItem,
  getElement,
  setButtonText,
  updateProgress,
} from './dom'
import { isLocal } from './local/server'
import { type AddedFile, checkLabelsForTraining, countEpochs, describeLocation } from './matching'
import type { ChannelChoice } from './readers/edf'
import { countLabels, describeCounts } from './readers/labels'
import { download } from './save'
import { formatCount, isMissing, RecordingTable, type Row, type RowStatus } from './table'
import type { TrainedModel } from './worker/protocol'

/** How long to wait before estimating how much time is left, in milliseconds */
const MIN_ESTIMATE_TIME = 3000

/** Settings that affect how a recording is processed */
interface ProcessingOptions {
  samplingRate: number
  channels: ChannelChoice | null
  epochLength: number
  epochsPerImage: number
  brain_states: Config['brain_states']
  emg_filter: Config['emg_filter']
}

/** The result of processing a recording. It can be used again if the options are the same. */
interface ProcessingResult {
  options: string
  labels: AddedFile
  output: AppTrainingRecording | null
  /** why it couldn't be processed */
  error: string | null
}

const getMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))

/** Describe how much time is left, given how long it took to finish a fraction of the work. */
export function describeTimeLeft(fraction: number, milliseconds: number): string {
  if (fraction <= 0 || milliseconds < MIN_ESTIMATE_TIME) return ''
  const seconds = (milliseconds / 1000) * (1 / fraction - 1)
  if (seconds < 60) return 'less than a minute left'
  const minutes = Math.round(seconds / 60)
  if (minutes < 90) return `about ${formatCount(minutes, 'minute')} left`
  return `about ${formatCount(Math.round(minutes / 60), 'hour')} left`
}

/** Suggest a name for a model, like "model_2.5s_2026-12-25.pth". */
export function getModelName(epochLength: number, date: Date): string {
  // the user's own date, not the one in UTC
  const parts = [date.getFullYear(), date.getMonth() + 1, date.getDate()]
  return `model_${epochLength}s_${parts.map((part) => String(part).padStart(2, '0')).join('-')}.pth`
}

/** Format a proportion as a percentage, without rounding up to 100%. */
export function formatPercent(count: number, total: number): string {
  if (total === 0) return '–'
  return `${(Math.floor((count / total) * 1000) / 10).toFixed(1)}%`
}

export class TrainingScreen {
  readonly #backend: Backend
  readonly #onClose: () => void
  readonly #form = getElement('training').querySelector('form')!
  readonly #fieldset = this.#form.querySelector('fieldset')!
  readonly #epochLength = getElement<HTMLInputElement>('training-epoch-length')
  readonly #samplingRate = getElement<HTMLInputElement>('training-sampling-rate')
  readonly #epochsPerImage = getElement<HTMLSelectElement>('epochs-per-image')
  readonly #calibrationFraction = getElement<HTMLSelectElement>('calibration-fraction')
  readonly #startButton = getElement<HTMLButtonElement>('start-training')
  readonly #progress = getElement('training-progress')
  readonly #error = getElement('training-error')
  readonly #resultSection = getElement('training-result')
  readonly #saveStatus = getElement('model-save-status')
  readonly #table: RecordingTable
  #config: Config
  /** what happened the last time that each recording was processed */
  readonly #results = new WeakMap<Row, ProcessingResult>()
  /** for canceling the current run, if there is one */
  #controller: AbortController | null = null
  #model: { file: TrainedModel['file']; name: string; saved: boolean } | null = null

  constructor(backend: Backend, config: Config, onClose: () => void) {
    this.#backend = backend
    this.#config = config
    this.#onClose = onClose
    // Firefox can remember what was in the form before the page was reloaded
    this.#form.reset()
    this.#epochLength.value = String(config.default_epoch_length)

    this.#table = new RecordingTable({
      name: 'training',
      inputs: ['add-files', 'add-folder'],
      backend,
      samplingRate: this.#samplingRate,
      onChange: () => this.#update(),
      onError: (message) => this.showError(message),
    })
    // this includes the menus and fields in the table
    this.#form.addEventListener('input', () => this.#update())
    this.#form.addEventListener('submit', (event) => {
      event.preventDefault()
      void this.#start()
    })
    getElement('cancel-training').addEventListener('click', () => this.#controller?.abort())
    getElement('save-model').addEventListener('click', () => void this.#save())
    getElement('close-training').addEventListener('click', () => void this.#close())
    window.addEventListener('beforeunload', (event) => {
      if (this.#controller || this.#hasUnsavedModel) event.preventDefault()
    })
  }

  get #hasUnsavedModel(): boolean {
    return this.#model !== null && !this.#model.saved
  }

  /** Use new settings. This can't happen during training. */
  setConfig(config: Config): void {
    // keep what the user entered, unless they changed the default
    if (config.default_epoch_length !== this.#config.default_epoch_length) {
      this.#epochLength.value = String(config.default_epoch_length)
    }
    this.#config = config
    this.#update()
  }

  /** @param samplingRate what the user entered on the start page, which might be empty */
  open(samplingRate: string): void {
    if (this.#samplingRate.value === '') {
      this.#samplingRate.value = samplingRate
      this.#samplingRate.dispatchEvent(new Event('input', { bubbles: true }))
    }
    this.#update()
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
    } else if (!(await this.#confirmDiscard())) {
      return
    }
    this.#clearResult()
    this.#onClose()
  }

  /** Make sure that it's OK to lose the current model, if there is one. */
  async #confirmDiscard(): Promise<boolean> {
    if (!this.#hasUnsavedModel) return true
    return confirmChoice(
      'Continue without saving the model?',
      'You haven’t saved the model that you trained, and it will be lost.',
      ['Keep the model', 'Continue without saving'],
    )
  }

  #getOptions(row: Row): ProcessingOptions {
    const { brain_states, emg_filter } = this.#config
    return {
      // EDF files have their own
      samplingRate: row.recording.edf ? 0 : this.#table.getSamplingRate(row),
      channels: this.#table.getChannels(row),
      epochLength: this.#epochLength.valueAsNumber,
      epochsPerImage: Number(this.#epochsPerImage.value),
      brain_states,
      emg_filter,
    }
  }

  /** Get the output from last time, if nothing has changed. */
  #getResult(row: Row): ProcessingResult | null {
    const result = this.#results.get(row)
    if (!result || result.labels !== row.labels) return null
    return result.options === JSON.stringify(this.#getOptions(row)) ? result : null
  }

  /** Check a recording and its labels, without reading the signals. */
  #getStatus(row: Row): RowStatus {
    const { recording, labels } = row
    const problem = (text: string): RowStatus => ({ usable: false, text })
    const { epochLength, samplingRate } = this.#getOptions(row)
    if (!recording.problem && !(epochLength > 0)) return problem('Enter the epoch length')
    const recordingProblem = this.#table.getProblem(row)
    if (recordingProblem) return problem(recordingProblem)
    if (!labels || isMissing(labels.file)) {
      return problem(this.#table.hasLabelFiles ? 'Choose a label file' : 'Add a label file')
    }
    const contents = this.#table.getLabelContents(labels)
    if (!contents) return { usable: null, text: 'Reading the labels…' }
    if ('error' in contents) return problem(contents.error)
    const { brain_states } = this.#config
    const nEpochs = countEpochs(recording, samplingRate, epochLength)
    const message = checkLabelsForTraining(contents.labels, brain_states, nEpochs)
    if (message) return problem(message)
    const error = this.#getResult(row)?.error
    if (error) return problem(error)
    return { usable: true, text: describeCounts(countLabels(contents.labels, brain_states)) }
  }

  /** Check everything again, after something changes. */
  #update(): void {
    const states = this.#config.brain_states.filter((state) => state.is_scored)
    getElement('training-states').textContent = new Intl.ListFormat('en').format(
      states.map(({ name }) => name),
    )
    const { usable, isReady } = this.#table.update((row) => this.#getStatus(row))
    const nUsable = usable.length
    const total = this.#table.rows.length
    this.#startButton.disabled = !isReady || nUsable === 0
    setButtonText(
      this.#startButton,
      nUsable > 0 && nUsable < total
        ? `Train with ${nUsable} of ${formatCount(total, 'recording')}`
        : 'Train',
    )
  }

  showError(message: string): void {
    this.#error.textContent = message
    this.#error.hidden = false
  }

  /** @param fraction null if the duration is unknown */
  #showProgress(text: string, fraction: number | null): void {
    updateProgress(this.#progress, text, fraction)
  }

  async #start(): Promise<void> {
    // pressing enter can submit the form even if its fields are disabled
    if (this.#controller || this.#startButton.disabled) return
    if (!(await this.#confirmDiscard())) return
    this.#clearResult()
    const controller = new AbortController()
    this.#controller = controller
    this.#error.hidden = true
    this.#fieldset.disabled = true
    this.#progress.hidden = false
    try {
      await this.#train(controller.signal)
    } catch (error) {
      if (!controller.signal.aborted) {
        this.showError(getMessage(error))
      }
    } finally {
      this.#controller = null
      this.#fieldset.disabled = false
      this.#progress.hidden = true
      // it might be asking whether to stop
      closeConfirmation()
      this.#update()
    }
  }

  async #train(signal: AbortSignal): Promise<void> {
    const rows = this.#table.rows.filter((row) => this.#getStatus(row).usable)
    const epochLength = this.#epochLength.valueAsNumber
    const epochsPerImage = Number(this.#epochsPerImage.value)
    const calibrationFraction = Number(this.#calibrationFraction.value)
    const { brain_states: brainStates, hyperparameters } = this.#config
    this.#table.rememberChannels(rows)

    // if this fails, it isn't because of one of the recordings
    this.#showProgress('Loading the software for training…', null)
    await this.#backend.tasks.run('prepare-training', null, undefined, signal)
    for (const [i, row] of rows.entries()) {
      if (this.#getResult(row)) continue
      const text = `Processing recording ${i + 1} of ${rows.length}: ${describeLocation(row.recording)}`
      this.#showProgress(text, i / rows.length)
      await this.#process(row, signal, (fraction) =>
        this.#showProgress(text, (i + fraction) / rows.length),
      )
      this.#update()
    }

    const outputs = rows.map((row) => this.#getResult(row)?.output)
    const recordings = outputs.filter((output) => output != null)
    if (recordings.length === 0) {
      throw new Error('None of the recordings could be used. The table explains why.')
    }
    this.#showProgress('Training…', 0)
    const start = performance.now()
    const model = await this.#backend.tasks.run(
      'train',
      {
        recordings,
        epochLength,
        epochsPerImage,
        brainStates,
        hyperparameters,
        calibrationFraction,
      },
      (fraction) => {
        const timeLeft = describeTimeLeft(fraction, performance.now() - start)
        this.#showProgress(timeLeft ? `Training… ${timeLeft}` : 'Training…', fraction)
      },
      signal,
    )
    this.#showResult(model, epochLength, rows)
  }

  /** Convert a recording to images. If this fails, the error is shown in the table. */
  async #process(
    row: Row,
    signal: AbortSignal,
    onProgress: (fraction: number) => void,
  ): Promise<void> {
    const { recording, labels } = row
    if (!labels) return
    const options = this.#getOptions(row)
    const { brain_states, emg_filter, ...others } = options
    const { epochs_to_show } = this.#config
    const result: ProcessingResult = {
      options: JSON.stringify(options),
      labels,
      output: null,
      error: null,
    }
    try {
      const request = {
        ...others,
        recording: recording.file,
        labels: labels.file,
        config: { brain_states, emg_filter, epochs_to_show },
      }
      result.output = await this.#backend.tasks.run(
        'process-recording',
        request,
        onProgress,
        signal,
      )
    } catch (error) {
      signal.throwIfAborted()
      result.error = getMessage(error)
    }
    this.#results.set(row, result)
  }

  /** @param rows recordings that seemed to be usable before they were processed */
  #showResult({ file, agreement }: TrainedModel, epochLength: number, rows: Row[]): void {
    this.#model = { file, name: getModelName(epochLength, new Date()), saved: false }
    const results = rows.map((row) => ({
      path: describeLocation(row.recording),
      result: this.#results.get(row)!,
    }))
    const nUsed = results.filter(({ result }) => result.output).length
    const nSkipped = results.length - nUsed
    getElement('training-summary').textContent =
      `It was trained with ${formatCount(nUsed, 'recording')}.` +
      (nSkipped > 0 ? ` ${formatCount(nSkipped, 'recording')} couldn’t be used:` : '')
    const problems = results.flatMap(({ path, result }) =>
      [result.error, ...(result.output?.warnings ?? [])]
        .filter((text) => text !== null)
        .map((text) => `${path}: ${text}`),
    )
    getElement('training-problems').replaceChildren(...problems.map(createListItem))

    const section = getElement('training-agreement')
    section.hidden = agreement === null
    if (agreement) {
      const names = this.#config.brain_states
        .filter((state) => state.is_scored)
        .map(({ name }) => name)
      const sum = (values: number[]) => values.reduce((total, value) => total + value, 0)
      const all = {
        correct: sum(agreement.map(({ correct }) => correct)),
        total: sum(agreement.map(({ total }) => total)),
      }
      const body = section.querySelector('tbody')!
      body.replaceChildren()
      for (const [i, { correct, total }] of [...agreement, all].entries()) {
        const row = body.insertRow()
        const header = document.createElement('th')
        header.scope = 'row'
        header.textContent = names[i] ?? 'Total'
        row.append(header)
        row.insertCell().textContent = formatPercent(correct, total)
        row.insertCell().textContent = total.toLocaleString('en')
      }
    }
    this.#saveStatus.textContent = ''
    this.#resultSection.hidden = false
    this.#resultSection.querySelector('h2')!.focus()
  }

  #clearResult(): void {
    this.#model = null
    this.#resultSection.hidden = true
  }

  async #save(): Promise<void> {
    const model = this.#model
    if (!model) return
    try {
      const name = await download(model.file, model.name, 'application/octet-stream')
      if (name === null) return
      model.saved = true
      this.#saveStatus.textContent = isLocal()
        ? `Saved to ${name}`
        : 'Saved to your downloads folder'
    } catch (error) {
      this.#saveStatus.textContent = `The model couldn’t be saved: ${getMessage(error)}`
    }
  }
}
