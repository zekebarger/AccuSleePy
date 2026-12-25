// The dialog for scoring a recording automatically
import type { BrainState, Config } from './config'
import { getElement, openDialog } from './dom'
import { checkModel, getIncludedModelPath, INCLUDED_EPOCH_LENGTHS } from './model'
import { formatCalibration } from './readers/calibration'
import { download } from './save'
import type { TaskRunner } from './worker/client'
import type { Calibration } from './worker/protocol'

export interface AutomaticScores {
  labels: Int8Array
  confidence: Float64Array | null
  /** a possible problem with the recording that was used for calibration */
  warning: string | null
}

const EMPTY_SIGNAL_WARNING =
  'Some features of the recording used for calibration never change. Its EEG or EMG might be empty.'

interface OpenedModel {
  id: number
  /** something the user should check, that doesn't prevent the model from being used */
  warning: string | null
}

interface ModelRequest {
  source: File | 'included'
  promise: Promise<OpenedModel>
  failed: boolean
}

/** What the dialog needs to know about the recording that's open */
interface RecordingInfo {
  /** without its extension */
  name: string
  epochLength: number
  config: Config
  /** get the current labels */
  getLabels: () => Int8Array
}

const isChecked = (id: string) => getElement<HTMLInputElement>(id).checked

/** Describe how many epochs have each label that's needed for calibration. */
export function describeLabelCounts(labels: Int8Array, brainStates: BrainState[]): string {
  return brainStates
    .filter((state) => state.is_scored)
    .map(({ name, digit }) => {
      const count = labels.reduce((total, label) => total + (label === digit ? 1 : 0), 0)
      return `${name}: ${count.toLocaleString()}`
    })
    .join(', ')
}

async function fetchIncludedModel(epochLength: number): Promise<Blob> {
  try {
    const response = await fetch(new URL(getIncludedModelPath(epochLength), document.baseURI))
    if (!response.ok) throw new Error(`HTTP status ${response.status}`)
    return await response.blob()
  } catch (error) {
    throw new Error(
      "The included model couldn't be downloaded. Check your internet connection and try again.",
      { cause: error },
    )
  }
}

export class AutomaticScoringDialog {
  readonly #tasks: TaskRunner
  readonly #recording: RecordingInfo
  readonly #onScored: (scores: AutomaticScores) => void
  readonly #dialog = getElement<HTMLDialogElement>('automatic')
  readonly #form = this.#dialog.querySelector('form')!
  readonly #fields = getElement<HTMLFieldSetElement>('automatic-fields')
  readonly #modelFile = getElement<HTMLInputElement>('model-file')
  readonly #calibrationFile = getElement<HTMLInputElement>('calibration-file')
  readonly #minBoutLength = getElement<HTMLInputElement>('min-bout-length')
  readonly #modelStatus = getElement('model-status')
  readonly #progress = getElement('automatic-progress')
  readonly #error = getElement('automatic-error')
  /** the model that was opened most recently, and where it came from */
  #model: ModelRequest | null = null
  /** what was used last time, since the model's own labels shouldn't be used for calibration */
  #lastCalibration: Calibration | null = null
  /** increases when scoring starts or is canceled, so that old results can be ignored */
  #run = 0

  constructor(
    tasks: TaskRunner,
    recording: RecordingInfo,
    onScored: (scores: AutomaticScores) => void,
  ) {
    this.#tasks = tasks
    this.#recording = recording
    this.#onScored = onScored
    const { config, epochLength } = recording

    // Firefox can remember what was in the form before the page was reloaded
    this.#form.reset()
    const hasIncludedModel = INCLUDED_EPOCH_LENGTHS.includes(epochLength)
    getElement('included-model-option').hidden = !hasIncludedModel
    getElement('no-included-model').hidden = hasIncludedModel
    for (const element of this.#form.querySelectorAll('.current-epoch-length')) {
      element.textContent = String(epochLength)
    }
    getElement<HTMLInputElement>(
      hasIncludedModel ? 'use-included-model' : 'use-model-file',
    ).checked = true
    getElement<HTMLInputElement>('only-undefined').checked = config.default_overwrite_setting
    getElement<HTMLInputElement>('include-confidence').checked = config.save_confidence_setting
    this.#minBoutLength.value = String(Math.max(config.default_min_bout_length, epochLength))

    getElement('open-automatic').addEventListener('click', (event) => this.#open(event))
    getElement('cancel-automatic').addEventListener('click', () => this.#dialog.close())
    getElement('save-calibration').addEventListener('click', () => this.#saveCalibration())
    this.#form.addEventListener('submit', (event) => {
      event.preventDefault()
      void this.#score()
    })
    this.#dialog.addEventListener('close', () => {
      this.#run++
      this.#stopProgress()
    })
    getElement('model-options').addEventListener('change', (event) => {
      if (event.target === this.#modelFile) {
        getElement<HTMLInputElement>('use-model-file').checked = true
      }
      this.#checkModelNow()
    })
    getElement('calibration-options').addEventListener('change', (event) => {
      this.#error.hidden = true
      if (event.target !== this.#calibrationFile) return
      getElement<HTMLInputElement>('use-calibration-file').checked = true
      if (this.#calibrationFile.files?.length) {
        this.#getCalibration().catch((error) => this.#showError(error))
      }
    })
  }

  #open(event: MouseEvent): void {
    const { getLabels, config } = this.#recording
    getElement('label-counts').textContent = describeLabelCounts(getLabels(), config.brain_states)
    this.#error.hidden = true
    openDialog(this.#dialog, event)
    this.#dialog.scrollTop = 0
    this.#checkModelNow()
  }

  /** Open the selected model ahead of time, to save time and find problems early. */
  #checkModelNow(): void {
    this.#error.hidden = true
    this.#modelStatus.hidden = true
    if (isChecked('use-model-file') && !this.#modelFile.files?.length) return
    const promise = this.#getModel()
    this.#showModelStatus('Loading the model…')
    const isCurrent = () => this.#model?.promise === promise
    promise.then(
      ({ warning }) => {
        if (isCurrent()) this.#showModelStatus(warning, true)
      },
      (error) => {
        if (!isCurrent()) return
        this.#modelStatus.hidden = true
        this.#showError(error)
      },
    )
  }

  #showModelStatus(text: string | null, isWarning = false): void {
    this.#modelStatus.textContent = text
    this.#modelStatus.hidden = text === null
    this.#modelStatus.classList.toggle('notice', isWarning)
  }

  /** Get the selected model, opening it if necessary. */
  #getModel(): Promise<OpenedModel> {
    const source: File | 'included' | undefined = isChecked('use-model-file')
      ? this.#modelFile.files?.[0]
      : 'included'
    if (!source) return Promise.reject(new Error('Choose a model file'))
    // if it failed, try again, since that might have been a network problem
    if (this.#model?.source === source && !this.#model.failed) return this.#model.promise
    const promise = this.#openModel(source)
    const model: ModelRequest = { source, promise, failed: false }
    this.#model = model
    promise.catch(() => {
      model.failed = true
    })
    return promise
  }

  async #openModel(source: File | 'included'): Promise<OpenedModel> {
    const { epochLength, config } = this.#recording
    const file = source === 'included' ? await fetchIncludedModel(epochLength) : source
    const { id, info } = await this.#tasks.run('open-model', file)
    return { id, warning: checkModel(info, epochLength, config.brain_states) }
  }

  async #getCalibration(): Promise<Calibration> {
    if (isChecked('use-last-calibration') && this.#lastCalibration) return this.#lastCalibration
    if (isChecked('use-labels')) {
      return this.#tasks.run('create-calibration', this.#recording.getLabels())
    }
    const file = this.#calibrationFile.files?.[0]
    if (!file) throw new Error('Choose a calibration file')
    return this.#tasks.run('open-calibration', file).catch((error) => {
      throw new Error(`${file.name}: ${error.message}`, { cause: error })
    })
  }

  async #saveCalibration(): Promise<void> {
    this.#error.hidden = true
    try {
      const contents = formatCalibration(await this.#getCalibration())
      download(contents, `${this.#recording.name}_calibration.csv`, 'text/csv')
    } catch (error) {
      this.#showError(error)
    }
  }

  async #score(): Promise<void> {
    // pressing enter can submit the form even if its fields are disabled
    if (this.#fields.disabled) return
    const { epochLength, getLabels } = this.#recording
    const minBoutLength = this.#minBoutLength.valueAsNumber
    this.#error.hidden = true
    if (!(minBoutLength >= epochLength)) {
      this.#showError(
        new Error(`The minimum bout length must be at least ${epochLength} seconds (one epoch)`),
      )
      return
    }
    const run = ++this.#run
    this.#fields.disabled = true
    try {
      this.#showProgress('Loading the model…', null)
      const { id: modelId } = await this.#getModel()
      if (run !== this.#run) return
      this.#showProgress('Calibrating…', null)
      const calibration = await this.#getCalibration()
      if (run !== this.#run) return
      const request = {
        modelId,
        calibration,
        labels: getLabels(),
        onlyOverwriteUndefined: isChecked('only-undefined'),
        minBoutLength,
      }
      const scores = await this.#tasks.run('score', request, (fraction) => {
        if (run === this.#run) this.#showProgress('Scoring…', fraction)
      })
      if (run !== this.#run) return
      this.#rememberCalibration(calibration)
      this.#dialog.close()
      this.#onScored({
        labels: scores.labels,
        confidence: isChecked('include-confidence') ? scores.confidence : null,
        warning: calibration.sds.includes(0) ? EMPTY_SIGNAL_WARNING : null,
      })
    } catch (error) {
      if (run !== this.#run) return
      this.#stopProgress()
      this.#showError(error)
    }
  }

  /** Suggest using the same calibration next time, instead of the labels that were just created. */
  #rememberCalibration(calibration: Calibration): void {
    this.#lastCalibration = calibration
    getElement('last-calibration-option').hidden = false
    if (isChecked('use-labels')) {
      getElement<HTMLInputElement>('use-last-calibration').checked = true
    }
  }

  /** @param fraction null if the duration is unknown */
  #showProgress(text: string, fraction: number | null): void {
    this.#progress.hidden = false
    const label = this.#progress.querySelector('span')!
    // changing this only when necessary avoids repeating it to screen readers
    if (label.textContent !== text) label.textContent = text
    const bar = this.#progress.querySelector('progress')!
    if (fraction === null) bar.removeAttribute('value')
    else bar.value = fraction
  }

  #stopProgress(): void {
    this.#progress.hidden = true
    this.#fields.disabled = false
  }

  #showError(error: unknown): void {
    this.#error.textContent = error instanceof Error ? error.message : String(error)
    this.#error.hidden = false
  }
}
