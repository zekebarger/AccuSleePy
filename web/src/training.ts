// Trains a classification model with every recording in the list
import type { AppFile, AppTrainingRecording, LabelContents } from './backend'
import { checkLabelsForTraining, countEpochs, describeLocation, isMissing } from './checking'
import type { Config } from './config'
import { confirmChoice, getElement, setText } from './dom'
import { isLocal } from './local/server'
import type { ChannelChoice } from './readers/edf'
import { formatCount, getName, type Recording, type Row, type RowStatus } from './recordings'
import { download } from './save'
import type { ModelType, TrainedModel } from './worker/protocol'
import type { ActionContext, ProgressHandler } from './workspace'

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
  /** this is a different object if the user chose another file, or the same one again */
  recording: Recording
  /** this is a different object if the label file was replaced */
  labels: LabelContents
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
export function getModelName(epochLength: number, date: Date, type: ModelType): string {
  // the user's own date, not the one in UTC
  const parts = [date.getFullYear(), date.getMonth() + 1, date.getDate()]
  const day = parts.map((part) => String(part).padStart(2, '0')).join('-')
  return `${type === 'default' ? '' : `${type}_`}model_${epochLength}s_${day}.pth`
}

/** Format a proportion as a percentage, without rounding up to 100%. */
export function formatPercent(count: number, total: number): string {
  if (total === 0) return '–'
  return `${(Math.floor((count / total) * 1000) / 10).toFixed(1)}%`
}

/** Explain which recordings have to be changed before training, if there are any. */
export function describeBlocked(rows: Row[]): string {
  if (rows.length === 0) return ''
  if (rows.length === 1) return `${getName(rows[0])} can’t be used yet. Fix or remove it first.`
  const numbers = new Intl.ListFormat('en').format(rows.map(({ number }) => String(number)))
  return `Recordings ${numbers} can’t be used yet. Fix or remove them first.`
}

export class ModelTraining {
  readonly #context: ActionContext
  readonly #hasScoredLabels: (file: AppFile) => boolean
  readonly #modelType = getElement<HTMLSelectElement>('model-type')
  readonly #epochsPerImage = getElement<HTMLSelectElement>('epochs-per-image')
  readonly #calibrationFraction = getElement<HTMLSelectElement>('calibration-fraction')
  readonly #startButton = getElement<HTMLButtonElement>('start-training')
  readonly #resultSection = getElement('training-result')
  /** what happened the last time that each recording was processed */
  readonly #results = new WeakMap<Row, ProcessingResult>()
  #model: { file: TrainedModel['file']; name: string; saved: boolean } | null = null

  /** @param hasScoredLabels whether a model's labels were just saved to a file */
  constructor(context: ActionContext, hasScoredLabels: (file: AppFile) => boolean) {
    this.#context = context
    this.#hasScoredLabels = hasScoredLabels
    if (!isLocal()) {
      // these are only for real-time models
      for (const option of [...this.#epochsPerImage.options]) {
        if (Number(option.value) % 2 === 0) option.remove()
      }
    }
    this.#startButton.addEventListener('click', () => void this.#start())
    getElement('save-model').addEventListener('click', () => void this.#save())
  }

  get hasUnsavedModel(): boolean {
    return this.#model !== null && !this.#model.saved
  }

  /** If there's a model that wasn't saved, make sure that it's OK to lose it. Then, hide it. */
  async confirmDiscard(): Promise<boolean> {
    if (this.hasUnsavedModel) {
      const confirmed = await confirmChoice(
        'Continue without saving the model?',
        'You haven’t saved the model that you trained, and it will be lost.',
        ['Keep the model', 'Continue without saving'],
      )
      if (!confirmed) return false
    }
    this.#model = null
    this.#resultSection.hidden = true
    return true
  }

  #getOptions(row: Row): ProcessingOptions {
    const { list, getConfig, getEpochLength } = this.#context
    const { brain_states, emg_filter } = getConfig()
    return {
      // EDF files have their own
      samplingRate: row.recording!.edf ? 0 : list.getSamplingRate(row),
      channels: list.getChannels(row),
      epochLength: getEpochLength(),
      epochsPerImage: Number(this.#epochsPerImage.value),
      brain_states,
      emg_filter,
    }
  }

  /** Get the output from last time, if nothing has changed. */
  #getResult(row: Row): ProcessingResult | null {
    const result = this.#results.get(row)
    if (!result || !row.labels || result.recording !== row.recording) return null
    if (result.labels !== this.#context.list.getLabelContents(row.labels)) return null
    return result.options === JSON.stringify(this.#getOptions(row)) ? result : null
  }

  /** Check whether a recording's labels seem to have come from a model. */
  #hasModelLabels({ labels }: Row): boolean {
    if (!labels || isMissing(labels)) return false
    const contents = this.#context.list.getLabelContents(labels)
    const hasConfidence = contents !== null && 'labels' in contents && contents.hasConfidence
    return hasConfidence || this.#hasScoredLabels(labels)
  }

  getStatus(row: Row): RowStatus {
    const { recording, labels } = row
    const problem = (text: string): RowStatus => ({ usable: false, text })
    if (!labels) return problem('To train a model, choose a label file.')
    if (isMissing(labels)) return problem('The label file doesn’t exist')
    const contents = this.#context.list.getLabelContents(labels)
    if (!contents) return { usable: null, text: 'Reading the labels…' }
    if ('error' in contents) return problem(contents.error)
    const { samplingRate, epochLength, brain_states } = this.#getOptions(row)
    const nEpochs = countEpochs(recording!, samplingRate, epochLength)
    const message = checkLabelsForTraining(contents.labels, brain_states, nEpochs)
    if (message) return problem(message)
    const error = this.#getResult(row)?.error
    // this wasn't found until it was processed, so it doesn't prevent the others from being used
    if (error) return { usable: true, text: error, isProblem: true }
    const note = this.#hasModelLabels(row) ? ' These labels seem to have come from a model.' : ''
    return { usable: true, text: `Ready for training.${note}` }
  }

  /** The epoch being scored can only be in the center if the number of epochs is odd. */
  #updateModelType(): void {
    const isDefault = this.#modelType.value === 'default'
    for (const option of this.#epochsPerImage.options) {
      option.disabled = isDefault && Number(option.value) % 2 === 0
    }
    const nEpochs = Number(this.#epochsPerImage.value)
    if (isDefault && nEpochs % 2 === 0) this.#epochsPerImage.value = String(nEpochs - 1)
    const position = isDefault ? 'centered on' : 'ending with'
    setText(
      getElement('epochs-per-image-note'),
      `How many epochs the model sees at once, ${position} the one it’s scoring`,
    )
  }

  update(usable: Row[], isReady: boolean): void {
    this.#updateModelType()
    const { list, getConfig } = this.#context
    const states = getConfig().brain_states.filter((state) => state.is_scored)
    getElement('training-states').textContent = new Intl.ListFormat('en').format(
      states.map(({ name }) => name),
    )
    const { rows } = list
    const problems = isReady ? rows.filter((row) => !usable.includes(row)) : []
    this.#startButton.disabled = !isReady || problems.length > 0
    // there's no need to explain this before the user does anything
    const isEmpty = rows.every(({ recording }) => !recording)
    setText(getElement('training-blocked'), isEmpty ? '' : describeBlocked(problems))

    const nFromModel = rows.filter((row) => this.#hasModelLabels(row)).length
    const warning = getElement('training-warning')
    warning.hidden = nFromModel === 0
    setText(
      warning,
      `The labels for ${formatCount(nFromModel, 'recording')} seem to have come from a model. ` +
        'Check them first, or the new model will learn the same mistakes.',
    )
  }

  async #start(): Promise<void> {
    if (!(await this.confirmDiscard())) return
    await this.#context.run((onProgress, signal) => this.#train(onProgress, signal))
  }

  async #train(onProgress: ProgressHandler, signal: AbortSignal): Promise<void> {
    const { backend, list, log, getConfig, getEpochLength, update } = this.#context
    const rows = [...list.rows]
    const epochLength = getEpochLength()
    const epochsPerImage = Number(this.#epochsPerImage.value)
    const calibrationFraction = Number(this.#calibrationFraction.value)
    const modelType = this.#modelType.value as ModelType
    const { brain_states: brainStates, hyperparameters } = getConfig()
    list.rememberChannels(rows)
    log('info', `Training a model with ${formatCount(rows.length, 'recording')}…`)

    // if this fails, it isn't because of one of the recordings
    onProgress('Loading the software for training…', null)
    await backend.tasks.run('prepare-training', null, undefined, signal)
    for (const [i, row] of rows.entries()) {
      // if it failed last time, the problem might have been temporary
      if (!this.#getResult(row)?.output) {
        const text = `Processing ${getName(row)} (${i + 1} of ${rows.length})`
        const onRowProgress = (fraction: number) => onProgress(text, (i + fraction) / rows.length)
        onRowProgress(0)
        await this.#process(row, signal, onRowProgress)
        update()
      }
      const result = this.#getResult(row)
      if (result?.error) log('error', result.error, row)
      for (const text of result?.output?.warnings ?? []) log('warning', text, row)
    }

    const outputs = rows.map((row) => this.#getResult(row)?.output)
    const recordings = outputs.filter((output) => output != null)
    if (recordings.length === 0) {
      throw new Error('None of the recordings could be used.')
    }
    onProgress('Training…', 0)
    const start = performance.now()
    const model = await backend.tasks.run(
      'train',
      {
        recordings,
        epochLength,
        epochsPerImage,
        brainStates,
        hyperparameters,
        calibrationFraction,
        modelType,
      },
      (fraction) => {
        const timeLeft = describeTimeLeft(fraction, performance.now() - start)
        onProgress(timeLeft ? `Training… ${timeLeft}` : 'Training…', fraction)
      },
      signal,
    )
    this.#showResult(model, getModelName(epochLength, new Date(), modelType), rows)
    getElement('use-default-model').hidden = modelType !== 'default'
    getElement('use-real-time-model').hidden = modelType === 'default'
  }

  /** Convert a recording to images. If this fails, its status explains why. */
  async #process(
    row: Row,
    signal: AbortSignal,
    onProgress: (fraction: number) => void,
  ): Promise<void> {
    const { backend, list, getConfig } = this.#context
    const contents = list.getLabelContents(row.labels!)
    // these were checked before the button was enabled
    if (!contents || 'error' in contents) return
    const options = this.#getOptions(row)
    const { brain_states, emg_filter, ...others } = options
    const { epochs_to_show } = getConfig()
    const result: ProcessingResult = {
      options: JSON.stringify(options),
      recording: row.recording!,
      labels: contents,
      output: null,
      error: null,
    }
    try {
      const request = {
        ...others,
        recording: row.recording!.file,
        labels: row.labels!,
        config: { brain_states, emg_filter, epochs_to_show },
      }
      result.output = await backend.tasks.run('process-recording', request, onProgress, signal)
    } catch (error) {
      signal.throwIfAborted()
      result.error = getMessage(error)
    }
    this.#results.set(row, result)
  }

  /**
   * @param name what to call the model's file
   * @param rows every recording, including the ones that were skipped
   */
  #showResult({ file, agreement }: TrainedModel, name: string, rows: Row[]): void {
    this.#model = { file, name, saved: false }
    const nUsed = rows.filter((row) => this.#results.get(row)?.output).length
    const nSkipped = rows.length - nUsed
    const used = formatCount(nUsed, 'recording')
    const skipped = `${formatCount(nSkipped, 'recording')} couldn’t be used.`
    getElement('training-summary').textContent =
      `It was trained with ${used}.${nSkipped > 0 ? ` ${skipped} The messages explain why.` : ''}`
    this.#context.log(
      nSkipped > 0 ? 'warning' : 'info',
      `Trained a model with ${used}.${nSkipped > 0 ? ` ${skipped}` : ''}`,
    )

    const section = getElement('training-agreement')
    section.hidden = agreement === null
    if (agreement) {
      const names = this.#context
        .getConfig()
        .brain_states.filter((state) => state.is_scored)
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
    this.#resultSection.hidden = false
    this.#resultSection.querySelector('h2')!.focus()
  }

  async #save(): Promise<void> {
    const model = this.#model
    if (!model) return
    try {
      const saved = await download(model.file, model.name, 'application/octet-stream')
      if (!saved) return
      model.saved = true
      const location = saved.file ? describeLocation(saved.file) : 'your downloads folder'
      this.#context.log('info', `Saved the model to ${location}`)
    } catch (error) {
      this.#context.log('error', `The model couldn’t be saved: ${getMessage(error)}`)
    }
  }
}
