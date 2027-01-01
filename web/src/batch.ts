// Scores every recording in the list. This is only available in the native window, since labels are
// saved next to each recording.
import type { AppFile } from './backend'
import { checkLabels, countEpochs, describeLocation, getFileKey, isMissing } from './checking'
import { type BrainState, type Config, UNDEFINED_LABEL } from './config'
import { confirmChoice, getElement, setText } from './dom'
import { runTask } from './local/backend'
import { selectFiles } from './local/page'
import { call, type LocalFile } from './local/server'
import { checkModel, INCLUDED_EPOCH_LENGTHS, type ModelInfo } from './model'
import { countLabels, describeCounts } from './readers/labels'
import { formatCount, hasSameLabels, type Row, type RowStatus } from './recordings'
import type { ActionContext, ProgressHandler } from './workspace'

/** The result of scoring a recording. It's shown until something related to it changes. */
interface ScoringResult {
  options: string
  warnings: string[]
  /** why it couldn't be scored */
  error: string | null
}

/** The model that was opened most recently, or that's being opened now */
interface ModelRequest {
  /** describes where it came from. This is the same after the page is reloaded. */
  key: string
  output: { id: number; info: ModelInfo } | null
  error: string | null
}

/** Whether the selected model can be used */
interface ModelStatus {
  id: number | null
  text: string | null
  kind: 'message' | 'warning' | 'error'
}

/** What has to be stored to show the same thing after the page is reloaded */
interface BatchState {
  modelFile: LocalFile | null
  /** in the same order as the recordings */
  results: (ScoringResult | null)[]
  savedFiles: string[]
}

const getMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))
const isChecked = (id: string) => getElement<HTMLInputElement>(id).checked
const getFileId = (file: AppFile) => (file as LocalFile).id

/** Describe the labels that a recording has now, including epochs without one. */
export function describeLabels(labels: ArrayLike<number>, brainStates: BrainState[]): string {
  const counts = describeCounts(countLabels(labels, brainStates))
  const nUndefined = Array.from(labels).filter((label) => label === UNDEFINED_LABEL).length
  return nUndefined > 0 ? `${counts}, undefined: ${nUndefined.toLocaleString('en')}` : counts
}

/** Decide what the button for scoring should say. */
export function describeButton(nUsable: number, nTotal: number): string {
  if (nUsable === 0 || nUsable === nTotal) return 'Score'
  return `Score ${nUsable} of ${formatCount(nTotal, 'recording')}`
}

export class BatchScoring {
  readonly #context: ActionContext
  readonly #modelFile = getElement<HTMLInputElement>('batch-model-file')
  readonly #modelStatus = getElement('batch-model-status')
  readonly #minBoutLength = getElement<HTMLInputElement>('batch-min-bout-length')
  readonly #startButton = getElement<HTMLButtonElement>('start-batch')
  #model: ModelRequest | null = null
  #results = new WeakMap<Row, ScoringResult>()
  /** the recordings that would be scored now */
  #usable: Row[] = []
  /** IDs of the label files that a model's labels were saved to */
  #savedFiles = new Set<string>()

  constructor(context: ActionContext) {
    this.#context = context
    this.#useDefaultOptions()
    this.#modelFile.addEventListener('change', () => {
      getElement<HTMLInputElement>('batch-use-model-file').checked = true
      context.update()
    })
    this.#startButton.addEventListener('click', () => void this.#start())
  }

  #useDefaultOptions(): void {
    const config = this.#context.getConfig()
    const { default_overwrite_setting, save_confidence_setting, default_min_bout_length } = config
    getElement<HTMLInputElement>('batch-only-undefined').checked = default_overwrite_setting
    getElement<HTMLInputElement>('batch-include-confidence').checked = save_confidence_setting
    this.#minBoutLength.value = String(
      Math.max(default_min_bout_length, config.default_epoch_length),
    )
  }

  /** After the settings change, keep what the user entered unless they changed the defaults. */
  changeDefaults(previous: Config): void {
    const config = this.#context.getConfig()
    const keys = [
      'default_epoch_length',
      'default_overwrite_setting',
      'save_confidence_setting',
      'default_min_bout_length',
    ] as const
    if (keys.some((key) => config[key] !== previous[key])) this.#useDefaultOptions()
  }

  getState(): BatchState {
    const { backend, list } = this.#context
    return {
      modelFile: (backend.getFile(this.#modelFile) as LocalFile | undefined) ?? null,
      results: list.rows.map((row) => this.#results.get(row) ?? null),
      savedFiles: [...this.#savedFiles],
    }
  }

  restoreModelFile({ modelFile }: BatchState): void {
    if (modelFile) selectFiles(this.#modelFile, [modelFile])
  }

  /** The list has to be restored first. */
  restoreResults({ results, savedFiles }: BatchState): void {
    this.#context.list.rows.forEach((row, i) => {
      const result = results[i]
      if (result) this.#results.set(row, result)
    })
    this.#savedFiles = new Set(savedFiles)
  }

  /** Check whether a model's labels were saved to this file since the window was opened. */
  hasSavedLabels(file: AppFile): boolean {
    return this.#savedFiles.has(getFileId(file))
  }

  /** Find out which model is selected, if there is one. */
  #getModelSource(): AppFile | number | undefined {
    if (!isChecked('batch-use-model-file')) return this.#context.getEpochLength()
    return this.#context.backend.getFile(this.#modelFile)
  }

  #getModelKey(): string {
    const source = this.#getModelSource()
    if (typeof source !== 'object') return String(source)
    return `${getFileId(source)} ${source.lastModified}`
  }

  /**
   * Open the selected model if necessary, and find out whether it can be used.
   *
   * @param isNeeded The first model takes a few seconds to open, so if this is false, only open
   * one that the user chose.
   */
  #getModelStatus(isNeeded: boolean): ModelStatus {
    const problem = (text: string): ModelStatus => ({ id: null, text, kind: 'error' })
    const nothing: ModelStatus = { id: null, text: null, kind: 'message' }
    const epochLength = this.#context.getEpochLength()
    // the recordings already explain this
    if (!(epochLength > 0)) return nothing
    const source = this.#getModelSource()
    if (source === undefined) return { ...nothing, text: 'Choose a model file' }
    if (typeof source === 'number') {
      if (!INCLUDED_EPOCH_LENGTHS.includes(source)) {
        return problem(
          'Models are included for epoch lengths of 2.5, 4, 5, and 10 seconds. To use a different ' +
            'one, choose your own model file.',
        )
      }
      if (!isNeeded) return nothing
    }
    if (this.#model?.key !== this.#getModelKey()) this.#openModel(source)
    const { output, error } = this.#model!
    if (error !== null) return problem(error)
    if (!output) return { ...nothing, text: 'Loading the model…' }
    try {
      const { brain_states } = this.#context.getConfig()
      const warning = checkModel(output.info, epochLength, brain_states)
      return { id: output.id, text: warning, kind: 'warning' }
    } catch (modelError) {
      return problem(getMessage(modelError))
    }
  }

  #openModel(source: AppFile | number): void {
    const { backend, update } = this.#context
    const model: ModelRequest = { key: this.#getModelKey(), output: null, error: null }
    this.#model = model
    const open = async () => {
      const file = typeof source === 'number' ? await backend.getIncludedModel(source) : source
      model.output = await backend.tasks.run('open-model', file)
    }
    open()
      .catch((error) => {
        model.error = getMessage(error)
      })
      .finally(update)
  }

  /** Get the settings that affect a recording's labels, except for its files and the model. */
  #getOptions(row: Row) {
    const { list, getConfig, getEpochLength } = this.#context
    const { brain_states, emg_filter, epochs_to_show } = getConfig()
    return {
      samplingRate: row.recording.edf ? 0 : list.getSamplingRate(row),
      channels: list.getChannels(row),
      epochLength: getEpochLength(),
      config: { brain_states, emg_filter, epochs_to_show },
      onlyOverwriteUndefined: isChecked('batch-only-undefined'),
      minBoutLength: this.#minBoutLength.valueAsNumber,
      saveConfidence: isChecked('batch-include-confidence'),
    }
  }

  /** Describe everything that could affect a recording's labels. */
  #describeOptions(row: Row): string {
    const files = [row.labels, row.calibration].map((file) => file && getFileKey(file))
    return JSON.stringify([files, this.#getModelKey(), this.#getOptions(row)])
  }

  /** Get what happened last time, if nothing has changed. */
  #getResult(row: Row): ScoringResult | null {
    const result = this.#results.get(row)
    return result?.options === this.#describeOptions(row) ? result : null
  }

  getStatus(row: Row): RowStatus {
    const { list, getConfig, getEpochLength } = this.#context
    const { recording, labels, calibration } = row
    const problem = (text: string, summary = 'Problem'): RowStatus => ({
      usable: false,
      summary,
      text,
    })
    const { brain_states } = getConfig()
    let current = ''
    if (labels && !isMissing(labels)) {
      const contents = list.getLabelContents(labels)
      if (!contents) return { usable: null, summary: 'Checking…', text: 'Reading the labels…' }
      if ('error' in contents) return problem(contents.error)
      const nEpochs = countEpochs(recording, list.getSamplingRate(row), getEpochLength())
      const message = checkLabels(contents.labels, brain_states, nEpochs)
      if (message) return problem(message)
      current = ` Current labels: ${describeLabels(contents.labels, brain_states)}`
    }
    if (!labels || !calibration) {
      const needs = [
        ...(labels ? [] : ['choose a label file or create a new one']),
        ...(calibration ? [] : ['choose a calibration file']),
      ]
      const summary = labels ? 'Needs calibration file' : 'Needs label file'
      return problem(
        `To score this automatically, ${needs.join(', and ')}.${current}`,
        needs.length > 1 ? 'Needs other files' : summary,
      )
    }
    if (hasSameLabels(row, list.rows)) return problem('Another recording has the same label file')
    if (isMissing(calibration)) return problem('The calibration file couldn’t be found')

    const result = this.#getResult(row)
    // there might have been a temporary problem, so it's OK to try again
    if (result?.error) {
      return { usable: true, summary: 'Failed', text: result.error, isProblem: true }
    }
    if (result) {
      const text = ['Scored', ...result.warnings].join('. ')
      return { usable: true, summary: 'Scored', text: `${text}.${current}` }
    }
    return { usable: true, summary: 'Ready', text: `Ready to be scored.${current}` }
  }

  update(usable: Row[], isReady: boolean): void {
    this.#usable = usable
    const model = this.#getModelStatus(usable.length > 0)
    setText(this.#modelStatus, model.text ?? '')
    this.#modelStatus.hidden = model.text === null
    this.#modelStatus.classList.toggle('notice', model.kind === 'warning')
    this.#modelStatus.classList.toggle('error', model.kind === 'error')
    const { rows } = this.#context.list
    setText(this.#startButton, describeButton(usable.length, rows.length))
    this.#startButton.disabled = !isReady || usable.length === 0 || model.id === null
  }

  #start(): Promise<void> {
    return this.#context.run(async (onProgress, signal) => {
      const epochLength = this.#context.getEpochLength()
      if (!(this.#minBoutLength.valueAsNumber >= epochLength)) {
        throw new Error(
          `The minimum bout length must be at least ${epochLength} seconds (one epoch)`,
        )
      }
      const rows = this.#usable
      if (await this.#confirmReplacing(rows)) await this.#score(rows, onProgress, signal)
    })
  }

  /** Show which files will be replaced, if there are any. */
  async #confirmReplacing(rows: Row[]): Promise<boolean> {
    const ids = rows.map(({ labels }) => getFileId(labels!))
    const files = await call<{ exists: boolean; hasOtherColumns: boolean }[]>('check-label-files', {
      ids,
    })
    const replaced: string[] = []
    files.forEach(({ exists, hasOtherColumns }, i) => {
      const labels = rows[i].labels as LocalFile
      // files can be created or deleted after they're chosen
      labels.exists = exists
      if (!exists) return
      const note = hasOtherColumns ? ' (its other columns will be lost)' : ''
      replaced.push(describeLocation(labels) + note)
    })
    if (replaced.length === 0) return true
    const text = isChecked('batch-only-undefined')
      ? 'Undefined epochs will get new labels. Other epochs won’t change.'
      : 'All of the existing labels will be replaced. This can’t be undone.'
    return confirmChoice(
      `Replace ${formatCount(replaced.length, 'label file')}?`,
      text,
      ['Cancel', 'Replace and score'],
      replaced,
    )
  }

  async #score(rows: Row[], onProgress: ProgressHandler, signal: AbortSignal): Promise<void> {
    const { list, log, update } = this.#context
    list.rememberChannels(rows)
    const source = this.#getModelSource()
    const model = typeof source === 'object' ? source.name : 'the included model'
    log('info', `Scoring ${formatCount(rows.length, 'recording')} with ${model}…`)
    let nScored = 0
    for (const [i, row] of rows.entries()) {
      const text = `Scoring recording ${i + 1} of ${rows.length}: ${list.getName(row)}`
      const onRowProgress = (fraction: number) => onProgress(text, (i + fraction) / rows.length)
      onRowProgress(0)
      if (await this.#scoreRow(row, signal, onRowProgress)) nScored++
      update()
    }
    const nFailed = rows.length - nScored
    log(
      nFailed > 0 ? 'warning' : 'info',
      `${formatCount(nScored, 'recording')} ${nScored === 1 ? 'was' : 'were'} scored.` +
        (nFailed > 0 ? ` ${formatCount(nFailed, 'recording')} couldn’t be scored.` : ''),
    )
  }

  /** Score a recording and save its labels. If this fails, its status and a message explain why. */
  async #scoreRow(
    row: Row,
    signal: AbortSignal,
    onProgress: (fraction: number) => void,
  ): Promise<boolean> {
    const { list, log } = this.#context
    const labels = row.labels as LocalFile
    const options = this.#getOptions(row)
    const result: ScoringResult = {
      options: this.#describeOptions(row),
      warnings: [],
      error: null,
    }
    try {
      const request = {
        ...options,
        recording: row.recording.file,
        labels,
        calibration: row.calibration,
        modelId: this.#model?.output?.id,
        // the user already agreed to this. Otherwise, the file was created after we checked.
        canReplace: !isMissing(labels),
      }
      const output = await runTask<{ labels: Int8Array; warnings: string[] }>(
        'score-file',
        request,
        onProgress,
        signal,
      )
      result.warnings = output.warnings.map((text) => text.replace(/\.$/, ''))
      labels.exists = true
      this.#savedFiles.add(labels.id)
      list.updateLabelContents(labels, {
        labels: Float64Array.from(output.labels),
        hasConfidence: options.saveConfidence,
      })
      log('info', `Saved labels to ${describeLocation(labels)}`, row)
      for (const text of output.warnings) log('warning', text, row)
    } catch (error) {
      list.updateLabelContents(labels, null)
      signal.throwIfAborted()
      result.error = getMessage(error)
      log('error', result.error, row)
    }
    this.#results.set(row, result)
    return result.error === null
  }
}
