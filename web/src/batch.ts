// The screen for scoring multiple recordings. This is only available in the native window, since
// labels are saved next to each recording, and lists of recordings contain the locations of files.
import type { AppFile, Backend } from './backend'
import { type Config, UNDEFINED_LABEL } from './config'
import { closeConfirmation, confirmChoice, getElement, setButtonText, updateProgress } from './dom'
import { runTask } from './local/backend'
import { call, type LocalFile } from './local/server'
import { type AddedFile, checkLabels, countEpochs, describeLocation, getGroup } from './matching'
import { checkModel, INCLUDED_EPOCH_LENGTHS, type ModelInfo } from './model'
import { countLabels, describeCounts } from './readers/labels'
import {
  describeRecording,
  formatCount,
  isMissing,
  isSameLocation,
  RecordingTable,
  type Row,
  type RowStatus,
} from './table'

/** A list of recordings. See open_recording_list() in accusleepy/window/server.py. */
interface RecordingList {
  recordings: {
    recording: LocalFile
    labels: LocalFile | null
    calibration: LocalFile | null
    samplingRate: number
  }[]
  /** recordings that didn't have a file, so they were left out */
  nEmpty: number
}

/** The result of scoring a recording. It's shown until something related to it changes. */
interface ScoringResult {
  options: string
  labels: Int8Array | null
  warnings: string[]
  /** why it couldn't be scored */
  error: string | null
}

/** The model that was opened most recently, or that's being opened now */
interface ModelRequest {
  /** a file that the user chose, or the epoch length of an included model */
  source: AppFile | number
  output: { id: number; info: ModelInfo } | null
  error: string | null
}

/** Whether the selected model can be used */
interface ModelStatus {
  id: number | null
  text: string | null
  kind: 'message' | 'warning' | 'error'
}

const LIST_NAME = 'recordings.json'

const getMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))
const isChecked = (id: string) => getElement<HTMLInputElement>(id).checked
const getFileId = (file: AddedFile) => (file.file as LocalFile).id

/** Describe the labels that a recording has now, including epochs without one. */
export function describeLabels(labels: ArrayLike<number>, config: Config): string {
  const counts = describeCounts(countLabels(labels, config.brain_states))
  const nUndefined = Array.from(labels).filter((label) => label === UNDEFINED_LABEL).length
  return nUndefined > 0 ? `${counts}, undefined: ${nUndefined.toLocaleString('en')}` : counts
}

/** Decide what the button for scoring should say. */
export function describeButton(nPending: number, nUsable: number, nTotal: number): string {
  if (nPending === 0 && nUsable > 0) return 'Score again'
  if (nPending === 0 || nPending === nTotal) return 'Score'
  return `Score ${nPending} of ${formatCount(nTotal, 'recording')}`
}

export class BatchScreen {
  readonly #backend: Backend
  readonly #onClose: () => void
  readonly #form = getElement<HTMLFormElement>('batch-form')
  readonly #fieldset = this.#form.querySelector('fieldset')!
  readonly #epochLength = getElement<HTMLInputElement>('batch-epoch-length')
  readonly #samplingRate = getElement<HTMLInputElement>('batch-sampling-rate')
  readonly #modelFile = getElement<HTMLInputElement>('batch-model-file')
  readonly #modelStatus = getElement('batch-model-status')
  readonly #minBoutLength = getElement<HTMLInputElement>('batch-min-bout-length')
  readonly #startButton = getElement<HTMLButtonElement>('start-batch')
  readonly #progress = getElement('batch-progress')
  readonly #error = getElement('batch-error')
  readonly #table: RecordingTable
  #config: Config
  /** models take a few seconds to open, so don't do it until this screen is used */
  #isOpen = false
  #model: ModelRequest | null = null
  readonly #results = new WeakMap<Row, ScoringResult>()
  /** for canceling the current run, if there is one */
  #controller: AbortController | null = null

  constructor(backend: Backend, config: Config, onClose: () => void) {
    this.#backend = backend
    this.#config = config
    this.#onClose = onClose
    this.#epochLength.value = String(config.default_epoch_length)
    this.#useDefaultOptions()
    const addFile = (file: LocalFile, { folder, group }: AddedFile): AddedFile => ({
      file,
      folder,
      group,
    })
    this.#table = new RecordingTable({
      name: 'batch',
      inputs: ['batch-add-files', 'batch-add-folder'],
      backend,
      samplingRate: this.#samplingRate,
      scoring: {
        async getDefaultLabels(recordings) {
          const ids = recordings.map(getFileId)
          const files = await call<LocalFile[]>('default-label-files', { ids })
          // these are in the same folder
          return files.map((file, i) => addFile(file, recordings[i]))
        },
        async chooseNewLabels(recording) {
          const file = await call<LocalFile | null>('choose-label-file', {
            recording: getFileId(recording),
            suggestedName: `${recording.file.name.replace(/\.[^.]*$/, '')}_labels.csv`,
          })
          return file && { file, folder: '', group: getGroup(file, '') }
        },
        chooseCalibration: () => this.#chooseCalibration(),
      },
      onChange: () => this.#update(),
      onError: (message) => this.showError(message),
    })

    const listInput = getElement<HTMLInputElement>('open-list')
    listInput.addEventListener('change', () => {
      const file = backend.getFile(listInput)
      listInput.value = ''
      if (file) this.#run(() => this.#openList(file as LocalFile))
    })
    getElement('save-list').addEventListener('click', () => this.#run(() => this.#saveList()))
    this.#modelFile.addEventListener('change', () => {
      getElement<HTMLInputElement>('batch-use-model-file').checked = true
      this.#update()
    })
    // this includes the menus and fields in the table
    this.#form.addEventListener('input', () => this.#update())
    this.#form.addEventListener('submit', (event) => {
      event.preventDefault()
      void this.#start()
    })
    getElement('cancel-batch').addEventListener('click', () => this.#controller?.abort())
    getElement('close-batch').addEventListener('click', () => void this.#close())
    window.addEventListener('beforeunload', (event) => {
      if (this.#controller) event.preventDefault()
    })
  }

  #useDefaultOptions(): void {
    const { default_overwrite_setting, save_confidence_setting, default_min_bout_length } =
      this.#config
    getElement<HTMLInputElement>('batch-only-undefined').checked = default_overwrite_setting
    getElement<HTMLInputElement>('batch-include-confidence').checked = save_confidence_setting
    this.#minBoutLength.value = String(
      Math.max(default_min_bout_length, this.#config.default_epoch_length),
    )
  }

  /** Use new settings. This can't happen while recordings are being scored. */
  setConfig(config: Config): void {
    const previous = this.#config
    this.#config = config
    // keep what the user entered, unless they changed the default
    if (config.default_epoch_length !== previous.default_epoch_length) {
      this.#epochLength.value = String(config.default_epoch_length)
    }
    const keys = [
      'default_epoch_length',
      'default_overwrite_setting',
      'save_confidence_setting',
      'default_min_bout_length',
    ]
    if (keys.some((key) => config[key] !== previous[key])) this.#useDefaultOptions()
    this.#update()
  }

  /** @param samplingRate what the user entered on the start page, which might be empty */
  open(samplingRate: string): void {
    this.#isOpen = true
    if (this.#samplingRate.value === '') {
      this.#samplingRate.value = samplingRate
      this.#samplingRate.dispatchEvent(new Event('input', { bubbles: true }))
    }
    this.#update()
  }

  async #close(): Promise<void> {
    if (this.#controller) {
      const stop = await confirmChoice(
        'Stop scoring?',
        'Labels that were already saved won’t change.',
        ['Keep scoring', 'Stop scoring'],
      )
      if (!stop) return
      this.#controller?.abort()
    }
    this.#onClose()
  }

  showError(message: string): void {
    this.#error.textContent = message
    this.#error.hidden = false
  }

  /** Do something, and show the error if it fails. */
  #run(action: () => Promise<void>): void {
    this.#error.hidden = true
    action().catch((error) => this.showError(getMessage(error)))
  }

  /** Ask which calibration file to use. This returns null if the user cancels. */
  async #chooseCalibration(): Promise<AddedFile | null> {
    this.#error.hidden = true
    const [file] = await call<LocalFile[]>('choose-files', {
      extensions: ['.csv'],
      multiple: false,
    })
    if (!file) return null
    const [contents] = await this.#backend.identifyFiles([file])
    if (contents !== 'calibration') {
      throw new Error(
        `${file.name} isn’t a calibration file. You can create one after opening a recording, by ` +
          'clicking “Score automatically”.',
      )
    }
    return { file, folder: '', group: getGroup(file, '') }
  }

  /** Replace the recordings with the ones in a list, which could be from the Qt interface. */
  async #openList(file: LocalFile): Promise<void> {
    const { recordings, nEmpty } = await call<RecordingList>('open-recording-list', { id: file.id })
    const found = recordings
      .map((row) => row.recording)
      .filter((recording) => !isMissing(recording))
    const contents = await this.#backend.identifyFiles(found)
    const addFile = (added: LocalFile): AddedFile => {
      const folder = added.folder ?? ''
      return { file: added, folder, group: getGroup(added, folder) }
    }
    const describe = (recording: LocalFile) => {
      const added = addFile(recording)
      if (isMissing(recording)) {
        return describeRecording(added, { problem: 'This recording couldn’t be found' })
      }
      const summary = contents[found.indexOf(recording)]
      return summary !== null && typeof summary === 'object'
        ? describeRecording(added, summary)
        : describeRecording(added, { problem: 'This file isn’t a recording' })
    }
    await this.#table.setRows(
      recordings.map(({ recording, labels, calibration, samplingRate }) => ({
        recording: describe(recording),
        labels: labels && addFile(labels),
        calibration: calibration && addFile(calibration),
        samplingRate,
      })),
    )
    if (nEmpty > 0) {
      const count = formatCount(nEmpty, 'recording')
      this.#table.showMessage(
        `${count} in the list didn’t have a file, and ${nEmpty === 1 ? 'was' : 'were'} left out.`,
      )
    }
  }

  async #saveList(): Promise<void> {
    const name = await call<string | null>('save-recording-list', {
      suggestedName: LIST_NAME,
      recordings: this.#table.rows.map((row) => ({
        recording: getFileId(row.recording),
        labels: row.labels && getFileId(row.labels),
        calibration: row.calibration && getFileId(row.calibration),
        // this is converted to null if it's empty, or if it's an EDF file
        samplingRate: this.#table.getSamplingRate(row),
      })),
    })
    if (name !== null) this.#table.showMessage(`Saved the list to ${name}`)
  }

  /** Open the selected model if necessary, and find out whether it can be used. */
  #getModelStatus(): ModelStatus {
    const problem = (text: string): ModelStatus => ({ id: null, text, kind: 'error' })
    const epochLength = this.#epochLength.valueAsNumber
    // the recordings already explain this
    if (!(epochLength > 0)) return { id: null, text: null, kind: 'message' }
    let source: ModelRequest['source'] = epochLength
    if (isChecked('batch-use-model-file')) {
      const file = this.#backend.getFile(this.#modelFile)
      if (!file) return { id: null, text: 'Choose a model file', kind: 'message' }
      source = file
    } else if (!INCLUDED_EPOCH_LENGTHS.includes(epochLength)) {
      return problem(
        'Models are included for epoch lengths of 2.5, 4, 5, and 10 seconds. To use a different ' +
          'one, choose your own model file.',
      )
    }
    if (this.#model?.source !== source) this.#openModel(source)
    const { output, error } = this.#model!
    if (error !== null) return problem(error)
    if (!output) return { id: null, text: 'Loading the model…', kind: 'message' }
    try {
      const warning = checkModel(output.info, epochLength, this.#config.brain_states)
      return { id: output.id, text: warning, kind: 'warning' }
    } catch (modelError) {
      return problem(getMessage(modelError))
    }
  }

  #openModel(source: ModelRequest['source']): void {
    const model: ModelRequest = { source, output: null, error: null }
    this.#model = model
    const open = async () => {
      const file =
        typeof source === 'number' ? await this.#backend.getIncludedModel(source) : source
      model.output = await this.#backend.tasks.run('open-model', file)
    }
    open()
      .catch((error) => {
        model.error = getMessage(error)
      })
      .finally(() => this.#update())
  }

  /** Get the settings and files that a recording would be scored with. */
  #getRequest(row: Row) {
    const { brain_states, emg_filter, epochs_to_show } = this.#config
    return {
      recording: row.recording.file,
      labels: row.labels?.file,
      calibration: row.calibration?.file,
      samplingRate: row.recording.edf ? 0 : this.#table.getSamplingRate(row),
      channels: this.#table.getChannels(row),
      epochLength: this.#epochLength.valueAsNumber,
      config: { brain_states, emg_filter, epochs_to_show },
      modelId: this.#model?.output?.id,
      onlyOverwriteUndefined: isChecked('batch-only-undefined'),
      minBoutLength: this.#minBoutLength.valueAsNumber,
      saveConfidence: isChecked('batch-include-confidence'),
    }
  }

  /** Describe everything that could affect a recording's labels. */
  #describeOptions(row: Row): string {
    const { recording, labels, calibration, ...others } = this.#getRequest(row)
    const files = [labels, calibration].map((file) => (file as LocalFile | undefined)?.id)
    return JSON.stringify([files, others])
  }

  /** Get what happened last time, if nothing has changed. */
  #getResult(row: Row): ScoringResult | null {
    const result = this.#results.get(row)
    return result?.options === this.#describeOptions(row) ? result : null
  }

  /** Check a recording and the files that go with it, without reading the signals. */
  #getStatus(row: Row): RowStatus {
    const { recording, labels, calibration } = row
    const problem = (text: string): RowStatus => ({ usable: false, text })
    const epochLength = this.#epochLength.valueAsNumber
    if (!recording.problem && !(epochLength > 0)) return problem('Enter the epoch length')
    const recordingProblem = this.#table.getProblem(row)
    if (recordingProblem) return problem(recordingProblem)
    if (!labels) return problem('Choose a label file')
    if (this.#table.rows.some((other) => other !== row && isSameLocation(other.labels, labels))) {
      return problem('Another recording has the same label file')
    }
    if (!calibration) return problem('Choose a calibration file')
    if (isMissing(calibration.file)) return problem('The calibration file couldn’t be found')

    const result = this.#getResult(row)
    // there might have been a temporary problem, so it's OK to try again
    if (result?.error) return { usable: true, text: result.error, isProblem: true }
    if (result?.labels) {
      const text = `Scored. ${describeLabels(result.labels, this.#config)}`
      return { usable: true, text: [text, ...result.warnings].join('. ') }
    }
    if (isMissing(labels.file)) return { usable: true, text: 'Ready' }
    const contents = this.#table.getLabelContents(labels)
    if (!contents) return { usable: null, text: 'Reading the labels…' }
    if ('error' in contents) return problem(contents.error)
    const nEpochs = countEpochs(recording, this.#table.getSamplingRate(row), epochLength)
    const message = checkLabels(contents.labels, this.#config.brain_states, nEpochs)
    if (message) return problem(message)
    return {
      usable: true,
      text: `Ready. Current labels: ${describeLabels(contents.labels, this.#config)}`,
    }
  }

  /** Get the recordings that would be scored now. Skip finished ones, unless they all are. */
  #getPending(usable: Row[]): Row[] {
    const pending = usable.filter((row) => !this.#getResult(row)?.labels)
    return pending.length > 0 ? pending : usable
  }

  /** Check everything again, after something changes. */
  #update(): void {
    if (!this.#isOpen) return
    const model = this.#getModelStatus()
    this.#modelStatus.textContent = model.text
    this.#modelStatus.hidden = model.text === null
    this.#modelStatus.classList.toggle('notice', model.kind === 'warning')
    this.#modelStatus.classList.toggle('error', model.kind === 'error')

    const { usable, isReady } = this.#table.update((row) => this.#getStatus(row))
    const { rows } = this.#table
    const nPending = usable.filter((row) => !this.#getResult(row)?.labels).length
    setButtonText(this.#startButton, describeButton(nPending, usable.length, rows.length))
    this.#startButton.disabled = !isReady || usable.length === 0 || model.id === null
    getElement<HTMLButtonElement>('save-list').disabled = rows.length === 0
    const nSelected = rows.filter(({ checkbox }) => checkbox!.checked).length
    getElement('batch-selection').textContent =
      nSelected > 1
        ? `${nSelected} are selected. If you change the sampling rate or calibration file of one, ` +
          'the others change too.'
        : 'To use the same calibration file for several recordings, select them first.'
  }

  async #start(): Promise<void> {
    // pressing enter can submit the form even if its fields are disabled
    if (this.#controller || this.#startButton.disabled) return
    this.#error.hidden = true
    this.#table.showMessage(null)
    const epochLength = this.#epochLength.valueAsNumber
    if (!(this.#minBoutLength.valueAsNumber >= epochLength)) {
      this.showError(`The minimum bout length must be at least ${epochLength} seconds (one epoch)`)
      return
    }
    const rows = this.#getPending(this.#table.rows.filter((row) => this.#getStatus(row).usable))
    const controller = new AbortController()
    this.#controller = controller
    this.#fieldset.disabled = true
    try {
      if (!(await this.#confirmReplacing(rows))) return
      this.#progress.hidden = false
      await this.#score(rows, controller.signal)
    } catch (error) {
      if (!controller.signal.aborted) this.showError(getMessage(error))
    } finally {
      this.#controller = null
      this.#fieldset.disabled = false
      this.#progress.hidden = true
      // it might be asking whether to stop
      closeConfirmation()
      // some of the label files are new
      this.#table.updateMenus()
      this.#update()
    }
  }

  /** Show which files will be replaced, if there are any. */
  async #confirmReplacing(rows: Row[]): Promise<boolean> {
    const ids = rows.map(({ labels }) => getFileId(labels!))
    const files = await call<{ exists: boolean; hasOtherColumns: boolean }[]>('check-label-files', {
      ids,
    })
    const replaced: string[] = []
    files.forEach(({ exists, hasOtherColumns }, i) => {
      const labels = rows[i].labels!
      // files can be created or deleted after they're chosen
      ;(labels.file as LocalFile).exists = exists
      if (!exists) return
      const note = hasOtherColumns ? ' (its other columns will be lost)' : ''
      replaced.push(describeLocation(labels) + note)
    })
    if (replaced.length === 0) return true
    const text = isChecked('batch-only-undefined')
      ? 'Undefined epochs will get new labels. Other epochs can also change, but only if they’re in ' +
        'a bout that’s too short.'
      : 'All of the existing labels will be replaced. This can’t be undone.'
    return confirmChoice(
      `Replace ${formatCount(replaced.length, 'label file')}?`,
      text,
      ['Cancel', 'Replace and score'],
      replaced,
    )
  }

  async #score(rows: Row[], signal: AbortSignal): Promise<void> {
    this.#table.rememberChannels(rows)
    let nScored = 0
    for (const [i, row] of rows.entries()) {
      const text = `Scoring recording ${i + 1} of ${rows.length}: ${describeLocation(row.recording)}`
      const onProgress = (fraction: number) =>
        updateProgress(this.#progress, text, (i + fraction) / rows.length)
      onProgress(0)
      if (await this.#scoreRow(row, signal, onProgress)) nScored++
      this.#update()
    }
    const nFailed = rows.length - nScored
    this.#table.showMessage(
      `${formatCount(nScored, 'recording')} ${nScored === 1 ? 'was' : 'were'} scored.` +
        (nFailed > 0
          ? ` ${formatCount(nFailed, 'recording')} couldn’t be scored. The table explains why.`
          : ''),
    )
  }

  /** Score a recording and save its labels. If this fails, the error is shown in the table. */
  async #scoreRow(
    row: Row,
    signal: AbortSignal,
    onProgress: (fraction: number) => void,
  ): Promise<boolean> {
    const labels = row.labels!
    const result: ScoringResult = {
      options: this.#describeOptions(row),
      labels: null,
      warnings: [],
      error: null,
    }
    try {
      const request = {
        ...this.#getRequest(row),
        // the user already agreed to this. Otherwise, the file was created after we checked.
        canReplace: !isMissing(labels.file),
      }
      const output = await runTask<{ labels: Int8Array; warnings: string[] }>(
        'score-file',
        request,
        onProgress,
        signal,
      )
      result.labels = output.labels
      result.warnings = output.warnings.map((text) => text.replace(/\.$/, ''))
      ;(labels.file as LocalFile).exists = true
    } catch (error) {
      signal.throwIfAborted()
      result.error = getMessage(error)
    } finally {
      this.#table.forgetLabelContents(labels)
    }
    this.#results.set(row, result)
    return result.error === null
  }
}
