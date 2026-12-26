// The screen for training a classification model
import type { AppTrainingRecording, Backend, ChosenFile } from './backend'
import { describeChannel, guessChannel, loadChannelNames, storeChannelNames } from './channels'
import type { Config } from './config'
import { getElement } from './dom'
import { isLocal } from './local/server'
import {
  type AddedFile,
  type AddedRecording,
  checkLabels,
  countEpochs,
  getPath,
  isSameFile,
  matchLabels,
  sortFiles,
} from './matching'
import type { ChannelChoice } from './readers/edf'
import { countLabels, describeCounts } from './readers/labels'
import { download } from './save'
import type { TrainedModel } from './worker/protocol'

const SIGNALS = ['eeg', 'emg'] as const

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

/** A recording in the table */
interface Row {
  recording: AddedRecording
  labels: AddedFile | null
  result: ProcessingResult | null
  element: HTMLTableRowElement
  labelMenu: HTMLSelectElement
  status: HTMLElement
  /** for EDF files, which channels to use. Otherwise, a sampling rate for only this recording. */
  channelMenus: Record<keyof ChannelChoice, HTMLSelectElement> | null
  samplingRate: HTMLInputElement | null
}

type LabelContents = { labels: Float64Array } | { error: string }

interface RowStatus {
  /** null if we don't know yet */
  usable: boolean | null
  text: string
}

const getMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))
const formatCount = (count: number, noun: string) =>
  `${count.toLocaleString('en')} ${noun}${count === 1 ? '' : 's'}`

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
  readonly #tableBody = getElement('training-table').querySelector('tbody')!
  readonly #startButton = getElement<HTMLButtonElement>('start-training')
  readonly #message = getElement('training-message')
  readonly #progress = getElement('training-progress')
  readonly #error = getElement('training-error')
  readonly #resultSection = getElement('training-result')
  readonly #saveStatus = getElement('model-save-status')
  readonly #dialog = getElement<HTMLDialogElement>('confirm-training')
  #config: Config
  #rows: Row[] = []
  #labelFiles: AddedFile[] = []
  /** contents of the label files that were chosen, or null while they're being read */
  readonly #labelContents = new Map<AddedFile, LabelContents | null>()
  /** number of times that files were added */
  #nBatches = 0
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

    for (const id of ['add-files', 'add-folder']) {
      const input = getElement<HTMLInputElement>(id)
      input.addEventListener('change', () => {
        const files = backend.getFiles(input)
        // allow the same files to be chosen again
        input.value = ''
        const isFolder = input.webkitdirectory
        if (files.length === 0 && !isFolder) return
        this.#add(files, isFolder).catch((error) => this.showError(getMessage(error)))
      })
    }
    // this includes the menus and fields in the table
    this.#form.addEventListener('input', () => this.#update())
    this.#form.addEventListener('submit', (event) => {
      event.preventDefault()
      void this.#start()
    })
    getElement('clear-training').addEventListener('click', () => {
      this.#rows = []
      this.#labelFiles = []
      this.#labelContents.clear()
      this.#updateTable()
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
    if (this.#samplingRate.value === '') this.#samplingRate.value = samplingRate
    this.#update()
  }

  async #close(): Promise<void> {
    if (this.#controller) {
      const stop = await this.#confirm(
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
    return this.#confirm(
      'Continue without saving the model?',
      'You haven’t saved the model that you trained, and it will be lost.',
      ['Keep the model', 'Continue without saving'],
    )
  }

  /** @returns whether the user chose the second option */
  #confirm(title: string, text: string, options: [string, string]): Promise<boolean> {
    const dialog = this.#dialog
    dialog.querySelector('h2')!.textContent = title
    dialog.querySelector('p')!.textContent = text
    const buttons = dialog.querySelectorAll('button')
    return new Promise((resolve) => {
      let confirmed = false
      buttons.forEach((button, i) => {
        button.textContent = options[i]
        button.onclick = () => {
          confirmed = i === 1
          dialog.close()
        }
      })
      dialog.addEventListener('close', () => resolve(confirmed), { once: true })
      dialog.showModal()
    })
  }

  /** Add recordings and label files to the table. */
  async #add(files: ChosenFile[], isFolder: boolean): Promise<void> {
    this.#error.hidden = true
    this.#showMessage('Looking for recordings…')
    const batch = this.#nBatches++
    const contents = await this.#backend
      .identifyFiles(files.map(({ file }) => file))
      .finally(() => this.#showMessage(null))
    const { recordings, labels, unrecognized } = sortFiles(files, contents, batch)
    this.#labelFiles.push(...labels)
    for (const recording of recordings) {
      const row = this.#createRow(recording)
      const index = this.#rows.findIndex((other) => isSameFile(other.recording, recording))
      if (index === -1) {
        this.#rows.push(row)
        continue
      }
      // the user might have added it again because the labels changed
      const previous = this.#rows[index]
      const name = previous.labels?.file.name
      row.labels =
        labels.find(({ group, file }) => group === recording.group && file.name === name) ??
        previous.labels
      if (row.samplingRate && previous.samplingRate) {
        row.samplingRate.value = previous.samplingRate.value
      }
      for (const signal of SIGNALS) {
        if (!row.channelMenus || !previous.channelMenus) break
        row.channelMenus[signal].value = previous.channelMenus[signal].value
      }
      this.#rows[index] = row
    }
    // new label files might belong to recordings that were already there
    const all = this.#rows.map(({ recording }) => recording)
    for (const row of this.#rows) row.labels ??= matchLabels(row.recording, all, this.#labelFiles)

    this.#updateTable()
    if (isFolder) {
      const found = recordings.length + labels.length > 0
      this.#showMessage(found ? null : 'There aren’t any recordings or label files in that folder.')
    } else {
      const names = unrecognized.map(({ name }) => name).join(', ')
      this.#showMessage(
        names &&
          `Not a recording or label file: ${names}. Recordings need “eeg” and “emg” columns, and ` +
            'label files need a “brain_state” column.',
      )
    }
  }

  #createRow(recording: AddedRecording): Row {
    const element = document.createElement('tr')
    const path = getPath(recording)
    const header = document.createElement('th')
    header.scope = 'row'
    // allow long paths to be divided between lines
    header.append(...path.split(/(?<=\/)/).flatMap((part) => [part, document.createElement('wbr')]))
    element.append(header)

    const labelMenu = document.createElement('select')
    labelMenu.setAttribute('aria-label', `Labels for ${path}`)
    const row: Row = {
      recording,
      labels: null,
      result: null,
      element,
      labelMenu,
      status: document.createElement('span'),
      channelMenus: null,
      samplingRate: null,
    }
    labelMenu.addEventListener('input', () => {
      this.#chooseLabels(row, this.#labelFiles[Number(labelMenu.value)] ?? null)
    })

    const signals = element.insertCell()
    if (recording.edf) {
      const { channels } = recording.edf
      const names = loadChannelNames()
      const createMenu = (signal: keyof ChannelChoice) => {
        const menu = document.createElement('select')
        const name = signal.toUpperCase()
        menu.setAttribute('aria-label', `${name} channel for ${path}`)
        menu.append(
          new Option(`Choose the ${name}`, ''),
          ...channels.map((channel, i) => new Option(describeChannel(channel), `${i}`)),
        )
        // the placeholder is first
        menu.selectedIndex = guessChannel(channels, signal, names[signal]) + 1
        let previous = menu.value
        menu.addEventListener('input', () => {
          this.#copyChannel(row, signal, previous)
          previous = menu.value
        })
        return menu
      }
      row.channelMenus = { eeg: createMenu('eeg'), emg: createMenu('emg') }
      signals.append(row.channelMenus.eeg, row.channelMenus.emg)
    } else {
      const input = document.createElement('input')
      Object.assign(input, { type: 'number', min: '1', step: 'any' })
      input.setAttribute('aria-label', `Sampling rate for ${path}`)
      input.title = 'Only change this if it’s different from the other recordings'
      row.samplingRate = input
      signals.append(input)
    }

    element.insertCell().append(labelMenu)
    element.insertCell().append(row.status)
    const remove = document.createElement('button')
    remove.type = 'button'
    remove.className = 'dismiss'
    remove.textContent = '×'
    remove.title = 'Remove'
    remove.setAttribute('aria-label', `Remove ${path}`)
    remove.addEventListener('click', () => {
      this.#rows = this.#rows.filter((other) => other !== row)
      this.#updateTable()
    })
    element.insertCell().append(remove)
    return row
  }

  /** Choose labels for a recording, and for others without labels that have a similar file. */
  #chooseLabels(row: Row, labels: AddedFile | null): void {
    row.labels = labels
    if (!labels) return
    for (const other of this.#rows) {
      if (other.labels || other === row) continue
      const { group } = other.recording
      // there could be several recordings in a folder, and they can't all have the same labels
      if (this.#rows.filter(({ recording }) => recording.group === group).length > 1) continue
      other.labels =
        this.#labelFiles.find((l) => l.group === group && l.file.name === labels.file.name) ?? null
      this.#updateLabelMenu(other)
    }
  }

  /** After a channel is changed, do the same thing in other recordings that have it. */
  #copyChannel(row: Row, signal: keyof ChannelChoice, previous: string): void {
    const getName = ({ recording }: Row, value: string) =>
      value === '' ? null : recording.edf!.channels[Number(value)].label
    const from = getName(row, previous)
    const to = getName(row, row.channelMenus![signal].value)
    if (to === null) return
    for (const other of this.#rows) {
      if (other === row || !other.channelMenus) continue
      const menu = other.channelMenus[signal]
      // leave it alone if it was different before
      if (menu.value !== '' && getName(other, menu.value) !== from) continue
      const index = other.recording.edf!.channels.findIndex(({ label }) => label === to)
      if (index !== -1) menu.value = String(index)
    }
  }

  /** Display the current list of recordings and label files. */
  #updateTable(): void {
    const isEmpty = this.#rows.length === 0
    this.#tableBody.replaceChildren(...this.#rows.map(({ element }) => element))
    getElement('training-table').hidden = isEmpty
    getElement('training-empty').hidden = !isEmpty
    getElement('clear-training').hidden = isEmpty && this.#labelFiles.length === 0
    let count = isEmpty ? '' : formatCount(this.#rows.length, 'recording')
    if (isEmpty && this.#labelFiles.length > 0) {
      count = `${formatCount(this.#labelFiles.length, 'label file')}, but no recordings yet`
    }
    getElement('training-count').textContent = count
    for (const row of this.#rows) this.#updateLabelMenu(row)
    this.#showMessage(null)
    this.#update()
  }

  /** List the label files that can be used for a recording, starting with the closest ones. */
  #updateLabelMenu({ recording, labels, labelMenu }: Row): void {
    const nearby = document.createElement('optgroup')
    nearby.label = recording.folder === '' ? 'Added together' : 'Same folder'
    const others = document.createElement('optgroup')
    others.label = 'Other label files'
    this.#labelFiles.forEach((file, i) => {
      const isNearby = file.group === recording.group
      const option = new Option(isNearby ? file.file.name : getPath(file), `${i}`)
      const group = isNearby ? nearby : others
      group.append(option)
    })
    const groups = [nearby, others].filter((group) => group.childElementCount > 0)
    labelMenu.replaceChildren(new Option('Choose labels…', ''), ...groups)
    labelMenu.value = labels ? String(this.#labelFiles.indexOf(labels)) : ''
  }

  #getOptions({ recording, channelMenus, samplingRate }: Row): ProcessingOptions {
    const { brain_states, emg_filter } = this.#config
    const getChannel = (signal: keyof ChannelChoice) => Number(channelMenus![signal].value)
    return {
      // EDF files have their own
      samplingRate: recording.edf
        ? 0
        : samplingRate!.value === ''
          ? this.#samplingRate.valueAsNumber
          : samplingRate!.valueAsNumber,
      channels: channelMenus && { eeg: getChannel('eeg'), emg: getChannel('emg') },
      epochLength: this.#epochLength.valueAsNumber,
      epochsPerImage: Number(this.#epochsPerImage.value),
      brain_states,
      emg_filter,
    }
  }

  /** Get the output from last time, if nothing has changed. */
  #getResult(row: Row): ProcessingResult | null {
    const { result } = row
    if (!result || result.labels !== row.labels) return null
    return result.options === JSON.stringify(this.#getOptions(row)) ? result : null
  }

  /** Check a recording and its labels, without reading the signals. */
  #getStatus(row: Row): RowStatus {
    const { recording, labels, channelMenus } = row
    const problem = (text: string): RowStatus => ({ usable: false, text })
    if (recording.problem) return problem(recording.problem)
    const { epochLength, samplingRate } = this.#getOptions(row)
    if (!(epochLength > 0)) return problem('Enter the epoch length')
    if (channelMenus && SIGNALS.some((signal) => channelMenus[signal].value === '')) {
      return problem('Choose the EEG and EMG channels')
    }
    if (!channelMenus && !(samplingRate > 0)) return problem('Enter the sampling rate')
    if (!labels) {
      return problem(this.#labelFiles.length > 0 ? 'Choose a label file' : 'Add a label file')
    }
    const contents = this.#getLabelContents(labels)
    if (!contents) return { usable: null, text: 'Reading the labels…' }
    if ('error' in contents) return problem(contents.error)
    const { brain_states } = this.#config
    const nEpochs = countEpochs(recording, samplingRate, epochLength)
    const message = checkLabels(contents.labels, brain_states, nEpochs)
    if (message) return problem(message)
    const error = this.#getResult(row)?.error
    if (error) return problem(error)
    return { usable: true, text: describeCounts(countLabels(contents.labels, brain_states)) }
  }

  /** Get labels from a file, or null if they aren't available yet. */
  #getLabelContents(file: AddedFile): LabelContents | null {
    const contents = this.#labelContents.get(file)
    if (contents !== undefined) return contents
    this.#labelContents.set(file, null)
    this.#backend
      .readLabels(file.file)
      .then(
        (labels): LabelContents => ({ labels }),
        (error): LabelContents => ({ error: `Label file: ${getMessage(error)}` }),
      )
      .then((result) => {
        this.#labelContents.set(file, result)
        this.#update()
      })
    return null
  }

  /** Check everything again, after something changes. */
  #update(): void {
    const states = this.#config.brain_states.filter((state) => state.is_scored)
    getElement('training-states').textContent = new Intl.ListFormat('en').format(
      states.map(({ name }) => name),
    )
    let nUsable = 0
    let isReady = true
    for (const row of this.#rows) {
      const { usable, text } = this.#getStatus(row)
      if (usable) nUsable++
      if (usable === null) isReady = false
      row.status.textContent = usable === false ? `⚠ ${text}` : text
      row.status.classList.toggle('problem', usable === false)
      if (row.samplingRate) row.samplingRate.placeholder = this.#samplingRate.value
    }
    const total = this.#rows.length
    this.#startButton.disabled = !isReady || nUsable === 0
    this.#startButton.textContent =
      nUsable > 0 && nUsable < total
        ? `Train with ${nUsable} of ${formatCount(total, 'recording')}`
        : 'Train'
  }

  showError(message: string): void {
    this.#error.textContent = message
    this.#error.hidden = false
  }

  #showMessage(text: string | null): void {
    this.#message.textContent = text
    this.#message.hidden = !text
  }

  /** @param fraction null if the duration is unknown */
  #showProgress(text: string, fraction: number | null): void {
    const label = this.#progress.querySelector('span')!
    // changing this only when necessary avoids repeating it to screen readers
    if (label.textContent !== text) label.textContent = text
    const bar = this.#progress.querySelector('progress')!
    if (fraction === null) bar.removeAttribute('value')
    else bar.value = fraction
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
      this.#dialog.close()
      this.#update()
    }
  }

  async #train(signal: AbortSignal): Promise<void> {
    const rows = this.#rows.filter((row) => this.#getStatus(row).usable)
    const epochLength = this.#epochLength.valueAsNumber
    const epochsPerImage = Number(this.#epochsPerImage.value)
    const calibrationFraction = Number(this.#calibrationFraction.value)
    const { brain_states: brainStates, hyperparameters } = this.#config
    const names = this.#getChannelNames(rows)
    if (names) storeChannelNames(names)

    // if this fails, it isn't because of one of the recordings
    this.#showProgress('Loading the software for training…', null)
    await this.#backend.tasks.run('prepare-training', null, undefined, signal)
    for (const [i, row] of rows.entries()) {
      if (this.#getResult(row)) continue
      const text = `Processing recording ${i + 1} of ${rows.length}: ${getPath(row.recording)}`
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
    row.result = result
  }

  /** Get the names of the channels in the first EDF file, to use them next time. */
  #getChannelNames(rows: Row[]) {
    const row = rows.find(({ recording }) => recording.edf)
    if (!row) return null
    const getName = (signal: keyof ChannelChoice) =>
      row.recording.edf!.channels[Number(row.channelMenus![signal].value)].label
    return { eeg: getName('eeg'), emg: getName('emg') }
  }

  /** @param rows recordings that seemed to be usable before they were processed */
  #showResult({ file, agreement }: TrainedModel, epochLength: number, rows: Row[]): void {
    this.#model = { file, name: getModelName(epochLength, new Date()), saved: false }
    const results = rows.map((row) => ({ path: getPath(row.recording), result: row.result! }))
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
    getElement('training-problems').replaceChildren(
      ...problems.map((text) => {
        const item = document.createElement('li')
        item.textContent = text
        return item
      }),
    )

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
