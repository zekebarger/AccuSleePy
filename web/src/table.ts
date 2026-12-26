// The table of recordings in the screens for training a model and scoring multiple recordings
import type { AppFile, Backend, ChosenFile, RecordingSummary } from './backend'
import { describeChannel, guessChannel, loadChannelNames, storeChannelNames } from './channels'
import { getElement } from './dom'
import {
  type AddedFile,
  type AddedRecording,
  describeLocation,
  describeUnrecognized,
  isSameFile,
  matchCalibration,
  matchLabels,
  sortFiles,
} from './matching'
import type { ChannelChoice } from './readers/edf'

const SIGNALS = ['eeg', 'emg'] as const

/** The value of an option that opens a dialog, instead of being a file */
const CHOOSE_FILE = 'choose'

/** A recording in the table */
export interface Row {
  recording: AddedRecording
  labels: AddedFile | null
  /** only used for scoring */
  calibration: AddedFile | null
  /** Label files that are only listed for this recording. The first one is the default. */
  ownLabels: AddedFile[]
  element: HTMLTableRowElement
  labelMenu: HTMLSelectElement
  calibrationMenu: HTMLSelectElement | null
  /** Where those files are. These are hidden if it's the same folder as the recording. */
  labelLocation: HTMLElement
  calibrationLocation: HTMLElement
  /** if several are selected, some changes affect all of them */
  checkbox: HTMLInputElement | null
  status: HTMLElement
  /** for EDF files, which channels to use. Otherwise, there's a sampling rate. */
  channelMenus: Record<keyof ChannelChoice, HTMLSelectElement> | null
  samplingRate: HTMLInputElement | null
  /** whether the sampling rate is different from the default */
  hasOwnRate: boolean
}

export type LabelContents = { labels: Float64Array } | { error: string }

export interface RowStatus {
  /** null if we don't know yet */
  usable: boolean | null
  text: string
  /** By default, only rows that can't be used are marked as problems. */
  isProblem?: boolean
}

/** Things that are different when the recordings are going to be scored */
export interface ScoringColumns {
  /** Find out where to save labels for each recording, unless the user chooses a file. */
  getDefaultLabels(recordings: AddedFile[]): Promise<AddedFile[]>
  /** Ask the user where to save labels for a recording. This returns null if they cancel. */
  chooseNewLabels(recording: AddedFile): Promise<AddedFile | null>
  /** Ask the user for a calibration file. This returns null if they cancel. */
  chooseCalibration(): Promise<AddedFile | null>
}

interface TableOptions {
  /** what the IDs of its elements have in common */
  name: 'training' | 'batch'
  /** IDs of the inputs for adding files and folders */
  inputs: string[]
  backend: Backend
  /** the default sampling rate */
  samplingRate: HTMLInputElement
  scoring?: ScoringColumns
  /** called after anything changes, except for fields and menus. Those have their own events. */
  onChange: () => void
  onError: (message: string) => void
}

const getMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))
export const formatCount = (count: number, noun: string) =>
  `${count.toLocaleString('en')} ${noun}${count === 1 ? '' : 's'}`

/** Check whether a file hasn't been created yet, or is gone. Only the native window knows. */
export const isMissing = (file: AppFile) => 'exists' in file && file.exists === false

const getId = (file: AddedFile | null) => (file && 'id' in file.file ? file.file.id : null)

/** Check whether these are at the same location. Only the native window knows for sure. */
export const isSameLocation = (a: AddedFile | null, b: AddedFile | null) =>
  a === b || (getId(a) !== null && getId(a) === getId(b))

/** Check whether a recording still needs a label file, or would get a new one. */
const needsLabels = ({ labels, ownLabels }: Row) =>
  !labels || (labels === ownLabels[0] && isMissing(labels.file))

/** Display a path, and allow it to be divided between lines. */
function showPath(element: HTMLElement, path: string): void {
  const parts = path.split(/(?<=[/\\])/)
  element.replaceChildren(...parts.flatMap((part) => [part, document.createElement('wbr')]))
}

/** Describe a file in a menu. If the full path is known, the name is first so that it's visible. */
const describeBriefly = (added: AddedFile) =>
  'location' in added.file ? `${added.file.name} (${added.group})` : describeLocation(added)

/** Make a list of files without repeating any, but keep the one that's selected. */
const removeDuplicates = (files: AddedFile[], selected: AddedFile | null) =>
  files.filter(
    (file, i) =>
      file === selected ||
      (!isSameLocation(file, selected) &&
        files.findIndex((other) => isSameLocation(file, other)) === i),
  )

export class RecordingTable {
  readonly #options: TableOptions
  readonly #body: HTMLElement
  readonly #message: HTMLElement
  readonly #selectAll: HTMLInputElement | null
  #rows: Row[] = []
  #labelFiles: AddedFile[] = []
  #calibrationFiles: AddedFile[] = []
  /** contents of the label files that were chosen, or null while they're being read */
  readonly #labelContents = new Map<AddedFile, LabelContents | null>()
  /** number of times that files were added */
  #nBatches = 0

  constructor(options: TableOptions) {
    this.#options = options
    const { name, inputs, backend, samplingRate, onError } = options
    const table = getElement(`${name}-table`)
    this.#body = table.querySelector('tbody')!
    this.#message = getElement(`${name}-message`)
    this.#selectAll = table.querySelector<HTMLInputElement>('thead input')
    for (const id of inputs) {
      const input = getElement<HTMLInputElement>(id)
      input.addEventListener('change', () => {
        const files = backend.getFiles(input)
        // allow the same files to be chosen again
        input.value = ''
        const isFolder = input.webkitdirectory
        if (files.length === 0 && !isFolder) return
        this.#add(files, isFolder).catch((error) => onError(getMessage(error)))
      })
    }
    samplingRate.addEventListener('input', () => this.#updateRates())
    this.#selectAll?.addEventListener('input', () => {
      for (const { checkbox } of this.#rows) checkbox!.checked = this.#selectAll!.checked
    })
    getElement(`clear-${name}`).addEventListener('click', () => {
      this.#clear()
      this.#updateTable()
    })
  }

  get rows(): readonly Row[] {
    return this.#rows
  }

  get hasLabelFiles(): boolean {
    return this.#labelFiles.length > 0
  }

  #clear(): void {
    this.#rows = []
    this.#labelFiles = []
    this.#calibrationFiles = []
    this.#labelContents.clear()
  }

  /** Get the sampling rate of a recording. This is NaN if it's unknown, or in an EDF file. */
  getSamplingRate({ samplingRate }: Row): number {
    return samplingRate ? samplingRate.valueAsNumber : Number.NaN
  }

  /** Get the positions of the channels to use, if it's an EDF file. */
  getChannels({ channelMenus }: Row): ChannelChoice | null {
    if (!channelMenus) return null
    return { eeg: Number(channelMenus.eeg.value), emg: Number(channelMenus.emg.value) }
  }

  /** Describe a problem with a recording that has nothing to do with its other files. */
  getProblem(row: Row): string | null {
    const { recording, channelMenus } = row
    if (recording.problem) return recording.problem
    if (channelMenus && SIGNALS.some((signal) => channelMenus[signal].value === '')) {
      return 'Choose the EEG and EMG channels'
    }
    if (!channelMenus && !(this.getSamplingRate(row) > 0)) return 'Enter the sampling rate'
    return null
  }

  /** Replace all of the recordings, but not the settings that apply to every one of them. */
  async setRows(
    rows: (Pick<Row, 'labels' | 'calibration'> & {
      recording: AddedRecording
      samplingRate: number
    })[],
  ): Promise<void> {
    const defaults = await this.#options.scoring?.getDefaultLabels(
      rows.map(({ recording }) => recording),
    )
    this.#clear()
    const { samplingRate: defaultRate } = this.#options
    const firstRate = rows.find(({ recording, samplingRate }) => !recording.edf && samplingRate > 0)
    if (firstRate) defaultRate.value = String(firstRate.samplingRate)
    rows.forEach(({ recording, labels, calibration, samplingRate }, i) => {
      const row = this.#createRow(recording, defaults?.[i])
      if (labels) {
        if (isMissing(labels.file)) row.ownLabels.push(labels)
        else this.#labelFiles.push(labels)
        row.labels = labels
      }
      if (calibration) {
        const known = this.#calibrationFiles.find((file) => isSameLocation(file, calibration))
        if (!known) this.#calibrationFiles.push(calibration)
        row.calibration = known ?? calibration
      }
      if (row.samplingRate && samplingRate > 0 && samplingRate !== defaultRate.valueAsNumber) {
        row.samplingRate.value = String(samplingRate)
        row.hasOwnRate = true
      }
      this.#rows.push(row)
    })
    this.#updateTable()
  }

  /** Add recordings and the files that belong to them. */
  async #add(files: ChosenFile[], isFolder: boolean): Promise<void> {
    const { backend, scoring } = this.#options
    this.showMessage('Looking for recordings…')
    const batch = this.#nBatches++
    const clearMessage = () => this.showMessage(null)
    const contents = await backend
      .identifyFiles(files.map(({ file }) => file))
      .finally(clearMessage)
    const { recordings, labels, calibration, unrecognized } = sortFiles(files, contents, batch)
    const defaults = await scoring?.getDefaultLabels(recordings)
    this.#labelFiles.push(...labels)
    // models don't need these for training
    if (scoring) this.#calibrationFiles.push(...calibration)
    else unrecognized.push(...calibration.map(({ file }) => file))
    recordings.forEach((recording, i) => {
      const row = this.#createRow(recording, defaults?.[i])
      const index = this.#rows.findIndex((other) => isSameFile(other.recording, recording))
      if (index === -1) this.#rows.push(row)
      else {
        this.#copyChoices(this.#rows[index], row, labels)
        this.#rows[index] = row
      }
    })
    // new files might belong to recordings that were already there
    const all = this.#rows.map(({ recording }) => recording)
    for (const row of this.#rows) {
      row.labels ??= matchLabels(row.recording, all, this.#labelFiles)
      row.calibration ??= matchCalibration(row.recording, all, this.#calibrationFiles)
    }

    this.#updateTable()
    if (isFolder) {
      const found = recordings.length + labels.length > 0
      this.showMessage(found ? null : 'There aren’t any recordings or label files in that folder.')
    } else {
      this.showMessage(
        unrecognized.length > 0 ? describeUnrecognized(unrecognized, Boolean(scoring)) : null,
      )
    }
  }

  /**
   * Keep what the user chose for a recording that was added again.
   *
   * @param labels label files that were added with it
   */
  #copyChoices(previous: Row, row: Row, labels: AddedFile[]): void {
    // the user might have added it again because the labels changed
    const { group } = row.recording
    const name = previous.labels?.file.name
    const isDefault = previous.labels === previous.ownLabels[0]
    row.ownLabels.push(...previous.ownLabels.slice(1))
    if (previous.labels && !isDefault) {
      row.labels =
        labels.find((other) => other.group === group && other.file.name === name) ?? previous.labels
    }
    row.calibration = previous.calibration
    if (row.checkbox) row.checkbox.checked = previous.checkbox!.checked
    if (row.samplingRate && previous.samplingRate) {
      row.samplingRate.value = previous.samplingRate.value
      row.hasOwnRate = previous.hasOwnRate
    }
    for (const signal of SIGNALS) {
      if (!row.channelMenus || !previous.channelMenus) break
      row.channelMenus[signal].value = previous.channelMenus[signal].value
    }
  }

  /** @param defaultLabels where to save labels if the user doesn't choose a file */
  #createRow(recording: AddedRecording, defaultLabels?: AddedFile): Row {
    const element = document.createElement('tr')
    const path = describeLocation(recording)
    const isScoring = Boolean(this.#options.scoring)
    const createMenu = (label: string) => {
      const menu = document.createElement('select')
      menu.setAttribute('aria-label', `${label} for ${path}`)
      return menu
    }
    const row: Row = {
      recording,
      labels: defaultLabels ?? null,
      calibration: null,
      ownLabels: defaultLabels ? [defaultLabels] : [],
      element,
      labelMenu: createMenu('Labels'),
      calibrationMenu: isScoring ? createMenu('Calibration file') : null,
      labelLocation: document.createElement('small'),
      calibrationLocation: document.createElement('small'),
      checkbox: null,
      status: document.createElement('span'),
      channelMenus: null,
      samplingRate: null,
      hasOwnRate: false,
    }

    if (isScoring) {
      row.checkbox = document.createElement('input')
      row.checkbox.type = 'checkbox'
      row.checkbox.setAttribute('aria-label', `Select ${path}`)
      element.insertCell().append(row.checkbox)
    }
    const header = document.createElement('th')
    header.scope = 'row'
    showPath(header, path)
    element.append(header)

    const signals = element.insertCell()
    if (recording.edf) {
      row.channelMenus = this.#createChannelMenus(row, createMenu)
      signals.append(row.channelMenus.eeg, row.channelMenus.emg)
    } else {
      row.samplingRate = this.#createRateField(row, path)
      signals.append(row.samplingRate)
    }

    row.labelMenu.addEventListener('input', () => {
      const { value } = row.labelMenu
      if (value === CHOOSE_FILE) void this.#chooseNewLabels(row)
      else this.#chooseLabels(row, value === '' ? null : this.#getLabelChoices(row)[Number(value)])
    })
    element.insertCell().append(row.labelMenu, row.labelLocation)
    const { calibrationMenu } = row
    if (calibrationMenu) {
      calibrationMenu.addEventListener('input', () => {
        const { value } = calibrationMenu
        if (value === CHOOSE_FILE) void this.#chooseCalibration(row)
        else {
          const files = this.#getCalibrationChoices(row)
          this.#setCalibration(row, value === '' ? null : files[Number(value)])
        }
      })
      element.insertCell().append(calibrationMenu, row.calibrationLocation)
    }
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

  #createChannelMenus(row: Row, createMenu: (label: string) => HTMLSelectElement) {
    const { channels } = row.recording.edf!
    const names = loadChannelNames()
    const create = (signal: keyof ChannelChoice) => {
      const name = signal.toUpperCase()
      const menu = createMenu(`${name} channel`)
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
    return { eeg: create('eeg'), emg: create('emg') }
  }

  /** Create a field that has the default sampling rate, until the user changes it. */
  #createRateField(row: Row, path: string): HTMLInputElement {
    const { samplingRate: defaultRate } = this.#options
    const input = document.createElement('input')
    Object.assign(input, { type: 'number', min: '1', step: 'any', value: defaultRate.value })
    input.setAttribute('aria-label', `Sampling rate for ${path}`)
    input.title = 'You can change this if it’s different from the other recordings'
    input.addEventListener('input', () => {
      for (const other of this.#getSelected(row)) {
        if (!other.samplingRate) continue
        other.hasOwnRate = true
        if (other !== row) other.samplingRate.value = input.value
      }
    })
    // wait until the user leaves the field, in case they're about to enter something else
    input.addEventListener('change', () => {
      for (const other of this.#rows) {
        const value = other.samplingRate?.value
        if (value === '' || value === defaultRate.value) other.hasOwnRate = false
      }
      this.#updateRates()
      this.#options.onChange()
    })
    return input
  }

  /** After the default sampling rate changes, use it for recordings that don't have their own. */
  #updateRates(): void {
    for (const { samplingRate, hasOwnRate } of this.#rows) {
      if (samplingRate && !hasOwnRate) samplingRate.value = this.#options.samplingRate.value
    }
  }

  /** Get the rows that should change when one of them does. */
  #getSelected(row: Row): Row[] {
    return row.checkbox?.checked ? this.#rows.filter(({ checkbox }) => checkbox!.checked) : [row]
  }

  /** Choose labels for a recording, and for others without labels that have a similar file. */
  #chooseLabels(row: Row, labels: AddedFile | null): void {
    row.labels = labels
    this.#showLocation(row, labels, row.labelMenu, row.labelLocation)
    if (!labels || row.ownLabels.includes(labels)) return
    const { name } = labels.file
    for (const other of this.#rows) {
      if (other === row || !needsLabels(other)) continue
      const { group } = other.recording
      // there could be several recordings in a folder, and they can't all have the same labels
      if (this.#rows.filter(({ recording }) => recording.group === group).length > 1) continue
      other.labels =
        this.#labelFiles.find((file) => file.group === group && file.file.name === name) ??
        other.labels
      this.#updateLabelMenu(other)
    }
  }

  /** Ask where to save labels. */
  async #chooseNewLabels(row: Row): Promise<void> {
    const { scoring, onChange, onError } = this.#options
    // the menu shouldn't say this while the dialog is open, or if the user cancels
    this.#updateLabelMenu(row)
    try {
      const file = await scoring!.chooseNewLabels(row.recording)
      if (!file) return
      const known = this.#getLabelChoices(row).find((other) => isSameLocation(other, file))
      if (!known) row.ownLabels.push(file)
      row.labels = known ?? file
      this.#updateLabelMenu(row)
      onChange()
    } catch (error) {
      onError(getMessage(error))
    }
  }

  /** Use a calibration file for a recording, and for the others if several are selected. */
  #setCalibration(row: Row, calibration: AddedFile | null): void {
    for (const other of this.#getSelected(row)) {
      other.calibration = calibration
      this.#updateCalibrationMenu(other)
    }
  }

  /** Ask for a calibration file that isn't in the menu. */
  async #chooseCalibration(row: Row): Promise<void> {
    const { scoring, onChange, onError } = this.#options
    // the menu shouldn't say this while the dialog is open, or if the user cancels
    this.#updateCalibrationMenu(row)
    try {
      const file = await scoring!.chooseCalibration()
      if (!file) return
      const known = this.#calibrationFiles.find((other) => isSameLocation(other, file))
      if (!known) this.#calibrationFiles.push(file)
      this.#setCalibration(row, known ?? file)
      // the other recordings can use it too
      this.updateMenus()
      onChange()
    } catch (error) {
      onError(getMessage(error))
    }
  }

  /** Show where a file is, since the menu only has space for part of its name. */
  #showLocation(
    { recording }: Row,
    file: AddedFile | null,
    menu: HTMLSelectElement,
    element: HTMLElement,
  ): void {
    const path = file ? describeLocation(file) : ''
    menu.title = path
    element.hidden = !file || file.group === recording.group
    showPath(element, path)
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

  /** Use the channels from the first of these EDF files next time, if there is one. */
  rememberChannels(rows: Row[]): void {
    const row = rows.find(({ recording }) => recording.edf)
    if (!row) return
    const getName = (signal: keyof ChannelChoice) =>
      row.recording.edf!.channels[Number(row.channelMenus![signal].value)].label
    storeChannelNames({ eeg: getName('eeg'), emg: getName('emg') })
  }

  /** Display the current list of recordings and other files. */
  #updateTable(): void {
    const { name } = this.#options
    const isEmpty = this.#rows.length === 0
    this.#body.replaceChildren(...this.#rows.map(({ element }) => element))
    getElement(`${name}-table`).hidden = isEmpty
    getElement(`${name}-empty`).hidden = !isEmpty
    const nCalibration = this.#calibrationFiles.length
    const nFiles = this.#labelFiles.length + nCalibration
    getElement(`clear-${name}`).hidden = isEmpty && nFiles === 0
    let count = isEmpty ? '' : formatCount(this.#rows.length, 'recording')
    if (isEmpty && nFiles > 0) {
      const files = formatCount(nFiles, nCalibration > 0 ? 'other file' : 'label file')
      count = `${files}, but no recordings yet`
    }
    getElement(`${name}-count`).textContent = count
    this.updateMenus()
    this.showMessage(null)
    this.#options.onChange()
  }

  updateMenus(): void {
    for (const row of this.#rows) {
      this.#updateLabelMenu(row)
      this.#updateCalibrationMenu(row)
    }
  }

  #getLabelChoices = ({ labels, ownLabels }: Row) =>
    removeDuplicates([...ownLabels, ...this.#labelFiles], labels)

  #getCalibrationChoices = ({ calibration }: Row) =>
    removeDuplicates(this.#calibrationFiles, calibration)

  /** List the label files that can be used for a recording, starting with the closest ones. */
  #updateLabelMenu(row: Row): void {
    const { labels, labelMenu } = row
    const isScoring = Boolean(this.#options.scoring)
    // when scoring, there's always a default
    const placeholder = isScoring ? [] : [new Option('Choose labels…', '')]
    const groups = this.#createOptions(row, this.#getLabelChoices(row), 'label files')
    const others = isScoring ? [new Option('Choose another file…', CHOOSE_FILE)] : []
    labelMenu.replaceChildren(...placeholder, ...groups, ...others)
    labelMenu.value = labels ? String(this.#getLabelChoices(row).indexOf(labels)) : ''
    this.#showLocation(row, labels, labelMenu, row.labelLocation)
  }

  #updateCalibrationMenu(row: Row): void {
    const { calibration, calibrationMenu } = row
    if (!calibrationMenu) return
    const files = this.#getCalibrationChoices(row)
    calibrationMenu.replaceChildren(
      new Option('No file chosen', ''),
      ...this.#createOptions(row, files, 'calibration files'),
      new Option('Choose a file…', CHOOSE_FILE),
    )
    calibrationMenu.value = calibration ? String(files.indexOf(calibration)) : ''
    this.#showLocation(row, calibration, calibrationMenu, row.calibrationLocation)
  }

  /** Create options for files, in groups. Their values are their positions in the list. */
  #createOptions({ recording, ownLabels }: Row, files: AddedFile[], description: string) {
    const nearby = document.createElement('optgroup')
    const isKnown = recording.folder !== '' || 'location' in recording.file
    nearby.label = isKnown ? 'Same folder' : 'Added together'
    const others = document.createElement('optgroup')
    others.label = `Other ${description}`
    const first: HTMLOptionElement[] = []
    files.forEach((file, i) => {
      const isOwn = ownLabels.includes(file)
      const isNearby = isOwn || file.group === recording.group
      const name = file.group === recording.group ? file.file.name : describeBriefly(file)
      const suffix = !isMissing(file.file) ? '' : isOwn ? ' (new file)' : ' (missing)'
      const option = new Option(name + suffix, `${i}`)
      if (isOwn) first.push(option)
      else (isNearby ? nearby : others).append(option)
    })
    return [...first, ...[nearby, others].filter((group) => group.childElementCount > 0)]
  }

  /** Get labels from a file, or null if they aren't available yet. */
  getLabelContents(file: AddedFile): LabelContents | null {
    const contents = this.#labelContents.get(file)
    if (contents !== undefined) return contents
    this.#labelContents.set(file, null)
    this.#options.backend
      .readLabels(file.file)
      .then(
        (labels): LabelContents => ({ labels }),
        (error): LabelContents => ({ error: `Label file: ${getMessage(error)}` }),
      )
      .then((result) => {
        this.#labelContents.set(file, result)
        this.#options.onChange()
      })
    return null
  }

  /** Read a label file again the next time it's needed. */
  forgetLabelContents(file: AddedFile): void {
    this.#labelContents.delete(file)
  }

  /**
   * Check every recording again, after something changes.
   *
   * @returns the ones that can be used, and whether we know that yet for all of them
   */
  update(getStatus: (row: Row) => RowStatus): { usable: Row[]; isReady: boolean } {
    const usable: Row[] = []
    let isReady = true
    for (const row of this.#rows) {
      const status = getStatus(row)
      if (status.usable) usable.push(row)
      if (status.usable === null) isReady = false
      const isProblem = status.isProblem ?? status.usable === false
      row.status.textContent = isProblem ? `⚠ ${status.text}` : status.text
      row.status.classList.toggle('problem', isProblem)
    }
    if (this.#selectAll) {
      const nSelected = this.#rows.filter(({ checkbox }) => checkbox!.checked).length
      this.#selectAll.checked = nSelected > 0 && nSelected === this.#rows.length
      this.#selectAll.indeterminate = nSelected > 0 && nSelected < this.#rows.length
    }
    return { usable, isReady }
  }

  showMessage(text: string | null): void {
    this.#message.textContent = text
    this.#message.hidden = !text
  }
}

/** Combine a file with what we found out about it. */
export const describeRecording = (
  file: AddedFile,
  contents: Partial<RecordingSummary>,
): AddedRecording => ({ ...file, edf: null, nSamples: null, problem: null, ...contents })
