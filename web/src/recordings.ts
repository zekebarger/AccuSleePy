// The list of recordings, and the panel that shows the details of the one that's selected. The
// native window uses this for everything, and the hosted app uses it for training.
import type { AppFile, Backend, LabelContents, RecordingSummary } from './backend'
import {
  type ChannelNames,
  describeChannel,
  findChannel,
  guessChannel,
  loadChannelNames,
  storeChannelNames,
} from './channels'
import {
  describeLocation,
  describeNames,
  getFileKey,
  isMissing,
  isSameFile,
  isSameLocation,
} from './checking'
import { getElement, getNextPosition, setText } from './dom'
import { call, isLocal, type LocalFile } from './local/server'
import type { Log } from './message-log'
import type { ChannelChoice } from './readers/edf'

const SIGNALS = ['eeg', 'emg'] as const
const LIST_NAME = 'recordings.json'

export interface Recording extends RecordingSummary {
  file: AppFile
}

/** A recording in the list, and what the user chose for it */
export interface Row {
  recording: Recording
  labels: AppFile | null
  /** only used in the native window */
  calibration: AppFile | null
  /** in Hz, or null to use the default. This isn't a number if the user is still entering it. */
  samplingRate: number | null
  /** positions of the channels in an EDF file, or null if it's another kind of file */
  channels: Record<keyof ChannelChoice, number | null> | null
}

/** Whether something can be done with a recording */
export interface RowStatus {
  /** null if we don't know yet */
  usable: boolean | null
  /** a few words for the list */
  summary: string
  /** an explanation for the panel */
  text: string
  /** By default, only recordings that can't be used are marked as problems. */
  isProblem?: boolean
}

/** The contents of a list of recordings. See open_recording_list() in accusleepy/window/server.py. */
interface OpenedList {
  recordings: {
    recording: LocalFile
    labels: LocalFile | null
    calibration: LocalFile | null
    samplingRate: number
    /** only for EDF files. A name is empty if the user hadn't chosen that channel. */
    channels: ChannelNames | null
  }[]
  /** recordings that didn't have a file, so they were left out */
  nEmpty: number
}

/** What has to be stored to show the same list after the page is reloaded */
export interface ListState {
  rows: Row[]
  /** position of the one that's selected */
  selected: number
}

interface ListOptions {
  backend: Backend
  /** the default sampling rate */
  samplingRate: HTMLInputElement
  /** Called after anything changes, except for fields and menus. Those have their own events. */
  onChange: () => void
  /** Called when the user wants to score a recording manually. */
  onOpen: (row: Row) => void
  /** Called when the user wants to create a calibration file from a recording's labels. */
  onCreateCalibration: (row: Row) => void
  log: Log
}

export const formatCount = (count: number, noun: string) =>
  `${count.toLocaleString('en')} ${noun}${count === 1 ? '' : 's'}`

const getMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))

/** Display a path, and allow it to be divided between lines. */
function showPath(element: HTMLElement, path: string): void {
  const parts = path.split(/(?<=[/\\])/)
  element.replaceChildren(...parts.flatMap((part) => [part, document.createElement('wbr')]))
}

export class RecordingList {
  readonly #options: ListOptions
  readonly #list = getElement('recording-list')
  readonly #details = getElement('details')
  readonly #ownRate = getElement<HTMLInputElement>('details-sampling-rate')
  readonly #channelMenus = {
    eeg: getElement<HTMLSelectElement>('details-eeg'),
    emg: getElement<HTMLSelectElement>('details-emg'),
  }
  readonly #labelsInput = getElement<HTMLInputElement>('choose-labels')
  #rows: Row[] = []
  #selected: Row | null = null
  #items = new Map<Row, HTMLElement>()
  /** short names that are different for each recording */
  #names = new Map<Row, string>()
  readonly #statuses = new WeakMap<Row, RowStatus>()
  #nItems = 0
  /** What was in each label file, or null while it's being read. See getFileKey() for the keys. */
  readonly #labelContents = new Map<string | AppFile, LabelContents | { error: string } | null>()

  constructor(options: ListOptions) {
    this.#options = options
    this.#connectList()
    this.#connectDetails()
  }

  #connectList(): void {
    const { backend, samplingRate, onOpen } = this.#options
    const findRow = (event: Event) => {
      const item = (event.target as Element).closest('li')
      return this.#rows.find((row) => this.#items.get(row) === item)
    }
    this.#list.addEventListener('click', (event) => {
      const row = findRow(event)
      if (row) this.#select(row)
    })
    this.#list.addEventListener('keydown', (event) => this.#onKeyDown(event))
    if (isLocal()) {
      this.#list.addEventListener('dblclick', (event) => {
        const row = findRow(event)
        if (row) onOpen(row)
      })
    }
    this.#connectInput('add-recordings', () => {
      const files = backend.getFiles(getElement<HTMLInputElement>('add-recordings'))
      return () => this.addFiles(files)
    })
    this.#connectInput('open-list', () => {
      const file = backend.getFile(getElement<HTMLInputElement>('open-list')) as LocalFile
      return () => this.#openList(file)
    })
    this.#connectButton('save-list', () => this.#saveList())
    this.#connectButton('remove-recording', () => this.#removeSelected())
    this.#connectButton('clear-recordings', () => this.#setRows([]))
    samplingRate.addEventListener('input', () => {
      if (this.#selected?.samplingRate === null) this.#ownRate.value = samplingRate.value
    })
  }

  #connectDetails(): void {
    const { backend, samplingRate, onOpen, onChange } = this.#options
    // these fields also cause events for the whole form, so there's no need to call onChange()
    this.#ownRate.addEventListener('input', () => {
      this.#selected!.samplingRate = this.#ownRate.valueAsNumber
    })
    // wait until the user leaves the field, in case they're about to enter something else
    this.#ownRate.addEventListener('change', () => {
      if (this.#ownRate.value !== '' && this.#ownRate.value !== samplingRate.value) return
      this.#selected!.samplingRate = null
      this.#ownRate.value = samplingRate.value
      onChange()
    })
    for (const signal of SIGNALS) {
      const menu = this.#channelMenus[signal]
      menu.addEventListener('input', () => {
        this.#selected!.channels![signal] = menu.value === '' ? null : Number(menu.value)
      })
    }

    this.#connectInput('choose-labels', () => {
      const row = this.#selected!
      const file = backend.getFile(this.#labelsInput)!
      return async () => this.#setLabels(row, file)
    })
    this.#connectButton('create-labels', () => this.#chooseNewLabels(this.#selected!))
    this.#connectButton('clear-labels', () => this.#setLabels(this.#selected!, null))
    this.#connectInput('choose-calibration', () => {
      const row = this.#selected!
      const file = backend.getFile(getElement<HTMLInputElement>('choose-calibration'))!
      return () => this.#chooseCalibration(row, file)
    })
    getElement('create-calibration').addEventListener('click', () =>
      this.#options.onCreateCalibration(this.#selected!),
    )
    this.#connectButton('clear-calibration', () => this.setCalibration(this.#selected!, null))
    getElement('open-recording').addEventListener('click', () => onOpen(this.#selected!))
  }

  /** Do something, and show the error if it fails. */
  #run(action: () => Promise<void> | void): void {
    Promise.resolve()
      .then(action)
      .catch((error) => this.#options.log('error', getMessage(error)))
  }

  #connectButton(id: string, action: () => Promise<void> | void): void {
    getElement(id).addEventListener('click', () => this.#run(action))
  }

  /** @param getAction gets the files that were chosen, and returns what to do with them */
  #connectInput(id: string, getAction: () => () => Promise<void>): void {
    const input = getElement<HTMLInputElement>(id)
    input.addEventListener('change', () => {
      if (!input.files?.length) return
      const action = getAction()
      // allow the same files to be chosen again
      input.value = ''
      this.#run(action)
    })
  }

  #onKeyDown(event: KeyboardEvent): void {
    const { key } = event
    const row = this.#selected
    if (!row) return
    const position = getNextPosition(key, this.#rows.indexOf(row), this.#rows.length)
    if (position !== null) this.#select(this.#rows[position])
    else if (key === 'Enter' && isLocal()) this.#options.onOpen(row)
    else return
    event.preventDefault()
  }

  get rows(): readonly Row[] {
    return this.#rows
  }

  /** Get a short name for a recording that's different from the others. */
  getName(row: Row): string {
    return this.#names.get(row) ?? row.recording.file.name
  }

  /** Get the sampling rate of a recording. This is NaN if it's unknown, or in an EDF file. */
  getSamplingRate({ recording, samplingRate }: Row): number {
    if (recording.edf) return Number.NaN
    return samplingRate ?? this.#options.samplingRate.valueAsNumber
  }

  /** Get the channels to use, if it's an EDF file. Check for problems before using them. */
  getChannels({ channels }: Row): ChannelChoice | null {
    return channels as ChannelChoice | null
  }

  /** Describe a problem with a recording that has nothing to do with its other files. */
  getProblem(row: Row): RowStatus | null {
    const { recording, channels } = row
    const describe = (summary: string, text: string) => ({ usable: false, summary, text })
    if (recording.problem) return describe('Problem', recording.problem)
    if (channels) {
      const isComplete = SIGNALS.every((signal) => channels[signal] !== null)
      return isComplete ? null : describe('Needs channels', 'Choose the EEG and EMG channels')
    }
    if (this.getSamplingRate(row) > 0) return null
    return describe('Needs sampling rate', 'Enter the sampling rate')
  }

  /**
   * Add recordings, and select the first one.
   *
   * @param areDropped if so, label files and calibration files can be included. They're used for
   * the recording that was dropped with them, or the one that's selected.
   */
  async addFiles(files: AppFile[], areDropped = false): Promise<void> {
    const { backend, log } = this.#options
    getElement('recordings-count').textContent = 'Looking for recordings…'
    const contents = await backend.identifyFiles(files).finally(() => this.#showCount())
    const recordings: Recording[] = []
    const others: AppFile[] = []
    files.forEach((file, i) => {
      const summary = contents[i]
      if (summary !== null && typeof summary === 'object') recordings.push({ file, ...summary })
      else others.push(file)
    })
    recordings.sort((a, b) =>
      describeLocation(a.file).localeCompare(describeLocation(b.file), 'en', { numeric: true }),
    )
    const rows = [...this.#rows]
    const added = recordings.map((recording) => {
      const known = rows.find((row) => isSameFile(row.recording.file, recording.file))
      // it might have changed, but keep what the user chose for it
      if (known && Boolean(known.recording.edf) === Boolean(recording.edf)) {
        known.recording = recording
        return known
      }
      const row = this.#createRow(recording)
      if (known) rows[rows.indexOf(known)] = row
      else rows.push(row)
      return row
    })
    const nAdded = rows.length - this.#rows.length
    if (added.length > 0) {
      this.#setRows(rows, added[0])
      const nKnown = added.length - nAdded
      const texts = [
        ...(nAdded > 0 ? [`Added ${formatCount(nAdded, 'recording')}.`] : []),
        ...(nKnown > 0
          ? [
              `${formatCount(nKnown, 'recording')} ${nKnown === 1 ? 'was' : 'were'} already in the list.`,
            ]
          : []),
      ]
      log('info', texts.join(' '))
      this.#logProblems(added)
    }

    const find = (kind: 'labels' | 'calibration') =>
      others.filter((file) => contents[files.indexOf(file)] === kind)
    const [labels, calibration] = [find('labels'), find('calibration')]
    const nKnown = areDropped ? labels.length + calibration.length : 0
    if (nKnown < others.length) {
      const known = areDropped ? [...labels, ...calibration] : []
      const names = others.filter((file) => !known.includes(file)).map(({ name }) => name)
      log(
        'warning',
        `Not a recording: ${names.join(', ')}. Recordings need “eeg” and “emg” columns. Add a ` +
          'recording first, and then choose the files that go with it.',
      )
      return
    }
    if (nKnown === 0) return
    const row = this.#selected
    if (!row) {
      log('warning', 'Add a recording first, and then choose the files that go with it.')
    } else if (recordings.length > 1 || labels.length > 1 || calibration.length > 1) {
      log(
        'warning',
        'It isn’t clear which files go together. Drop one label file or calibration file at a ' +
          'time, after selecting its recording.',
      )
    } else {
      if (labels.length > 0) this.#setLabels(row, labels[0])
      if (calibration.length > 0) this.setCalibration(row, calibration[0])
    }
  }

  /** Explain why recordings can't be used, for the ones that we already know about. */
  #logProblems(rows: Row[]): void {
    for (const row of rows) {
      if (row.recording.problem) this.#options.log('error', row.recording.problem, row)
    }
  }

  /** @param savedNames names of the channels, if they're from a list */
  #createRow(recording: Recording, savedNames: ChannelNames | null = null): Row {
    let channels: Row['channels'] = null
    if (recording.edf && savedNames) {
      const find = (name: string) => findChannel(recording.edf!.channels, name)
      channels = { eeg: find(savedNames.eeg), emg: find(savedNames.emg) }
    } else if (recording.edf) {
      const names = loadChannelNames()
      const guess = (signal: keyof ChannelChoice) => {
        const index = guessChannel(recording.edf!.channels, signal, names[signal])
        return index === -1 ? null : index
      }
      channels = { eeg: guess('eeg'), emg: guess('emg') }
    }
    return { recording, labels: null, calibration: null, samplingRate: null, channels }
  }

  #removeSelected(): void {
    const position = this.#rows.indexOf(this.#selected!)
    const rows = this.#rows.filter((row) => row !== this.#selected)
    this.#setRows(rows, rows[Math.min(position, rows.length - 1)])
  }

  /** Replace the list, and display it. */
  #setRows(rows: Row[], selected: Row | null = rows[0] ?? null): void {
    this.#rows = rows
    const names = describeNames(rows.map(({ recording }) => recording.file))
    this.#names = new Map(rows.map((row, i) => [row, names[i]]))
    this.#items = new Map(rows.map((row) => [row, this.#createItem(row)]))
    this.#list.replaceChildren(...this.#items.values())
    const isEmpty = rows.length === 0
    this.#list.hidden = isEmpty
    this.#details.hidden = isEmpty
    getElement('recordings-empty').hidden = !isEmpty
    this.#showCount()
    for (const id of ['remove-recording', 'clear-recordings', 'save-list']) {
      getElement<HTMLButtonElement>(id).disabled = isEmpty
    }
    this.#select(selected)
    this.#options.onChange()
  }

  #showCount(): void {
    const count = this.#rows.length
    getElement('recordings-count').textContent = count === 0 ? '' : `(${count})`
  }

  #createItem(row: Row): HTMLElement {
    const item = document.createElement('li')
    item.id = `recording-item-${this.#nItems++}`
    item.role = 'option'
    item.title = describeLocation(row.recording.file)
    const name = document.createElement('span')
    showPath(name, this.getName(row))
    item.append(name, document.createElement('small'))
    return item
  }

  #select(row: Row | null): void {
    this.#selected = row
    for (const [other, item] of this.#items) {
      item.setAttribute('aria-selected', String(other === row))
    }
    if (!row) {
      this.#list.removeAttribute('aria-activedescendant')
      return
    }
    const item = this.#items.get(row)!
    this.#list.setAttribute('aria-activedescendant', item.id)
    // scrollIntoView() could also move the page
    const { offsetTop: top, offsetHeight: height } = item
    const { scrollTop, clientHeight } = this.#list
    if (top < scrollTop) this.#list.scrollTop = top
    else if (top + height > scrollTop + clientHeight) {
      this.#list.scrollTop = top + height - clientHeight
    }
    this.#showDetails(row)
  }

  /** Select a recording, and move the focus to the list. */
  focusOn(row: Row): void {
    this.#select(row)
    this.#list.focus()
  }

  /** Show everything about the selected recording, except for its status. */
  #showDetails(row: Row): void {
    const { recording, labels, calibration, samplingRate, channels } = row
    const { file, edf } = recording
    getElement('details-name').textContent = file.name
    showPath(getElement('details-location'), 'location' in file ? file.location : '')
    this.#ownRate.closest('label')!.hidden = edf !== null
    this.#ownRate.value =
      samplingRate === null ? this.#options.samplingRate.value : String(samplingRate || '')
    getElement('details-channels').hidden = edf === null
    for (const signal of SIGNALS) {
      const options = (edf?.channels ?? []).map(
        (channel, i) => new Option(describeChannel(channel), `${i}`),
      )
      this.#channelMenus[signal].replaceChildren(new Option('Choose a channel', ''), ...options)
      this.#channelMenus[signal].value = String(channels?.[signal] ?? '')
    }
    this.#showFile('labels', labels, 'will be created')
    this.#showFile('calibration', calibration, 'missing')
    // start in the same folder, since other recordings can be somewhere else
    if ('id' in file) this.#labelsInput.dataset.near = file.id
    this.#showStatus()
  }

  /** @param note what to say if it doesn't exist */
  #showFile(name: 'labels' | 'calibration', file: AppFile | null, note: string): void {
    const element = getElement(`details-${name}`)
    showPath(element, file ? describeLocation(file) : 'None')
    if (file && isMissing(file)) element.append(` (${note})`)
    element.classList.toggle('empty', !file)
    getElement(`clear-${name}`).hidden = !file
  }

  /** After a row changes, show it if it's selected. */
  #refresh(row: Row): void {
    if (row === this.#selected) this.#showDetails(row)
    this.#options.onChange()
  }

  #setLabels(row: Row, labels: AppFile | null): void {
    row.labels = labels
    // the user might have chosen it again because it changed
    if (labels) this.#labelContents.delete(getFileKey(labels))
    this.#refresh(row)
  }

  /**
   * Ask where to save something related to a recording. This doesn't create the file yet.
   *
   * @returns null if the user cancels
   */
  chooseNewFile(row: Row, kind: 'labels' | 'calibration'): Promise<LocalFile | null> {
    const { id, name } = row.recording.file as LocalFile
    return call('choose-new-file', {
      recording: id,
      suggestedName: `${name.replace(/\.[^.]*$/, '')}_${kind}.csv`,
    })
  }

  async #chooseNewLabels(row: Row): Promise<void> {
    const file = await this.chooseNewFile(row, 'labels')
    if (file) this.#setLabels(row, file)
  }

  setCalibration(row: Row, calibration: AppFile | null): void {
    row.calibration = calibration
    this.#refresh(row)
  }

  async #chooseCalibration(row: Row, file: AppFile): Promise<void> {
    const [contents] = await this.#options.backend.identifyFiles([file])
    if (contents !== 'calibration') {
      this.#options.log(
        'error',
        `${file.name} isn’t a calibration file. To create one from this recording’s labels, click ` +
          '“New file”.',
        row,
      )
      return
    }
    this.setCalibration(row, file)
  }

  /** Replace the recordings with the ones in a list, which could be from an older version. */
  async #openList(file: LocalFile): Promise<void> {
    const { recordings, nEmpty } = await call<OpenedList>('open-recording-list', { id: file.id })
    const files = recordings.map(({ recording }) => recording)
    const found = files.filter((recording) => !isMissing(recording))
    const contents = await this.#options.backend.identifyFiles(found)
    const describe = (recording: LocalFile): Recording => {
      const summary = contents[found.indexOf(recording)]
      if (summary && typeof summary === 'object') return { file: recording, ...summary }
      const problem = isMissing(recording)
        ? 'This recording couldn’t be found'
        : 'This file isn’t a recording'
      return { file: recording, edf: null, nSamples: null, problem }
    }
    const rows = recordings.map(({ recording, labels, calibration, samplingRate, channels }) => ({
      ...this.#createRow(describe(recording), channels),
      labels,
      calibration,
      samplingRate: samplingRate > 0 ? samplingRate : null,
    }))
    const { samplingRate: defaultRate } = this.#options
    const first = rows.find(({ recording, samplingRate }) => !recording.edf && samplingRate)
    if (first) defaultRate.value = String(first.samplingRate)
    for (const row of rows) {
      if (row.samplingRate === defaultRate.valueAsNumber) row.samplingRate = null
    }
    this.#labelContents.clear()
    this.#setRows(rows)
    const { log } = this.#options
    log('info', `Opened ${file.name}, which has ${formatCount(rows.length, 'recording')}.`)
    this.#logProblems(rows)
    if (nEmpty > 0) {
      const count = formatCount(nEmpty, 'recording')
      log(
        'warning',
        `${count} in the list didn’t have a file, and ${nEmpty === 1 ? 'was' : 'were'} left out.`,
      )
    }
  }

  async #saveList(): Promise<void> {
    const getId = (file: AppFile | null) => file && (file as LocalFile).id
    const name = await call<string | null>('save-recording-list', {
      suggestedName: LIST_NAME,
      recordings: this.#rows.map((row) => ({
        recording: getId(row.recording.file),
        labels: getId(row.labels),
        calibration: getId(row.calibration),
        // this is converted to null if it's empty, or if it's an EDF file
        samplingRate: this.getSamplingRate(row),
        channels: this.#getChannelNames(row),
      })),
    })
    if (name !== null) this.#options.log('info', `Saved the list to ${name}`)
  }

  /** Get the names of an EDF file's channels. They're empty if the user hasn't chosen them. */
  #getChannelNames({ recording, channels }: Row): ChannelNames | null {
    if (!recording.edf || !channels) return null
    const getName = (index: number | null) =>
      index === null ? '' : recording.edf!.channels[index].label
    return { eeg: getName(channels.eeg), emg: getName(channels.emg) }
  }

  /** Use the channels from the first of these EDF files next time, if there is one. */
  rememberChannels(rows: Row[]): void {
    const row = rows.find(({ channels }) => channels)
    const names = row && this.#getChannelNames(row)
    if (names) storeChannelNames(names)
  }

  /** Get what's in a label file, or null if it isn't available yet. */
  getLabelContents(file: AppFile): LabelContents | { error: string } | null {
    const key = getFileKey(file)
    const contents = this.#labelContents.get(key)
    if (contents !== undefined) return contents
    this.#labelContents.set(key, null)
    this.#options.backend
      .readLabels(file)
      .catch((error) => ({ error: `Label file: ${getMessage(error)}` }))
      .then((result) => {
        // it might have been replaced in the meantime
        if (this.#labelContents.get(key) !== null) return
        this.#labelContents.set(key, result)
        this.#options.onChange()
      })
    return null
  }

  /** @param contents what's in a label file now, or null to read it again */
  updateLabelContents(file: AppFile, contents: LabelContents | null): void {
    const key = getFileKey(file)
    if (contents) this.#labelContents.set(key, contents)
    else this.#labelContents.delete(key)
    // it might be a new file
    if (this.#selected) this.#showDetails(this.#selected)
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
      this.#statuses.set(row, status)
      const isProblem = status.isProblem ?? status.usable === false
      const label = this.#items.get(row)!.querySelector('small')!
      setText(label, isProblem ? `⚠ ${status.summary}` : status.summary)
      label.classList.toggle('problem', isProblem)
    }
    this.#showStatus()
    return { usable, isReady }
  }

  #showStatus(): void {
    const status = this.#selected && this.#statuses.get(this.#selected)
    const element = getElement('details-status')
    const isProblem = status ? (status.isProblem ?? status.usable === false) : false
    const text = status?.text ?? ''
    setText(element, text)
    element.hidden = text === ''
    element.classList.toggle('notice', isProblem)
  }

  getState(): ListState {
    return { rows: this.#rows, selected: this.#rows.indexOf(this.#selected!) }
  }

  /** @param state from getState(), possibly after it was converted to JSON */
  restoreState({ rows, selected }: ListState): void {
    this.#setRows(rows, rows[selected])
  }
}

/** Check whether another recording has the same label file. */
export const hasSameLabels = (row: Row, rows: readonly Row[]) =>
  rows.some((other) => other !== row && isSameLocation(other.labels, row.labels))
