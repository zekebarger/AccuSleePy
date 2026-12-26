// Finds recordings and label files among the ones that the user added, decides which ones go
// together, and checks everything that can be checked without reading any signals
import type { AppFile, ChosenFile, FileContents, RecordingSummary } from './backend'
import { type BrainState, MIN_EPOCHS_PER_STATE, UNDEFINED_LABEL } from './config'
import { MEAN_COLUMN } from './readers/calibration'
import { findColumn, readCsvHeader, SIGNAL_COLUMNS } from './readers/csv'
import { isEdf, readEdfHeader } from './readers/edf'
import { countLabels, LABEL_COLUMN } from './readers/labels'
import { isParquet, readParquetHeader } from './readers/parquet'

export interface AddedFile extends ChosenFile {
  /**
   * Files with the same value are in the same folder. The path isn't enough, since the user could
   * add two different folders that have the same name.
   */
  group: string
}

export interface AddedRecording extends AddedFile, RecordingSummary {}

const getMessage = (error: unknown) => (error instanceof Error ? error.message : String(error))

/** Look for columns, even if they'll cause an error later because of how they're formatted. */
function hasColumn(names: string[], columns: string[]): boolean {
  const found = names.flatMap((name) => name.toLowerCase().replaceAll('"', '').split(/[;\t]/))
  return columns.some((column) => found.includes(column))
}

/** Describe a problem with the columns in a recording, if there is one. */
function checkColumns(names: string[]): string | null {
  try {
    for (const column of SIGNAL_COLUMNS) findColumn(names, column)
    return null
  } catch (error) {
    return getMessage(error)
  }
}

/**
 * Explain why files can't be used, if they aren't recordings or label files.
 *
 * @param canCalibrate whether calibration files can be used too
 */
export const describeUnrecognized = (
  files: Pick<AppFile, 'name'>[],
  canCalibrate = false,
): string =>
  `Not a recording${canCalibrate ? ', label file, or calibration file' : ' or label file'}: ` +
  `${files.map(({ name }) => name).join(', ')}. Recordings need “eeg” and “emg” columns` +
  (canCalibrate
    ? ', label files need a “brain_state” column, and calibration files need a “mixture_mean” column.'
    : ', and label files need a “brain_state” column.')

/**
 * Find out what a file is from its contents, since names aren't reliable.
 *
 * The native window uses identify_file() in accusleepy/recording_reader.py instead.
 */
export async function identifyFile(file: File): Promise<FileContents> {
  // don't read every file in a folder
  if (!/\.(csv|parquet|edf)$/i.test(file.name)) return null
  const contents: RecordingSummary = { edf: null, nSamples: null, problem: null }
  if (await isEdf(file)) {
    try {
      return { ...contents, edf: await readEdfHeader(file) }
    } catch (error) {
      return { ...contents, problem: getMessage(error) }
    }
  }
  if (await isParquet(file)) {
    try {
      const { columns, nRows } = await readParquetHeader(file)
      if (!hasColumn(columns, SIGNAL_COLUMNS)) return null
      return { ...contents, nSamples: nRows, problem: checkColumns(columns) }
    } catch (error) {
      return { ...contents, problem: getMessage(error) }
    }
  }
  const columns = await readCsvHeader(file)
  if (hasColumn(columns, SIGNAL_COLUMNS)) return { ...contents, problem: checkColumns(columns) }
  if (hasColumn(columns, [LABEL_COLUMN])) return 'labels'
  return hasColumn(columns, [MEAN_COLUMN]) ? 'calibration' : null
}

export const getPath = ({ folder, file }: AddedFile) =>
  folder === '' ? file.name : `${folder}/${file.name}`

const getLocation = (file: AppFile) => ('location' in file ? file.location : null)

/** Get the full path of a file. Browsers don't tell us, so then it's only the part that we know. */
export const describeLocation = (added: AddedFile) => getLocation(added.file) ?? getPath(added)

/** Get the part of a path that comes before the file's name. */
const getFolder = (path: string) => path.slice(0, Math.max(path.search(/[^/\\]*$/), 0))

/** Find out which group a file belongs to, or use this one if we don't know which folder it's in. */
export function getGroup(file: AppFile, group: string): string {
  const location = getLocation(file)
  return location === null ? group : getFolder(location)
}

/**
 * Find the recordings, label files, and calibration files that the user added.
 *
 * @param files individual files, or everything in a folder
 * @param contents what each file is
 * @param batch a different value each time the user adds files
 */
export function sortFiles(files: ChosenFile[], contents: FileContents[], batch: number) {
  const recordings: AddedRecording[] = []
  const labels: AddedFile[] = []
  const calibration: AddedFile[] = []
  const unrecognized: AppFile[] = []
  files.forEach(({ file, folder }, i) => {
    // if there isn't a folder, they were chosen individually. Those are usually from one folder.
    const added = { file, folder, group: getGroup(file, `${batch}/${folder}`) }
    const identity = contents[i]
    if (identity === 'labels') labels.push(added)
    else if (identity === 'calibration') calibration.push(added)
    else if (identity) recordings.push({ ...added, ...identity })
    else unrecognized.push(file)
  })
  const compare = (a: AddedFile, b: AddedFile) =>
    getPath(a).localeCompare(getPath(b), 'en', { numeric: true })
  for (const files of [recordings, labels, calibration]) files.sort(compare)
  return { recordings, labels, calibration, unrecognized }
}

/**
 * Find a file with the name that we'd suggest for a recording, like "mouse_labels.csv".
 *
 * @param recordings all of them, including this one
 */
function matchName(
  recording: AddedFile,
  recordings: AddedFile[],
  files: AddedFile[],
  suffix: string,
): AddedFile | null {
  const getName = ({ file }: AddedFile) => `${file.name.replace(/\.[^.]*$/, '')}_${suffix}.csv`
  const name = getName(recording)
  const named = files.find(({ group, file }) => group === recording.group && file.name === name)
  if (named) return named
  // files can be added after the recording, but then we can't tell if they're in the same folder
  if (recording.folder !== '') return null
  const isUnique = recordings.filter((r) => r.folder === '' && getName(r) === name).length === 1
  const candidates = files.filter(({ folder, file }) => folder === '' && file.name === name)
  return isUnique && candidates.length === 1 ? candidates[0] : null
}

/**
 * Choose a calibration file for a recording, but only if it has the right name. Using the wrong one
 * wouldn't cause an error, but it would make the labels worse.
 */
export const matchCalibration = (
  recording: AddedFile,
  recordings: AddedFile[],
  files: AddedFile[],
) => matchName(recording, recordings, files, 'calibration')

/**
 * Choose a label file for a recording, but only if it's clear which one to use. Folders can
 * contain labels with different epoch lengths, or that were created by a model.
 *
 * @param recordings all of them, including this one
 */
export function matchLabels(
  recording: AddedFile,
  recordings: AddedFile[],
  labels: AddedFile[],
): AddedFile | null {
  const named = matchName(recording, recordings, labels, 'labels')
  if (named) return named
  const nearby = labels.filter(({ group }) => group === recording.group)
  const nRecordings = recordings.filter(({ group }) => group === recording.group).length
  return nRecordings === 1 && nearby.length === 1 ? nearby[0] : null
}

/** Check whether two files are the same one, added twice. */
export function isSameFile(a: AddedFile, b: AddedFile): boolean {
  if ('id' in a.file && 'id' in b.file) return a.file.id === b.file.id
  return (
    getPath(a) === getPath(b) &&
    a.file.size === b.file.size &&
    a.file.lastModified === b.file.lastModified
  )
}

/** Get the number of epochs in a recording, or null if we'd have to read all of it. */
export function countEpochs(
  { edf, nSamples }: Pick<AddedRecording, 'edf' | 'nSamples'>,
  samplingRate: number,
  epochLength: number,
): number | null {
  // an incomplete epoch at the end is kept if it's at least half as long as the others
  if (edf) return Math.round((edf.nRecords * edf.recordDuration) / epochLength)
  return nSamples === null ? null : Math.round(nSamples / (samplingRate * epochLength))
}

/**
 * Describe a problem that prevents labels from being used at all, if there is one.
 *
 * Python checks these again later. If the length is off by one, it can be corrected.
 *
 * @param nEpochs number of epochs in the recording, if it's known
 */
export function checkLabels(
  labels: ArrayLike<number>,
  brainStates: BrainState[],
  nEpochs: number | null,
): string | null {
  if (nEpochs !== null && Math.abs(labels.length - nEpochs) > 1) {
    return (
      `The label file has ${labels.length.toLocaleString('en')} epochs, but the recording has ` +
      `${nEpochs.toLocaleString('en')}. Check the sampling rate and epoch length.`
    )
  }
  const digits = [UNDEFINED_LABEL, ...brainStates.map(({ digit }) => digit)]
  for (let i = 0; i < labels.length; i++) {
    if (digits.includes(labels[i])) continue
    const epoch = (i + 1).toLocaleString('en')
    return Number.isNaN(labels[i])
      ? `The label for epoch ${epoch} isn't a number.`
      : `Epoch ${epoch} is labeled ${labels[i]}, which isn't one of your brain states.`
  }
  return null
}

/** Describe a problem that prevents labels from being used for training, if there is one. */
export function checkLabelsForTraining(
  labels: ArrayLike<number>,
  brainStates: BrainState[],
  nEpochs: number | null,
): string | null {
  const message = checkLabels(labels, brainStates, nEpochs)
  if (message) return message
  const rare = countLabels(labels, brainStates).filter(({ count }) => count < MIN_EPOCHS_PER_STATE)
  if (rare.length === 0) return null
  const counts = rare.map(({ name, count }) => `${count} of ${name}`)
  return `At least ${MIN_EPOCHS_PER_STATE} epochs of each brain state are needed, but there are only ${counts.join(' and ')}.`
}
