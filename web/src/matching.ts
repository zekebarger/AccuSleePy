// Finds recordings and label files among the ones that the user added, decides which ones go
// together, and checks everything that can be checked without reading any signals
import type { AppFile, ChosenFile, FileContents, RecordingSummary } from './backend'
import { type BrainState, MIN_EPOCHS_PER_STATE, UNDEFINED_LABEL } from './config'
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

/** Explain why files can't be used, if they aren't recordings or label files. */
export const describeUnrecognized = (files: Pick<AppFile, 'name'>[]): string =>
  `Not a recording or label file: ${files.map(({ name }) => name).join(', ')}. Recordings need ` +
  '“eeg” and “emg” columns, and label files need a “brain_state” column.'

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
  return hasColumn(columns, [LABEL_COLUMN]) ? 'labels' : null
}

export const getPath = ({ folder, file }: AddedFile) =>
  folder === '' ? file.name : `${folder}/${file.name}`

/**
 * Find the recordings and label files that the user added.
 *
 * @param files individual files, or everything in a folder
 * @param contents what each file is
 * @param batch a different value each time the user adds files
 */
export function sortFiles(files: ChosenFile[], contents: FileContents[], batch: number) {
  const recordings: AddedRecording[] = []
  const labels: AddedFile[] = []
  const unrecognized: AppFile[] = []
  files.forEach(({ file, folder }, i) => {
    // if there isn't a folder, they were chosen individually. Those are usually from one folder.
    const added: AddedFile = { file, folder, group: `${batch}/${folder}` }
    const identity = contents[i]
    if (identity === 'labels') labels.push(added)
    else if (identity) recordings.push({ ...added, ...identity })
    else unrecognized.push(file)
  })
  const compare = (a: AddedFile, b: AddedFile) =>
    getPath(a).localeCompare(getPath(b), 'en', { numeric: true })
  return { recordings: recordings.sort(compare), labels: labels.sort(compare), unrecognized }
}

const getLabelName = ({ file }: AddedFile) => `${file.name.replace(/\.[^.]*$/, '')}_labels.csv`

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
  const name = getLabelName(recording)
  const nearby = labels.filter(({ group }) => group === recording.group)
  const named = nearby.find(({ file }) => file.name === name)
  if (named) return named
  const nRecordings = recordings.filter(({ group }) => group === recording.group).length
  if (nRecordings === 1 && nearby.length === 1) return nearby[0]
  // labels can be added after the recording, but then we can't tell if they're in the same folder
  if (recording.folder !== '') return null
  const isUnique =
    recordings.filter((r) => r.folder === '' && getLabelName(r) === name).length === 1
  const candidates = labels.filter(({ folder, file }) => folder === '' && file.name === name)
  return isUnique && candidates.length === 1 ? candidates[0] : null
}

/** Check whether two files are the same one, added twice. */
export const isSameFile = (a: AddedFile, b: AddedFile) =>
  getPath(a) === getPath(b) &&
  a.file.size === b.file.size &&
  a.file.lastModified === b.file.lastModified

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
 * Describe a problem that prevents labels from being used for training, if there is one.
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
  const rare = countLabels(labels, brainStates).filter(({ count }) => count < MIN_EPOCHS_PER_STATE)
  if (rare.length === 0) return null
  const counts = rare.map(({ name, count }) => `${count} of ${name}`)
  return `At least ${MIN_EPOCHS_PER_STATE} epochs of each brain state are needed, but there are only ${counts.join(' and ')}.`
}
