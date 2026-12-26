// Finds out what files are, and checks everything that can be checked without reading any signals
import type { AppFile, FileContents, RecordingSummary } from './backend'
import { type BrainState, MIN_EPOCHS_PER_STATE, UNDEFINED_LABEL } from './config'
import { MEAN_COLUMN } from './readers/calibration'
import { findColumn, readCsvHeader, SIGNAL_COLUMNS } from './readers/csv'
import { isEdf, readEdfHeader } from './readers/edf'
import { countLabels, LABEL_COLUMN } from './readers/labels'
import { isParquet, readParquetHeader } from './readers/parquet'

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
 * Find out what a file is from its contents, since names aren't reliable.
 *
 * The native window uses identify_file() in accusleepy/recording_reader.py instead.
 */
export async function identifyFile(file: File): Promise<FileContents> {
  // only files with these extensions can be recordings, and the others are CSV files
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

/** Get the full path of a file. Browsers don't tell us, so then it's only the name. */
export const describeLocation = (file: AppFile): string =>
  'location' in file ? file.location : file.name

/** Get something that's always the same for a file. Browsers can't tell if one was chosen twice. */
export const getFileKey = (file: AppFile): string | AppFile => ('id' in file ? file.id : file)

/** Check whether these are at the same location. Only the native window knows for sure. */
export const isSameLocation = (a: AppFile | null, b: AppFile | null): boolean =>
  a !== null && b !== null && getFileKey(a) === getFileKey(b)

/** Check whether two files are probably the same one, added twice. */
export const isSameFile = (a: AppFile, b: AppFile): boolean =>
  'id' in a || 'id' in b
    ? isSameLocation(a, b)
    : a.name === b.name && a.size === b.size && a.lastModified === b.lastModified

/** Check whether a file hasn't been created yet, or is gone. Only the native window knows. */
export const isMissing = (file: AppFile): boolean => 'exists' in file && file.exists === false

/**
 * Get a short name for each file that's different from the others.
 *
 * This includes the folders that are needed to tell them apart, like "Day1/recording.csv". If
 * that isn't possible, because we don't know their folders, they're numbered.
 */
export function describeNames(files: AppFile[]): string[] {
  const paths = files.map(describeLocation)
  const parts = paths.map((path) => path.split(/[/\\]/))
  const names = files.map(({ name }) => name)
  let unclear = files.map((_, i) => i)
  for (let depth = 1; unclear.length > 0; depth++) {
    const pathsByName = new Map<string, Set<string>>()
    for (const i of unclear) {
      names[i] = parts[i].slice(-depth).join('/')
      pathsByName.set(names[i], (pathsByName.get(names[i]) ?? new Set()).add(paths[i]))
    }
    unclear = unclear.filter((i) => pathsByName.get(names[i])!.size > 1 && depth < parts[i].length)
  }
  const counts = new Map<string, number>()
  return names.map((name) => {
    const count = (counts.get(name) ?? 0) + 1
    counts.set(name, count)
    return count === 1 ? name : `${name} (${count})`
  })
}

/** Get the number of epochs in a recording, or null if we'd have to read all of it. */
export function countEpochs(
  { edf, nSamples }: Pick<RecordingSummary, 'edf' | 'nSamples'>,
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
