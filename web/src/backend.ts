// Opens and processes recordings, either in the browser or in Python on the same computer
import type { Config } from './config'
import type { LocalFile } from './local/server'
import type { EdfChannel } from './readers/edf'
import type { SaveLocation } from './save'
import type {
  OpenRequest,
  PreparedRecording,
  Stage,
  TaskName,
  Tasks,
  TrainingRecording,
} from './worker/protocol'

/** A file that the user chose. In the native window, the page can't read what's in it. */
export type AppFile = File | LocalFile

export type AppOpenRequest = OpenRequest<AppFile> & { config: Config }

export type ChannelInfo = Pick<EdfChannel, 'label' | 'unit' | 'samplingRate'>

/** What's in an EDF file */
export interface EdfSummary {
  channels: ChannelInfo[]
  nRecords: number
  /** in seconds */
  recordDuration: number
}

/** What we can find out about a recording without reading its signals */
export interface RecordingSummary {
  /** null if it isn't an EDF file */
  edf: EdfSummary | null
  /** samples in each signal. null if it's an EDF file, or if we'd have to read all of it. */
  nSamples: number | null
  /** why the file can't be used, if we already know */
  problem: string | null
}

/** Information about a recording, what other kind of file it is, or null if it's something else */
export type FileContents = RecordingSummary | 'labels' | 'calibration' | null

/** One of the files that the user chose, possibly by choosing a folder */
export interface ChosenFile {
  file: AppFile
  /** path relative to the folder's parent, or '' if they chose individual files */
  folder: string
}

/** A recording that was processed for training, which Python keeps. The page only has its ID. */
export interface StoredRecording {
  id: number
  warnings: string[]
}

export type AppTrainingRecording = TrainingRecording | StoredRecording

type AppTasks = Tasks<AppFile, AppTrainingRecording>

/** Does things that can take a while. See Tasks for a list. */
export interface AppTaskRunner {
  /**
   * @param signal cancels the task. Only the ones related to training will actually stop early.
   * @throws an error with a message for the user, or the signal's reason if it was canceled
   */
  run<Name extends TaskName>(
    name: Name,
    input: AppTasks[Name]['input'],
    onProgress?: (fraction: number) => void,
    signal?: AbortSignal,
  ): Promise<AppTasks[Name]['output']>
}

export interface Backend {
  readonly tasks: AppTaskRunner
  /** how long it took to load Python, in milliseconds */
  readonly loadTime: number
  /** Get the file that's selected, if there is one. */
  getFile(input: HTMLInputElement): AppFile | undefined
  /** Get all of the files that were chosen, or everything useful in a folder. */
  getFiles(input: HTMLInputElement): ChosenFile[]
  /** Find out what files are from their contents, since names aren't reliable. */
  identifyFiles(files: AppFile[]): Promise<FileContents[]>
  /** Read brain state labels, without validating them. */
  readLabels(file: AppFile): Promise<Float64Array>
  /** List the channels in an EDF file, or return null if it's another kind of file. */
  readChannels(file: AppFile): Promise<ChannelInfo[] | null>
  /** Get a way to update a label file, or null if the user should choose where to save labels. */
  getLabelLocation(file: AppFile): Promise<SaveLocation | null>
  getSample(): Promise<{ recording: AppFile; labels: AppFile }>
  /** @param epochLength one of INCLUDED_EPOCH_LENGTHS */
  getIncludedModel(epochLength: number): Promise<AppFile | Blob>
  /** @throws an error with a message for the user */
  open(
    request: AppOpenRequest,
    onProgress: (stage: Stage, fraction: number) => void,
  ): Promise<PreparedRecording>
}

/** Only include the settings that are needed to open a recording. */
export function getOpenConfig({ brain_states, emg_filter, epochs_to_show }: Config) {
  return { brain_states, emg_filter, epochs_to_show }
}
