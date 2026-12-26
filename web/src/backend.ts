// Opens and processes recordings, either in the browser or in Python on the same computer
import type { Config } from './config'
import type { LocalFile } from './local/server'
import type { EdfChannel } from './readers/edf'
import type { TaskRunner } from './worker/client'
import type { OpenRequest, PreparedRecording, Stage, Tasks } from './worker/protocol'

/** A file that the user chose. In the native window, the page can't read what's in it. */
export type AppFile = File | LocalFile

export type AppOpenRequest = OpenRequest<AppFile> & { config: Config }

export type ChannelInfo = Pick<EdfChannel, 'label' | 'unit' | 'samplingRate'>

export type ScoringTaskName = 'open-model' | 'open-calibration' | 'create-calibration' | 'score'

/** Scores the recording that's open */
export interface ScoringTaskRunner {
  /** @throws an error with a message for the user */
  run<Name extends ScoringTaskName>(
    name: Name,
    input: Tasks<AppFile>[Name]['input'],
    onProgress?: (fraction: number) => void,
  ): Promise<Tasks[Name]['output']>
}

export interface Backend {
  readonly scoring: ScoringTaskRunner
  /** null if this isn't available yet. The native window will use Python for this too. */
  readonly training: TaskRunner | null
  /** how long it took to load Python, in milliseconds */
  readonly loadTime: number
  /** Get the file that's selected, if there is one. */
  getFile(input: HTMLInputElement): AppFile | undefined
  /** List the channels in an EDF file, or return null if it's another kind of file. */
  readChannels(file: AppFile): Promise<ChannelInfo[] | null>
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
