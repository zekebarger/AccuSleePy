import {
  type AppFile,
  type AppOpenRequest,
  type Backend,
  type ChannelInfo,
  getOpenConfig,
  type ScoringTaskName,
  type ScoringTaskRunner,
} from '../backend'
import { BLOCK_SIZE } from '../signal'
import type { PreparedRecording, Stage, Tasks } from '../worker/protocol'
import { receiveOutput, receiveRecording } from './messages'
import { getLocalFile } from './page'
import { call, type LocalFile, post } from './server'

/** Convert the input of a task to JSON. Files are described by their IDs. */
export const formatInput = (input: unknown): string =>
  JSON.stringify(input, (_, value) =>
    // otherwise, these would become objects
    ArrayBuffer.isView(value) ? Array.from(value as Float64Array) : value,
  )

const scoring: ScoringTaskRunner = {
  async run<Name extends ScoringTaskName>(
    name: Name,
    input: Tasks<AppFile>[Name]['input'],
    onProgress: (fraction: number) => void = () => {},
  ) {
    const response = await post(`task/${name}`, formatInput(input))
    return receiveOutput<Tasks[Name]['output']>(response.body!, onProgress)
  },
}

/** Uses Python on this computer, when the page is in the native window */
export class LocalBackend implements Backend {
  readonly scoring = scoring
  readonly training = null
  readonly loadTime = 0

  getFile(input: HTMLInputElement): LocalFile | undefined {
    return getLocalFile(input)
  }

  readChannels(file: LocalFile): Promise<ChannelInfo[] | null> {
    return call('channels', { id: file.id })
  }

  getSample(): Promise<{ recording: LocalFile; labels: LocalFile }> {
    return call('sample')
  }

  getIncludedModel(epochLength: number): Promise<LocalFile> {
    return call('included-model', { epochLength })
  }

  async open(
    request: AppOpenRequest,
    onProgress: (stage: Stage, fraction: number) => void,
  ): Promise<PreparedRecording> {
    const { recording, labels, samplingRate, channels, epochLength, config } = request
    const body = {
      recording: (recording as LocalFile).id,
      labels: (labels as LocalFile | null)?.id ?? null,
      // this isn't a number if the field is empty, which is fine for EDF files
      samplingRate: Number.isFinite(samplingRate) ? samplingRate : 0,
      channels,
      epochLength,
      config: getOpenConfig(config),
      blockSize: BLOCK_SIZE,
    }
    const response = await post('open', JSON.stringify(body))
    return receiveRecording(response.body!, onProgress)
  }
}
