import { type AppOpenRequest, type Backend, type ChannelInfo, getOpenConfig } from '../backend'
import { BLOCK_SIZE } from '../signal'
import type { PreparedRecording, Stage } from '../worker/protocol'
import { receiveRecording } from './messages'
import { getLocalFile } from './page'
import { call, type LocalFile, post } from './server'

/** Uses Python on this computer, when the page is in the native window */
export class LocalBackend implements Backend {
  readonly tasks = null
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
