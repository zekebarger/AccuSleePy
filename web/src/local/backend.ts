import {
  type AppFile,
  type AppOpenRequest,
  type AppTaskRunner,
  type Backend,
  type ChannelInfo,
  type FileContents,
  getOpenConfig,
  type LabelContents,
} from '../backend'
import type { SaveLocation } from '../save'
import { BLOCK_SIZE } from '../signal'
import type { PreparedRecording, Stage } from '../worker/protocol'
import { IncompleteResponseError, receiveOutput, receiveRecording } from './messages'
import { getLocalFiles } from './page'
import { call, getLocalLabelLocation, type LocalFile, post } from './server'

/** Convert the input of a task to JSON. Files are described by their IDs. */
export const formatInput = (input: unknown): string =>
  JSON.stringify(input, (_, value) =>
    // otherwise, these would become objects
    ArrayBuffer.isView(value) ? Array.from(value as Float64Array) : value,
  )

/** Ask Python to do something that can take a while. */
export async function runTask<Output>(
  name: string,
  input: unknown,
  onProgress: (fraction: number) => void = () => {},
  signal?: AbortSignal,
): Promise<Output> {
  try {
    // canceling this closes the connection, so Python stops when it tries to report its progress
    const response = await post(`task/${name}`, formatInput(input), signal)
    return await receiveOutput<Output>(response.body!, onProgress)
  } catch (error) {
    signal?.throwIfAborted()
    throw error
  }
}

/** Uses Python on this computer, when the page is in the native window */
export class LocalBackend implements Backend {
  readonly tasks: AppTaskRunner = { run: runTask }
  readonly loadTime = 0

  getFile(input: HTMLInputElement): LocalFile | undefined {
    return getLocalFiles(input)[0]
  }

  getFiles(input: HTMLInputElement): LocalFile[] {
    return getLocalFiles(input)
  }

  identifyFiles(files: AppFile[]): Promise<FileContents[]> {
    return call('identify-files', { ids: files.map((file) => (file as LocalFile).id) })
  }

  readLabels(file: AppFile): Promise<LabelContents> {
    return runTask('read-labels', file)
  }

  readChannels(file: LocalFile): Promise<ChannelInfo[] | null> {
    return call('channels', { id: file.id })
  }

  getLabelLocation(file: AppFile): Promise<SaveLocation | null> {
    return getLocalLabelLocation(file as LocalFile)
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
    const send = async () => {
      const response = await post('open', JSON.stringify(body))
      return receiveRecording(response.body!, onProgress)
    }
    return send().catch((error) => {
      // this is rare, and opening a recording doesn't change anything, so it's safe to try again
      if (error instanceof IncompleteResponseError) return send()
      throw error
    })
  }
}
