import {
  type AppFile,
  type AppOpenRequest,
  type AppTaskRunner,
  type Backend,
  type ChannelInfo,
  type ChosenFile,
  type FileContents,
  getOpenConfig,
} from '../backend'
import { identifyFile } from '../matching'
import { getIncludedModelPath } from '../model'
import { isEdf, readEdfHeader } from '../readers/edf'
import { readLabels } from '../readers/labels'
import { TaskRunner } from './client'
import type {
  OpenRequest,
  PreparedRecording,
  Stage,
  WorkerMessage,
  WorkerRequest,
} from './protocol'

/** Files in public/sample. See web/README.md for how they were made. */
const SAMPLE_RECORDING = 'sample.parquet'
const SAMPLE_LABELS = 'sample_labels.csv'

async function fetchSampleFile(name: string): Promise<File> {
  const response = await fetch(new URL(`sample/${name}`, document.baseURI))
  if (!response.ok) throw new Error(`HTTP status ${response.status}`)
  // use the same date every time, so that unsaved labels can be restored
  return new File([await response.blob()], name, { lastModified: 0 })
}

/** Uses Pyodide in a web worker, so nothing has to be installed */
export class WorkerBackend implements Backend {
  readonly #worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  // files and processed recordings are always in the page here
  readonly tasks = new TaskRunner(this.#worker) as AppTaskRunner
  loadTime = 0
  /** what to do with messages about the recording that's being opened */
  #opening: {
    resolve: (recording: PreparedRecording) => void
    reject: (error: Error) => void
    onProgress: (stage: Stage, fraction: number) => void
  } | null = null

  /** @param onFailure called if the worker has a problem that isn't related to a request */
  constructor(onFailure: (message: string) => void) {
    this.#worker.addEventListener('message', ({ data }: MessageEvent<WorkerMessage>) => {
      switch (data.type) {
        case 'ready':
          this.loadTime = data.milliseconds
          break
        case 'progress':
          this.#opening?.onProgress(data.stage, data.fraction)
          break
        case 'opened':
          this.#opening?.resolve(data.recording)
          break
        case 'error':
          this.#opening?.reject(new Error(data.message))
          break
      }
    })
    this.#worker.onerror = (event) =>
      onFailure(event.message || 'The background process failed to start')
    this.#send({ type: 'load', pyodideURL: new URL('pyodide/', document.baseURI).href })
  }

  #send(message: WorkerRequest): void {
    this.#worker.postMessage(message)
  }

  getFile(input: HTMLInputElement): File | undefined {
    return input.files?.[0]
  }

  getFiles(input: HTMLInputElement): ChosenFile[] {
    return [...(input.files ?? [])].map((file) => ({
      file,
      // this is empty if the user chose individual files
      folder: file.webkitRelativePath.split('/').slice(0, -1).join('/'),
    }))
  }

  identifyFiles(files: AppFile[]): Promise<FileContents[]> {
    return Promise.all(
      files.map((file) =>
        identifyFile(file as File).catch((error) => {
          console.warn(`Couldn't read ${file.name}:`, error)
          return null
        }),
      ),
    )
  }

  async readLabels(file: AppFile): Promise<Float64Array> {
    return (await readLabels(file as File)).labels
  }

  async readChannels(file: AppFile): Promise<ChannelInfo[] | null> {
    return (await isEdf(file as File)) ? (await readEdfHeader(file as File)).channels : null
  }

  async getLabelLocation(): Promise<null> {
    // files from an input can only be read
    return null
  }

  async getSample(): Promise<{ recording: File; labels: File }> {
    const [recording, labels] = await Promise.all([
      fetchSampleFile(SAMPLE_RECORDING),
      fetchSampleFile(SAMPLE_LABELS),
    ])
    return { recording, labels }
  }

  async getIncludedModel(epochLength: number): Promise<Blob> {
    try {
      const response = await fetch(new URL(getIncludedModelPath(epochLength), document.baseURI))
      if (!response.ok) throw new Error(`HTTP status ${response.status}`)
      return await response.blob()
    } catch (error) {
      throw new Error(
        "The included model couldn't be downloaded. Check your internet connection and try again.",
        { cause: error },
      )
    }
  }

  open(
    request: AppOpenRequest,
    onProgress: (stage: Stage, fraction: number) => void,
  ): Promise<PreparedRecording> {
    return new Promise((resolve, reject) => {
      this.#opening = { resolve, reject, onProgress }
      const config = getOpenConfig(request.config)
      this.#send({ type: 'open', request: { ...(request as OpenRequest), config } })
    })
  }
}
