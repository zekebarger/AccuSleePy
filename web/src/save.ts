import { formatLabels } from './readers/labels'

interface SaveFilePickerOptions {
  suggestedName: string
  types: { description: string; accept: Record<string, string[]> }[]
}

declare global {
  interface Window {
    /** Not available in Firefox or Safari */
    showSaveFilePicker?(options: SaveFilePickerOptions): Promise<FileSystemFileHandle>
  }
}

/** Check whether this browser lets us change a file, instead of downloading a new copy. */
export function canOverwriteFiles(): boolean {
  return typeof window.showSaveFilePicker === 'function'
}

/**
 * Saves labels to a file.
 *
 * If the browser allows it, the user chooses a file the first time, and it's
 * updated after that. Otherwise, a new copy is downloaded every time, and there's
 * no way to know whether the user canceled the download.
 */
export class LabelSaver {
  readonly #suggestedName: string
  #handle: FileSystemFileHandle | null = null

  constructor(suggestedName: string) {
    this.#suggestedName = suggestedName
  }

  /** Name of the file that's updated by saving, or null if there isn't one */
  get filename(): string | null {
    return this.#handle?.name ?? null
  }

  /** @returns a description of what happened, or null if the user canceled */
  async save(labels: Int8Array, confidence: Float64Array | null): Promise<string | null> {
    const contents = formatLabels(labels, confidence)
    if (!window.showSaveFilePicker) {
      download(contents, this.#suggestedName, 'text/csv')
      return 'Exported a new copy'
    }
    if (!this.#handle) {
      try {
        this.#handle = await window.showSaveFilePicker({
          suggestedName: this.#suggestedName,
          types: [{ description: 'Label file', accept: { 'text/csv': ['.csv'] } }],
        })
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') return null
        throw error
      }
    }
    try {
      await overwrite(this.#handle, contents)
    } catch (error) {
      // the file might be gone, so let the user choose another one next time
      this.#handle = null
      throw error
    }
    return `Saved to ${this.#handle.name}`
  }
}

async function overwrite(handle: FileSystemFileHandle, contents: string): Promise<void> {
  const stream = await handle.createWritable()
  try {
    await stream.write(contents)
    await stream.close()
  } catch (error) {
    // discard the temporary file. This fails if the stream already closed itself.
    await stream.abort().catch(() => {})
    throw error
  }
}

export function download(contents: BlobPart, filename: string, type: string): void {
  const url = URL.createObjectURL(new Blob([contents], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  // some browsers need the URL to exist for a while after the click
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}
