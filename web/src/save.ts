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

/**
 * Saves labels to a file.
 *
 * If the browser allows it, the user chooses a file the first time, and it's
 * updated after that. Otherwise, a new copy is downloaded every time.
 */
export class LabelSaver {
  readonly #suggestedName: string
  #handle: FileSystemFileHandle | null = null

  constructor(suggestedName: string) {
    this.#suggestedName = suggestedName
  }

  /** @returns a description of what happened, or null if the user canceled */
  async save(labels: Int8Array): Promise<string | null> {
    const contents = formatLabels(labels)
    if (!window.showSaveFilePicker) {
      download(contents, this.#suggestedName)
      return `Downloaded ${this.#suggestedName}`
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
    const stream = await this.#handle.createWritable()
    await stream.write(contents)
    await stream.close()
    return `Saved to ${this.#handle.name}`
  }
}

function download(contents: string, filename: string): void {
  const url = URL.createObjectURL(new Blob([contents], { type: 'text/csv' }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  // some browsers need the URL to exist for a while after the click
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}
