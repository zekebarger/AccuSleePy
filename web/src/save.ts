import { chooseLocalSaveLocation, isLocal, type LocalFile } from './local/server'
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

/** A file that we can save to. It can be replaced repeatedly. */
export interface SaveLocation {
  name: string
  /** only in the native window */
  file?: LocalFile
  write(contents: Blob | string): Promise<void>
}

/** Check whether we can change files, instead of downloading a new copy each time. */
export function canOverwriteFiles(): boolean {
  return isLocal() || typeof window.showSaveFilePicker === 'function'
}

/** Ask where to save labels. This returns null if the user cancels. */
async function chooseLabelLocation(suggestedName: string): Promise<SaveLocation | null> {
  // some native windows have the browser's version too, but it doesn't work there
  if (isLocal()) return chooseLocalSaveLocation(suggestedName)
  try {
    const handle = await window.showSaveFilePicker!({
      suggestedName,
      types: [{ description: 'Label file', accept: { 'text/csv': ['.csv'] } }],
    })
    return { name: handle.name, write: (contents) => overwrite(handle, contents) }
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') return null
    throw error
  }
}

/**
 * Saves labels to a file.
 *
 * If the browser allows it, the user chooses a file the first time, and it's
 * updated after that. The native window can update the file that the labels came from. Otherwise, a new copy is downloaded every time, and there's
 * no way to know whether the user canceled the download.
 */
export class LabelSaver {
  readonly #suggestedName: string
  #location: SaveLocation | null
  readonly #onSaved: (location: SaveLocation) => void

  /**
   * @param location the file to update, if we know which one already
   * @param onSaved called each time, unless we can only download files
   */
  constructor(
    suggestedName: string,
    location: SaveLocation | null = null,
    onSaved: (location: SaveLocation) => void = () => {},
  ) {
    this.#suggestedName = suggestedName
    this.#location = location
    this.#onSaved = onSaved
  }

  /** Name of the file that's updated by saving, or null if there isn't one */
  get filename(): string | null {
    return this.#location?.name ?? null
  }

  /** @returns a description of what happened, or null if the user canceled */
  async save(labels: Int8Array, confidence: Float64Array | null): Promise<string | null> {
    const contents = formatLabels(labels, confidence)
    if (!canOverwriteFiles()) {
      await download(contents, this.#suggestedName, 'text/csv')
      return 'Exported a new copy'
    }
    this.#location ??= await chooseLabelLocation(this.#suggestedName)
    if (!this.#location) return null
    try {
      await this.#location.write(contents)
    } catch (error) {
      // the file might be gone, so let the user choose another one next time
      this.#location = null
      throw error
    }
    this.#onSaved(this.#location)
    return `Saved to ${this.#location.name}`
  }
}

async function overwrite(handle: FileSystemFileHandle, contents: Blob | string): Promise<void> {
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

/**
 * Save a new file. The native window can't download files, so it asks where to put them.
 *
 * @returns the file's name and location (if we know it), or null if the user canceled. Browsers
 * don't tell us about that.
 */
export async function download(
  contents: BlobPart,
  filename: string,
  type: string,
): Promise<{ name: string; file?: LocalFile } | null> {
  if (isLocal()) {
    const location = await chooseLocalSaveLocation(filename)
    await location?.write(new Blob([contents], { type }))
    return location
  }
  const url = URL.createObjectURL(new Blob([contents], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  // some browsers need the URL to exist for a while after the click
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
  return { name: filename }
}
