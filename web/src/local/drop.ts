// Lets the user open files by dropping them on the native window
import { getElement } from '../dom'
import { selectFiles } from './page'
import type { LocalFile } from './server'

/** Files that were dropped on the window. Python sends this, since it knows where they are. */
export interface DroppedFiles {
  /** these don't include anything in folders */
  files: LocalFile[]
  hasFolder: boolean
  /** number of files that Python couldn't find */
  nMissing: number
}

/** Forms that accept files */
const DESTINATIONS = ['workspace-form', 'automatic'] as const
type Destination = (typeof DESTINATIONS)[number]

/** Uses recordings, and the label file or calibration file that goes with one of them */
type AddFiles = (files: LocalFile[]) => Promise<void>

/** Find out which form would get files if they were dropped now, if there is one. */
function getDestination(): Destination | null {
  const dialog = document.querySelector('dialog[open]')
  const destination = DESTINATIONS.find((id) => {
    const element = getElement(id)
    return dialog ? dialog === element : element.offsetParent !== null
  })
  // forms are disabled while they're busy
  if (!destination || getElement(destination).querySelector('fieldset')!.disabled) return null
  return destination
}

const select = (id: string, files: LocalFile[]) =>
  selectFiles(getElement<HTMLInputElement>(id), files)

/** Choose a model, a calibration file, or both. */
function selectForScoring(files: LocalFile[]): void {
  const find = (extension: string) =>
    files.filter(({ name }) => name.toLowerCase().endsWith(extension))
  const models = find('.pth')
  const calibration = find('.csv')
  const nUsed = models.length + calibration.length
  if (nUsed < files.length || models.length > 1 || calibration.length > 1) {
    throw new Error('Drop a model (.pth), a calibration file (.csv), or one of each here.')
  }
  if (calibration.length > 0) select('calibration-file', calibration)
  if (models.length > 0) select('model-file', models)
}

/** Open a list of recordings, or add recordings and choose a model. */
async function selectForWorkspace(files: LocalFile[], addFiles: AddFiles): Promise<void> {
  const find = (extension: string) =>
    files.filter(({ name }) => name.toLowerCase().endsWith(extension))
  const lists = find('.json')
  const models = find('.pth')
  if (lists.length > 0 && files.length > 1) {
    throw new Error('Drop a list of recordings by itself, since it replaces the current one.')
  }
  if (models.length > 1) throw new Error('Only one model can be used at a time.')
  if (lists.length > 0) {
    select('open-list', lists)
    return
  }
  if (models.length > 0) select('batch-model-file', models)
  const others = files.filter((file) => !models.includes(file))
  if (others.length > 0) await addFiles(others)
}

async function receive(
  destination: Destination,
  { files, hasFolder, nMissing }: DroppedFiles,
  addFiles: AddFiles,
): Promise<void> {
  if (nMissing > 0) {
    throw new Error(
      "Some of those files couldn't be found. Use the buttons to choose them instead.",
    )
  }
  if (hasFolder) throw new Error('Folders can’t be used. Drop the files inside of it instead.')
  if (destination === 'automatic') selectForScoring(files)
  else await selectForWorkspace(files, addFiles)
}

/**
 * Accept files that are dropped anywhere on the window.
 *
 * @param onError shows an error that isn't about the dialog for automatic scoring
 */
export function connectDrops(addFiles: AddFiles, onError: (error: unknown) => void): void {
  const highlight = (id: Destination | null) => {
    for (const other of DESTINATIONS) {
      getElement(other).toggleAttribute('data-dropping', other === id)
    }
  }
  // without these, the files would replace the page
  window.addEventListener('dragover', (event) => {
    event.preventDefault()
    const hasFiles = event.dataTransfer?.types.includes('Files')
    const destination = hasFiles ? getDestination() : null
    if (event.dataTransfer) event.dataTransfer.dropEffect = destination ? 'copy' : 'none'
    highlight(destination)
  })
  window.addEventListener('drop', (event) => {
    event.preventDefault()
    highlight(null)
  })
  window.addEventListener('dragleave', (event) => {
    // otherwise, it only moved to another element
    if (event.relatedTarget === null) highlight(null)
  })
  // The page can't find out where files are, so Python responds to the drop event too, and then
  // sends this one. See _on_drop() in accusleepy/window/app.py.
  window.addEventListener('files-dropped', (event) => {
    const destination = getDestination()
    if (!destination) return
    const errorText = getElement('automatic-error')
    errorText.hidden = true
    receive(destination, (event as CustomEvent<DroppedFiles>).detail, addFiles).catch((error) => {
      if (destination !== 'automatic') {
        onError(error)
        return
      }
      errorText.textContent = error instanceof Error ? error.message : String(error)
      errorText.hidden = false
    })
  })
}
