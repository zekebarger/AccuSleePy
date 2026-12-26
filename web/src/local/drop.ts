// Lets the user open files by dropping them on the native window
import type { FileContents } from '../backend'
import { getElement } from '../dom'
import { describeUnrecognized } from '../matching'
import { selectFiles } from './page'
import { call, type LocalFile } from './server'

/** Files that were dropped on the window. Python sends this, since it knows where they are. */
export interface DroppedFiles {
  /** these include everything useful in folders */
  files: LocalFile[]
  hasFolder: boolean
  /** number of files that Python couldn't find */
  nMissing: number
}

/** Forms that accept files, and where each one shows errors */
const ERRORS = {
  open: 'error',
  'training-form': 'training-error',
  'batch-form': 'batch-error',
  automatic: 'automatic-error',
}
type Destination = keyof typeof ERRORS

/** Find out which form would get files if they were dropped now, if there is one. */
function getDestination(): Destination | null {
  const dialog = document.querySelector('dialog[open]')
  const destination = (Object.keys(ERRORS) as Destination[]).find((id) => {
    const element = getElement(id)
    return dialog ? dialog === element : element.offsetParent !== null
  })
  // forms are disabled while they're busy
  if (!destination || getElement(destination).querySelector('fieldset')!.disabled) return null
  return destination
}

const select = (id: string, files: LocalFile[]) =>
  selectFiles(getElement<HTMLInputElement>(id), files)

/** Choose a recording, its labels, or both. */
async function selectRecording({ files, hasFolder }: DroppedFiles): Promise<void> {
  if (hasFolder) throw new Error('Drop a recording or label file here, instead of a folder.')
  const contents = await call<FileContents[]>('identify-files', { ids: files.map(({ id }) => id) })
  const unrecognized = files.filter((_, i) => [null, 'calibration'].includes(contents[i] as string))
  if (unrecognized.length > 0) throw new Error(describeUnrecognized(unrecognized))
  const labels = files.filter((_, i) => contents[i] === 'labels')
  const recordings = files.filter((file) => !labels.includes(file))
  if (recordings.length > 1 || labels.length > 1) {
    throw new Error('Only one recording and one label file can be opened at a time.')
  }
  if (recordings.length > 0) select('recording', recordings)
  if (labels.length > 0) select('labels', labels)
}

/** Choose a model, a calibration file, or both. */
function selectForScoring({ files, hasFolder }: DroppedFiles): void {
  const find = (extension: string) =>
    files.filter(({ name }) => name.toLowerCase().endsWith(extension))
  const models = find('.pth')
  const calibration = find('.csv')
  const nUsed = models.length + calibration.length
  if (hasFolder || nUsed < files.length || models.length > 1 || calibration.length > 1) {
    throw new Error('Drop a model (.pth), a calibration file (.csv), or one of each here.')
  }
  if (calibration.length > 0) select('calibration-file', calibration)
  if (models.length > 0) select('model-file', models)
}

/** Open a list of recordings, or add recordings and choose a model. */
function selectForBatch({ files, hasFolder }: DroppedFiles): void {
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
  if (others.length > 0 || hasFolder) {
    select(hasFolder ? 'batch-add-folder' : 'batch-add-files', others)
  }
}

async function receive(destination: Destination, dropped: DroppedFiles): Promise<void> {
  const { files, hasFolder, nMissing } = dropped
  if (nMissing > 0) {
    throw new Error(
      "Some of those files couldn't be found. Use the buttons to choose them instead.",
    )
  }
  if (destination === 'open') await selectRecording(dropped)
  else if (destination === 'automatic') selectForScoring(dropped)
  else if (destination === 'batch-form') selectForBatch(dropped)
  else select(hasFolder ? 'add-folder' : 'add-files', files)
}

/** Accept files that are dropped anywhere on the window. */
export function connectDrops(): void {
  const highlight = (id: Destination | null) => {
    for (const other of Object.keys(ERRORS)) {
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
    const errorText = getElement(ERRORS[destination])
    errorText.hidden = true
    receive(destination, (event as CustomEvent<DroppedFiles>).detail).catch((error) => {
      errorText.textContent = error instanceof Error ? error.message : String(error)
      errorText.hidden = false
    })
  })
}
