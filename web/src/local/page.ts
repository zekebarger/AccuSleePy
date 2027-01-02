// Replaces parts of the page that don't work in the native window
import { call, type LocalFile } from './server'

/** Files that were chosen with our own dialog, or dropped on the window */
const selections = new WeakMap<HTMLInputElement, LocalFile[]>()

/**
 * Select files that Python can read.
 *
 * The input gets empty files with the same names, so everything else about it still works.
 */
export function selectFiles(input: HTMLInputElement, files: LocalFile[]): void {
  selections.set(input, files)
  const transfer = new DataTransfer()
  for (const { name, lastModified } of files) {
    transfer.items.add(new File([], name, { lastModified }))
  }
  input.files = transfer.files
  input.dispatchEvent(new Event('change', { bubbles: true }))
}

/** Use Python's file dialog for an input, so that it knows where the files are. */
function replaceFileDialog(input: HTMLInputElement, onError: (error: Error) => void): void {
  const choose = async () => {
    const files = await call<LocalFile[]>('choose-files', {
      extensions: input.accept.split(','),
      multiple: input.multiple,
      // the ID of a file in the folder to start in, instead of the last one that was used
      near: input.dataset.near ?? null,
    })
    // if it's empty, the user canceled
    if (files.length > 0) selectFiles(input, files)
  }
  let choosing = false
  input.addEventListener('click', (event) => {
    event.preventDefault()
    // some platforms let the user click on the page while the dialog is open
    if (choosing) return
    choosing = true
    choose()
      .catch(onError)
      .finally(() => {
        choosing = false
      })
  })
}

/** Get the files that were selected with an input that uses our dialog. */
export const getLocalFiles = (input: HTMLInputElement): LocalFile[] =>
  input.files?.length ? (selections.get(input) ?? []) : []

/**
 * Prepare the page to be used in the native window.
 *
 * @param fileInputs ones that Python needs to be able to read files from
 */
export function connectLocalPage(
  fileInputs: HTMLInputElement[],
  onError: (error: Error) => void,
): void {
  for (const input of fileInputs) replaceFileDialog(input, onError)

  // otherwise, links to other sites would replace the page
  document.addEventListener('click', (event) => {
    const link = (event.target as Element).closest?.<HTMLAnchorElement>('a[href^="https:"]')
    if (!link) return
    event.preventDefault()
    call('open-link', { url: link.href }).catch(onError)
  })
}
