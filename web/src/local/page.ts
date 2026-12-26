// Replaces parts of the page that don't work in the native window
import { call, type LocalFile } from './server'

/** Files that were chosen with our own dialog */
const selections = new WeakMap<HTMLInputElement, LocalFile[]>()

/**
 * Use Python's file dialog for an input, so that it knows where the files are.
 *
 * The input gets empty files with the same names, so everything else about it still works.
 */
function replaceFileDialog(input: HTMLInputElement, onError: (error: Error) => void): void {
  const choose = async () => {
    const files = input.webkitdirectory
      ? await call<LocalFile[] | null>('choose-folder')
      : await call<LocalFile[]>('choose-files', {
          extensions: input.accept.split(','),
          multiple: input.multiple,
        })
    // a folder can be empty, but otherwise, this means that the user canceled
    if (!files || (files.length === 0 && !input.webkitdirectory)) return
    selections.set(input, files)
    const transfer = new DataTransfer()
    for (const { name, lastModified } of files) {
      transfer.items.add(new File([], name, { lastModified }))
    }
    input.files = transfer.files
    input.dispatchEvent(new Event('change', { bubbles: true }))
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

/** Get the files that were chosen with an input that uses our dialog. */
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
  // style.css hides anything that isn't available here
  document.documentElement.dataset.local = ''
  for (const input of fileInputs) replaceFileDialog(input, onError)

  // otherwise, links to other sites would replace the page
  document.addEventListener('click', (event) => {
    const link = (event.target as Element).closest?.<HTMLAnchorElement>('a[href^="https:"]')
    if (!link) return
    event.preventDefault()
    call('open-link', { url: link.href }).catch(onError)
  })

  // Dropped files don't have a path, so Python couldn't read them. They'd also replace the page.
  for (const type of ['dragover', 'drop'] as const) {
    window.addEventListener(type, (event) => {
      event.preventDefault()
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'none'
    })
  }
}
