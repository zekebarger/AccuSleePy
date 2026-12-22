/** Get an element that's known to be in index.html. */
export function getElement<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T
}

/**
 * Open a dialog after a button is clicked.
 *
 * Closing a dialog moves the focus back to where it was. If that's a button that was
 * clicked with the mouse, the space bar would click it again instead of moving
 * between epochs. (detail is 0 if the keyboard was used)
 */
export function openDialog(dialog: HTMLDialogElement, event: MouseEvent): void {
  if (event.detail > 0) (event.currentTarget as HTMLElement).blur()
  dialog.showModal()
}

/**
 * Clear the focus after any dialog closes, if it's still inside.
 *
 * WebKit can leave the focus on the hidden button that closed the dialog. Then, the
 * space bar would click it again instead of moving between epochs.
 */
export function clearFocusWhenDialogsClose(): void {
  // This event doesn't bubble, so it has to be captured
  document.addEventListener(
    'close',
    (event) => {
      const focused = document.activeElement
      if (focused instanceof HTMLElement && (event.target as Element).contains(focused)) {
        focused.blur()
      }
    },
    true,
  )
}

/** Display the name of a file. Long names are cut off, so the full name is in a tooltip. */
export function showFilename(id: string, name: string): void {
  const element = getElement(id)
  element.textContent = name
  element.title = name
}
