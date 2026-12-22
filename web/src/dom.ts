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
