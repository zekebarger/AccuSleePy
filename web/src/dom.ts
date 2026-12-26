/** Get an element that's known to be in index.html. */
export function getElement<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T
}

/**
 * Change the text of something, if it's different.
 *
 * Clicking a button while a field is focused can update the button before the mouse is
 * released. WebKit ignores the click if the text was replaced, even with the same text. This also
 * avoids repeating it to screen readers.
 */
export function setText(element: HTMLElement, text: string): void {
  if (element.textContent !== text) element.textContent = text
}

/**
 * Decide which item of a listbox to select after a key is pressed.
 *
 * @returns its position, or null if the key does something else
 */
export function getNextPosition(key: string, position: number, length: number): number | null {
  const last = length - 1
  if (key === 'ArrowUp') return Math.max(position - 1, 0)
  if (key === 'ArrowDown') return Math.min(position + 1, last)
  if (key === 'Home') return 0
  if (key === 'End') return last
  return null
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

const getConfirmation = () => getElement<HTMLDialogElement>('confirm')

/**
 * Ask the user to choose between two options. The first one should be safe.
 *
 * @param items shown as a list below the text
 * @returns whether they chose the second option
 */
export function confirmChoice(
  title: string,
  text: string,
  options: [string, string],
  items: string[] = [],
): Promise<boolean> {
  const dialog = getConfirmation()
  dialog.querySelector('h2')!.textContent = title
  dialog.querySelector('p')!.textContent = text
  const list = dialog.querySelector('ul')!
  list.hidden = items.length === 0
  list.replaceChildren(...items.map(createListItem))
  const buttons = dialog.querySelectorAll('button')
  return new Promise((resolve) => {
    let confirmed = false
    buttons.forEach((button, i) => {
      button.textContent = options[i]
      button.onclick = () => {
        confirmed = i === 1
        dialog.close()
      }
    })
    dialog.addEventListener('close', () => resolve(confirmed), { once: true })
    dialog.showModal()
  })
}

/** Stop asking, as if the user chose the first option. */
export const closeConfirmation = (): void => getConfirmation().close()

export function createListItem(text: string): HTMLLIElement {
  const item = document.createElement('li')
  item.textContent = text
  return item
}

/**
 * Update an element that has a description of what's happening, and a progress bar.
 *
 * @param fraction null if the duration is unknown
 */
export function updateProgress(element: HTMLElement, text: string, fraction: number | null): void {
  setText(element.querySelector('span')!, text)
  const bar = element.querySelector('progress')!
  if (fraction === null) bar.removeAttribute('value')
  else bar.value = fraction
}

/** Display the name of a file. Long names are cut off, so the full name is in a tooltip. */
export function showFilename(id: string, name: string): void {
  const element = getElement(id)
  element.textContent = name
  element.title = name
}

type Field = HTMLInputElement | HTMLSelectElement
const isToggle = (field: Field) => field.type === 'checkbox' || field.type === 'radio'
const getFields = (form: HTMLFormElement) =>
  [...form.elements].filter(
    (element): element is Field =>
      (element instanceof HTMLInputElement || element instanceof HTMLSelectElement) &&
      element.type !== 'file',
  )

/** Get what the user entered in each field that has an ID, except for files. */
export function getFormValues(form: HTMLFormElement): Record<string, string | boolean> {
  const getValue = (field: Field) =>
    isToggle(field) ? (field as HTMLInputElement).checked : field.value
  return Object.fromEntries(getFields(form).map((field) => [field.id, getValue(field)]))
}

/** Fill in fields with the output of getFormValues(). This doesn't cause any events. */
export function setFormValues(
  form: HTMLFormElement,
  values: Record<string, string | boolean>,
): void {
  for (const field of getFields(form)) {
    const value = values[field.id]
    if (typeof value === 'boolean') (field as HTMLInputElement).checked = value
    else if (value !== undefined) field.value = value
  }
}
