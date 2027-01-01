// The box with messages about what happened. In the native window, they're kept until it closes.
import { getElement } from './dom'
import type { Row } from './recordings'

/** The oldest messages are removed after this */
const MAX_MESSAGES = 1000
const PREFIXES = { info: '', warning: 'Warning: ', error: 'Error: ' }

export type MessageKind = keyof typeof PREFIXES

/** @param row the recording that the message is about, if there is one */
export type Log = (kind: MessageKind, text: string, row?: Row | null) => void

interface Message {
  /** in milliseconds since 1970 */
  time: number
  kind: MessageKind
  text: string
  row: Row | null
}

/** A message that can be converted to JSON */
export interface StoredMessage extends Omit<Message, 'row'> {
  /** where the recording is in the list, or -1 if it isn't there */
  position: number
}

export class MessageLog {
  readonly #section = getElement('messages')
  readonly #box = getElement('message-log')
  readonly #onSelect: (row: Row) => void
  /** the button is for selecting the recording, if the message is about a problem with one */
  readonly #messages: { message: Message; element: HTMLElement; button: HTMLElement | null }[] = []
  /** whether to keep showing the newest message, instead of something that the user scrolled to */
  #isAtEnd = true

  /** @param onSelect called when the user wants to see the recording that a message is about */
  constructor(onSelect: (row: Row) => void) {
    this.#onSelect = onSelect
    this.#box.addEventListener('scroll', () => {
      const { scrollTop, clientHeight, scrollHeight } = this.#box
      this.#isAtEnd = scrollTop + clientHeight >= scrollHeight - 5
    })
    // it's shorter while there's a progress bar, and it can't scroll while it's hidden
    new ResizeObserver(() => {
      if (this.#isAtEnd) this.scrollToEnd()
    }).observe(this.#box)
  }

  add(kind: MessageKind, text: string, row: Row | null = null): void {
    this.#show({ time: Date.now(), kind, text, row })
    if (this.#isAtEnd) this.scrollToEnd()
  }

  #show(message: Message): void {
    const { time, kind, text, row } = message
    const element = document.createElement('div')
    element.className = kind
    const timeText = document.createElement('time')
    const date = new Date(time)
    timeText.dateTime = date.toISOString()
    timeText.textContent = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    const content = document.createElement('span')
    content.textContent = PREFIXES[kind] + text
    element.append(timeText, content)
    const button = row && kind !== 'info' ? this.#createButton(row) : null
    if (button) element.append(button)
    this.#box.append(element)
    this.#messages.push({ message, element, button })
    if (this.#messages.length > MAX_MESSAGES) this.#messages.shift()!.element.remove()
  }

  #createButton(row: Row): HTMLElement {
    const button = document.createElement('button')
    button.type = 'button'
    button.textContent = 'Select'
    button.title = 'Select this recording in the list'
    button.addEventListener('click', () => this.#onSelect(row))
    return button
  }

  scrollToEnd(): void {
    this.#box.scrollTop = this.#box.scrollHeight
    this.#isAtEnd = true
  }

  /** Make sure that the user can see the newest message. */
  reveal(): void {
    this.scrollToEnd()
    this.#section.scrollIntoView({ block: 'nearest' })
  }

  /** After the list changes, only show buttons for recordings that are still in it. */
  update(rows: readonly Row[]): void {
    const current = new Set(rows)
    for (const { message, button } of this.#messages) {
      if (button) button.hidden = !current.has(message.row!)
    }
  }

  getState(rows: readonly Row[]): StoredMessage[] {
    return this.#messages.map(({ message: { row, ...others } }) => ({
      ...others,
      position: row ? rows.indexOf(row) : -1,
    }))
  }

  /** @param rows the same recordings that were given to getState() */
  restoreState(messages: StoredMessage[], rows: readonly Row[]): void {
    for (const { position, ...others } of messages) {
      this.#show({ ...others, row: rows[position] ?? null })
    }
  }
}
