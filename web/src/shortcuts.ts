import { UNDEFINED_LABEL } from './config'
import type { Direction } from './state'

/** Something the user can do with the keyboard */
export type Command =
  | { type: 'step' | 'jump-different' | 'jump-undefined'; direction: Direction }
  | { type: 'label' | 'label-range'; label: number }
  | { type: 'undo' | 'redo' | 'save' | 'zoom-in' | 'zoom-out' | 'cancel' | 'guide' }

type Key = Pick<KeyboardEvent, 'key' | 'code' | 'shiftKey' | 'ctrlKey' | 'metaKey' | 'altKey'>

/** Get the digit that was pressed, whether or not that needs shift on this keyboard. */
export function getDigit(event: Pick<KeyboardEvent, 'key' | 'code'>): number | null {
  if (/^\d$/.test(event.key)) return Number(event.key)
  const match = /^Digit(\d)$/.exec(event.code)
  return match ? Number(match[1]) : null
}

/** Find what a combination of keys does. */
export function getCommand(event: Key): Command | null {
  const { key, shiftKey } = event
  if (event.altKey) return null
  if (event.ctrlKey || event.metaKey) {
    switch (key.toLowerCase()) {
      case 's':
        return { type: 'save' }
      case 'z':
        return { type: shiftKey ? 'redo' : 'undo' }
      case 'y':
        return { type: 'redo' }
      case 'arrowright':
        return { type: 'jump-undefined', direction: 1 }
      case 'arrowleft':
        return { type: 'jump-undefined', direction: -1 }
    }
    return null
  }

  // This comes first because some keyboards have symbols on the same keys as
  // digits. For example, "=" is shift + 0 on a German keyboard.
  const digit = getDigit(event)
  if (digit !== null) return { type: shiftKey ? 'label-range' : 'label', label: digit }

  switch (key) {
    case 'ArrowRight':
      return { type: shiftKey ? 'jump-different' : 'step', direction: 1 }
    case 'ArrowLeft':
      return { type: shiftKey ? 'jump-different' : 'step', direction: -1 }
    case ' ':
      return { type: 'jump-different', direction: 1 }
    // An alternative to ctrl + arrow keys, which some systems and browsers use
    case 'u':
    case 'U':
      return { type: 'jump-undefined', direction: shiftKey ? -1 : 1 }
    case 'Backspace':
      return { type: shiftKey ? 'label-range' : 'label', label: UNDEFINED_LABEL }
    case '+':
    case '=':
      return { type: 'zoom-in' }
    case '-':
    case '_':
      return { type: 'zoom-out' }
    case 'Escape':
      return { type: 'cancel' }
    case '?':
      return { type: 'guide' }
  }
  return null
}
