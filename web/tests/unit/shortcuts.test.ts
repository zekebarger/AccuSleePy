import { describe, expect, it } from 'vitest'
import { getCommand, getDigit } from '../../src/shortcuts'

const MODIFIERS = { shiftKey: false, ctrlKey: false, metaKey: false, altKey: false }

describe('getDigit', () => {
  it.each([
    ['1', 'Digit1', 1],
    ['1', 'Numpad1', 1],
    ['&', 'Digit1', 1], // French keyboard
    ['!', 'Digit1', 1], // shift + 1
    ['End', 'Numpad1', null],
    ['a', 'KeyA', null],
  ])('interprets key %s from %s', (key, code, expected) => {
    expect(getDigit({ key, code })).toBe(expected)
  })
})

describe('getCommand', () => {
  it.each([
    ['ArrowRight', '', {}, { type: 'step', direction: 1 }],
    ['ArrowLeft', '', { shiftKey: true }, { type: 'jump-different', direction: -1 }],
    ['ArrowLeft', '', { ctrlKey: true }, { type: 'jump-undefined', direction: -1 }],
    ['ArrowRight', '', { metaKey: true }, { type: 'jump-undefined', direction: 1 }],
    [' ', 'Space', {}, { type: 'jump-different', direction: 1 }],
    ['u', 'KeyU', {}, { type: 'jump-undefined', direction: 1 }],
    ['U', 'KeyU', { shiftKey: true }, { type: 'jump-undefined', direction: -1 }],
    ['3', 'Digit3', {}, { type: 'label', label: 3 }],
    ['#', 'Digit3', { shiftKey: true }, { type: 'label-range', label: 3 }],
    ['Backspace', 'Backspace', {}, { type: 'label', label: -1 }],
    ['Backspace', 'Backspace', { shiftKey: true }, { type: 'label-range', label: -1 }],
    ['z', 'KeyZ', { ctrlKey: true }, { type: 'undo' }],
    ['Z', 'KeyZ', { metaKey: true, shiftKey: true }, { type: 'redo' }],
    ['y', 'KeyY', { ctrlKey: true }, { type: 'redo' }],
    ['S', 'KeyS', { ctrlKey: true }, { type: 'save' }], // caps lock
    ['=', 'Equal', {}, { type: 'zoom-in' }],
    ['=', 'Digit0', { shiftKey: true }, { type: 'label-range', label: 0 }], // German keyboard
    ['-', 'NumpadSubtract', {}, { type: 'zoom-out' }],
    ['Escape', 'Escape', {}, { type: 'cancel' }],
    ['?', 'Slash', { shiftKey: true }, { type: 'guide' }],
  ])('interprets %s (%s) with %o', (key, code, modifiers, expected) => {
    expect(getCommand({ key, code, ...MODIFIERS, ...modifiers })).toEqual(expected)
  })

  it.each([
    ['=', 'Equal', { ctrlKey: true }], // zooms the page
    ['1', 'Digit1', { metaKey: true }], // switches tabs
    ['ArrowLeft', '', { altKey: true }],
    ['a', 'KeyA', {}],
    ['Tab', 'Tab', {}],
  ])('leaves %s (%s) with %o to the browser', (key, code, modifiers) => {
    expect(getCommand({ key, code, ...MODIFIERS, ...modifiers })).toBeNull()
  })
})
