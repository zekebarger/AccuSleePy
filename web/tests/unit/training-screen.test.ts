import { describe, expect, it } from 'vitest'
import { getNextNumber, type Row } from '../../src/recordings'
import { describeBlocked, describeTimeLeft, formatPercent, getModelName } from '../../src/training'

const makeRows = (...numbers: number[]): Row[] =>
  numbers.map((number) => ({
    number,
    recording: null,
    labels: null,
    calibration: null,
    samplingRate: null,
    channels: null,
  }))

describe('the list of recordings', () => {
  it('numbers new ones after the highest number', () => {
    expect(getNextNumber(makeRows())).toBe(1)
    expect(getNextNumber(makeRows(1))).toBe(2)
    expect(getNextNumber(makeRows(5, 2))).toBe(6)
  })
})

describe('training screen', () => {
  it('lists recordings that have to be changed first', () => {
    expect(describeBlocked([])).toBe('')
    expect(describeBlocked(makeRows(3))).toBe(
      'Recording 3 can’t be used yet. Fix or remove it first.',
    )
    expect(describeBlocked(makeRows(1, 2, 5))).toBe(
      'Recordings 1, 2, and 5 can’t be used yet. Fix or remove them first.',
    )
  })

  it('describes how much time is left', () => {
    expect(describeTimeLeft(0, 5000)).toBe('')
    expect(describeTimeLeft(0.5, 1000)).toBe('')
    expect(describeTimeLeft(0.5, 30_000)).toBe('less than a minute left')
    expect(describeTimeLeft(0.5, 60_000)).toBe('about 1 minute left')
    expect(describeTimeLeft(0.25, 60_000)).toBe('about 3 minutes left')
    expect(describeTimeLeft(0.01, 72_000)).toBe('about 2 hours left')
    expect(describeTimeLeft(1, 60_000)).toBe('less than a minute left')
  })

  it('suggests names for models', () => {
    const date = new Date(2026, 0, 5, 23, 59)
    expect(getModelName(2.5, date, 'default')).toBe('model_2.5s_2026-01-05.pth')
    expect(getModelName(4, date, 'real-time')).toBe('real-time_model_4s_2026-01-05.pth')
  })

  it('only shows 100% if everything is correct', () => {
    expect(formatPercent(9999, 10_000)).toBe('99.9%')
    expect(formatPercent(3, 3)).toBe('100.0%')
    expect(formatPercent(0, 0)).toBe('–')
  })
})
