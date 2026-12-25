import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  decodeConfidence,
  decodeLabels,
  encodeConfidence,
  encodeLabels,
  RecoveryStore,
} from '../../src/recovery'

/** The parts of the Storage interface that we need */
class FakeStorage {
  readonly items = new Map<string, string>()
  get length() {
    return this.items.size
  }
  key = (index: number) => [...this.items.keys()][index] ?? null
  getItem = (key: string) => this.items.get(key) ?? null
  setItem = (key: string, value: string) => void this.items.set(key, value)
  removeItem = (key: string) => void this.items.delete(key)
}

let storage: FakeStorage
const makeStore = (nEpochs: number, name = 'a.csv', digits = [1, 2, 3]) =>
  new RecoveryStore({ name, size: 10, lastModified: 5 }, 2.5, nEpochs, digits)

beforeEach(() => {
  vi.useFakeTimers()
  storage = new FakeStorage()
  vi.stubGlobal('localStorage', storage)
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('RecoveryStore', () => {
  it('encodes labels', () => {
    const labels = Int8Array.of(0, -1, 9, 3)
    expect(encodeLabels(labels)).toBe('0-93')
    expect(decodeLabels('0-93')).toEqual(labels)
  })

  it('encodes confidence scores', () => {
    const scores = Float64Array.from({ length: 1001 }, (_, i) => i / 1000)
    scores[5] = NaN
    const text = encodeConfidence(scores)!
    const decoded = decodeConfidence(JSON.parse(JSON.stringify(text)))
    expect(text).toHaveLength(scores.length)
    // these characters have to come in pairs, so they can't be stored
    expect(text).not.toMatch(/[\ud800-\udfff]/)
    expect(decoded[5]).toBeNaN()
    for (const [i, score] of scores.entries()) {
      if (i !== 5) expect(decoded[i]).toBeCloseTo(score, 5)
    }
    expect(encodeConfidence(null)).toBeNull()
  })

  it('stores confidence scores, unless there are none', () => {
    const store = makeStore(2)
    const labels = Int8Array.of(1, 2)
    store.schedule(() => ({ labels, confidence: Float64Array.of(0.25, 1) }))
    store.flush()
    expect(store.find()?.confidence).toEqual(Float64Array.of(0.25, 1))
    store.schedule(() => ({ labels, confidence: null }))
    store.flush()
    expect(store.find()?.confidence).toBeNull()

    // older versions didn't store these
    const [[key, entry]] = storage.items
    storage.items.set(key, JSON.stringify({ ...JSON.parse(entry), confidence: undefined }))
    expect(store.find()).toMatchObject({ labels, confidence: undefined })
  })

  it('stores the latest labels after a short delay', () => {
    const labels = Int8Array.of(1, -1)
    const store = makeStore(2)
    store.schedule(() => ({ labels, confidence: null }))
    expect(store.find()).toBeNull()
    labels[1] = 2
    vi.runAllTimers()
    expect(makeStore(2).find()?.labels).toEqual(Int8Array.of(1, 2))
  })

  it('only finds labels for the same recording and settings', () => {
    const store = makeStore(2)
    store.schedule(() => ({ labels: Int8Array.of(1, 2), confidence: null }))
    store.flush()
    expect(makeStore(2, 'a.csv', [3, 2, 1]).find()).not.toBeNull()
    expect(makeStore(3, 'a.csv').find()).toBeNull()
    expect(makeStore(2, 'b.csv').find()).toBeNull()
    expect(makeStore(2, 'a.csv', [1, 2]).find()).toBeNull()
  })

  it('keeps labels if the recording is opened with the wrong sampling rate', () => {
    for (const labels of [Int8Array.of(1, 2, 3), Int8Array.of(3, 3)]) {
      const store = makeStore(labels.length)
      store.schedule(() => ({ labels, confidence: null }))
      store.flush()
    }
    expect(makeStore(3).find()?.labels).toEqual(Int8Array.of(1, 2, 3))
  })

  it('deletes labels once they are saved', () => {
    const store = makeStore(1)
    store.schedule(() => ({ labels: Int8Array.of(1), confidence: null }))
    store.flush()
    store.schedule(() => null)
    store.flush()
    expect(storage.length).toBe(0)
  })

  it('keeps a limited number of recordings', () => {
    storage.setItem('something else', '1')
    for (let i = 0; i < 15; i++) {
      vi.advanceTimersByTime(1000)
      const store = makeStore(1, `${i}.csv`)
      store.schedule(() => ({ labels: Int8Array.of(1), confidence: null }))
      store.flush()
    }
    expect(storage.length).toBe(11)
    expect(makeStore(1, '4.csv').find()).toBeNull()
    expect(makeStore(1, '5.csv').find()).not.toBeNull()
  })

  it('ignores damaged entries, and problems with storage', () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    const store = makeStore(1)
    store.schedule(() => ({ labels: Int8Array.of(1), confidence: null }))
    store.flush()
    storage.items.forEach((_, key) => storage.items.set(key, '{"labels":'))
    expect(store.find()).toBeNull()

    storage.setItem = () => {
      throw new DOMException('full', 'QuotaExceededError')
    }
    store.schedule(() => ({ labels: Int8Array.of(1), confidence: null }))
    expect(() => store.flush()).not.toThrow()
  })
})
