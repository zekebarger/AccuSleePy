import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { decodeLabels, encodeLabels, RecoveryStore } from '../../src/recovery'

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

  it('stores the latest labels after a short delay', () => {
    const labels = Int8Array.of(1, -1)
    const store = makeStore(2)
    store.schedule(() => labels)
    expect(store.find()).toBeNull()
    labels[1] = 2
    vi.runAllTimers()
    expect(makeStore(2).find()?.labels).toEqual(Int8Array.of(1, 2))
  })

  it('only finds labels for the same recording and settings', () => {
    const store = makeStore(2)
    store.schedule(() => Int8Array.of(1, 2))
    store.flush()
    expect(makeStore(2, 'a.csv', [3, 2, 1]).find()).not.toBeNull()
    expect(makeStore(3, 'a.csv').find()).toBeNull()
    expect(makeStore(2, 'b.csv').find()).toBeNull()
    expect(makeStore(2, 'a.csv', [1, 2]).find()).toBeNull()
  })

  it('keeps labels if the recording is opened with the wrong sampling rate', () => {
    for (const labels of [Int8Array.of(1, 2, 3), Int8Array.of(3, 3)]) {
      const store = makeStore(labels.length)
      store.schedule(() => labels)
      store.flush()
    }
    expect(makeStore(3).find()?.labels).toEqual(Int8Array.of(1, 2, 3))
  })

  it('deletes labels once they are saved', () => {
    const store = makeStore(1)
    store.schedule(() => Int8Array.of(1))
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
      store.schedule(() => Int8Array.of(1))
      store.flush()
    }
    expect(storage.length).toBe(11)
    expect(makeStore(1, '4.csv').find()).toBeNull()
    expect(makeStore(1, '5.csv').find()).not.toBeNull()
  })

  it('ignores damaged entries, and problems with storage', () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    const store = makeStore(1)
    store.schedule(() => Int8Array.of(1))
    store.flush()
    storage.items.forEach((_, key) => storage.items.set(key, '{"labels":'))
    expect(store.find()).toBeNull()

    storage.setItem = () => {
      throw new DOMException('full', 'QuotaExceededError')
    }
    store.schedule(() => Int8Array.of(1))
    expect(() => store.flush()).not.toThrow()
  })
})
