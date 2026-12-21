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
const makeStore = (name = 'a.csv', digits = [1, 2, 3]) =>
  new RecoveryStore({ name, size: 10, lastModified: 5 }, 2.5, digits)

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
    const store = makeStore()
    store.schedule(() => labels)
    expect(store.find(2)).toBeNull()
    labels[1] = 2
    vi.runAllTimers()
    expect(makeStore().find(2)?.labels).toEqual(Int8Array.of(1, 2))
  })

  it('only finds labels for the same recording and settings', () => {
    const store = makeStore()
    store.schedule(() => Int8Array.of(1, 2))
    store.flush()
    expect(makeStore('a.csv', [3, 2, 1]).find(2)).not.toBeNull()
    expect(makeStore('a.csv').find(3)).toBeNull()
    expect(makeStore('b.csv').find(2)).toBeNull()
    expect(makeStore('a.csv', [1, 2]).find(2)).toBeNull()
  })

  it('deletes labels once they are saved', () => {
    const store = makeStore()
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
      const store = makeStore(`${i}.csv`)
      store.schedule(() => Int8Array.of(1))
      store.flush()
    }
    expect(storage.length).toBe(11)
    expect(makeStore('4.csv').find(1)).toBeNull()
    expect(makeStore('5.csv').find(1)).not.toBeNull()
  })

  it('ignores damaged entries, and problems with storage', () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {})
    const store = makeStore()
    store.schedule(() => Int8Array.of(1))
    store.flush()
    storage.items.forEach((_, key) => storage.items.set(key, '{"labels":'))
    expect(store.find(1)).toBeNull()

    storage.setItem = () => {
      throw new DOMException('full', 'QuotaExceededError')
    }
    store.schedule(() => Int8Array.of(1))
    expect(() => store.flush()).not.toThrow()
  })
})
