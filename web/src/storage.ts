// Keeps settings and unsaved labels between visits
import { isLocal, storeItem } from './local/server'

/** The parts of local storage that the app uses */
export type KeyValueStorage = Pick<Storage, 'length' | 'key' | 'getItem' | 'setItem' | 'removeItem'>

/**
 * Replaces local storage in the native window.
 *
 * Python adds the items to the page before it loads, and gets every change. Browsers can't
 * remember them, since the address of the page is different every time.
 */
export class LocalServerStorage implements KeyValueStorage {
  readonly #items: Map<string, string>
  readonly #store: typeof storeItem

  constructor(items: Record<string, string>, store = storeItem) {
    this.#items = new Map(Object.entries(items))
    this.#store = store
  }

  get length(): number {
    return this.#items.size
  }

  key(index: number): string | null {
    return [...this.#items.keys()][index] ?? null
  }

  getItem(key: string): string | null {
    return this.#items.get(key) ?? null
  }

  setItem(key: string, value: string): void {
    this.#store(key, value)
    this.#items.set(key, value)
  }

  removeItem(key: string): void {
    // this is called often, even if there's nothing to remove
    if (!this.#items.has(key)) return
    this.#store(key, null)
    this.#items.delete(key)
  }
}

const serverStorage = isLocal() ? new LocalServerStorage(globalThis.accusleepyItems!) : null

/** Get the storage to use. Browsers can throw an error, if the user disabled it. */
export const getStorage = (): KeyValueStorage => serverStorage ?? localStorage
