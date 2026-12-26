// Keeps a copy of unsaved labels in the browser, in case it closes unexpectedly
import { UNDEFINED_LABEL } from './config'
import { getStorage, type KeyValueStorage } from './storage'

const PREFIX = 'accusleepy.recovery.'
/** Number of recordings to keep labels for */
const MAX_ENTRIES = 10
/** How long to wait before storing changes, in milliseconds */
const DELAY = 500

/** Offset and scale for converting confidence scores to UTF-16 code units, below 0xd800 */
const CONFIDENCE_OFFSET = 256
const CONFIDENCE_SCALE = 50_000

export interface StoredLabels {
  labels: Int8Array
  confidence: Float64Array | null
}

export interface RecoveredLabels {
  labels: Int8Array
  /** undefined if they were stored by an older version of this app */
  confidence: Float64Array | null | undefined
  /** when they were stored, in milliseconds since 1970 */
  time: number
}

interface Entry {
  time: number
  /** one character per epoch: a digit, or "-" if it's undefined */
  labels: string
  /** also one character per epoch */
  confidence?: string | null
}

export function encodeLabels(labels: Int8Array): string {
  return Array.from(labels, (label) => (label === UNDEFINED_LABEL ? '-' : label)).join('')
}

export function decodeLabels(text: string): Int8Array {
  return Int8Array.from(text, (character) =>
    character === '-' ? UNDEFINED_LABEL : Number(character),
  )
}

/** Store confidence scores compactly, since browsers limit the size of their storage. */
export function encodeConfidence(confidence: Float64Array | null): string | null {
  if (!confidence) return null
  return Array.from(confidence, (score) =>
    Number.isNaN(score)
      ? ' '
      : String.fromCharCode(CONFIDENCE_OFFSET + Math.round(score * CONFIDENCE_SCALE)),
  ).join('')
}

export function decodeConfidence(text: string): Float64Array {
  return Float64Array.from(text, (character) =>
    character === ' ' ? NaN : (character.charCodeAt(0) - CONFIDENCE_OFFSET) / CONFIDENCE_SCALE,
  )
}

function parseEntry(text: string | null): Entry | null {
  try {
    const entry = JSON.parse(text ?? 'null')
    const isValid =
      typeof entry?.time === 'number' &&
      /^[-\d]+$/.test(entry.labels) &&
      (typeof entry.confidence !== 'string' || entry.confidence.length === entry.labels.length)
    return isValid ? entry : null
  } catch {
    return null
  }
}

/** Delete the oldest entries, if there are too many. */
function removeOldEntries(storage: KeyValueStorage): void {
  const keys = Array.from({ length: storage.length }, (_, i) => storage.key(i)!)
  const entries = keys
    .filter((key) => key.startsWith(PREFIX))
    .map((key) => ({ key, time: parseEntry(storage.getItem(key))?.time ?? 0 }))
    .sort((a, b) => b.time - a.time)
  for (const { key } of entries.slice(MAX_ENTRIES)) storage.removeItem(key)
}

/** Stores unsaved labels for one recording. Recordings themselves aren't stored. */
export class RecoveryStore {
  readonly #key: string
  readonly #nEpochs: number
  #timer: ReturnType<typeof setTimeout> | null = null
  #getLabels: (() => StoredLabels | null) | null = null

  /**
   * @param nEpochs number of epochs in the recording. This changes if the user enters
   *   the wrong sampling rate, which shouldn't affect labels stored with the right one.
   * @param digits the brain states in use. Labels are only valid with the same ones.
   */
  constructor(
    file: Pick<File, 'name' | 'size' | 'lastModified'>,
    epochLength: number,
    nEpochs: number,
    digits: number[],
  ) {
    this.#nEpochs = nEpochs
    const { name, size, lastModified } = file
    const sortedDigits = [...digits].sort().join('')
    this.#key =
      PREFIX + JSON.stringify([name, size, lastModified, epochLength, nEpochs, sortedDigits])
  }

  /** Find labels that weren't saved last time. */
  find(): RecoveredLabels | null {
    try {
      const entry = parseEntry(getStorage().getItem(this.#key))
      if (entry?.labels.length !== this.#nEpochs) return null
      const { time, confidence } = entry
      return {
        labels: decodeLabels(entry.labels),
        confidence: typeof confidence === 'string' ? decodeConfidence(confidence) : confidence,
        time,
      }
    } catch (error) {
      console.warn("Couldn't look for unsaved labels:", error)
      return null
    }
  }

  /**
   * Store labels soon.
   *
   * @param getLabels called when it's time to store the labels. If it returns
   *   null, the labels were definitely saved, so the stored copy is deleted.
   */
  schedule(getLabels: () => StoredLabels | null): void {
    this.#getLabels = getLabels
    this.#timer ??= setTimeout(() => this.flush(), DELAY)
  }

  /** Store labels now, if there are any waiting to be stored. */
  flush(): void {
    if (this.#timer !== null) clearTimeout(this.#timer)
    this.#timer = null
    const getLabels = this.#getLabels
    this.#getLabels = null
    if (!getLabels) return
    const stored = getLabels()
    if (!stored) {
      this.clear()
      return
    }
    try {
      const entry: Entry = {
        time: Date.now(),
        labels: encodeLabels(stored.labels),
        confidence: encodeConfidence(stored.confidence),
      }
      getStorage().setItem(this.#key, JSON.stringify(entry))
      removeOldEntries(getStorage())
    } catch (error) {
      // the user will still be warned before closing the page
      console.warn("Couldn't store unsaved labels:", error)
    }
  }

  clear(): void {
    try {
      getStorage().removeItem(this.#key)
    } catch (error) {
      console.warn("Couldn't delete stored labels:", error)
    }
  }
}
