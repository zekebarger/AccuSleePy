import { MIN_EPOCHS_SHOWN, UNDEFINED_LABEL } from './config'

/** An inclusive range of epochs */
export interface EpochRange {
  left: number
  right: number
}

export type Direction = 1 | -1

/** Labels before and after a change, starting at a certain epoch */
interface Change {
  epoch: number
  previous: Int8Array
  next: Int8Array
  previousConfidence: Float64Array | null
  nextConfidence: Float64Array | null
}

/**
 * How close the current epoch can get to the edge of the overview, as a
 * fraction of its width, before the overview scrolls. Must be in (0, 0.5).
 */
const SCROLL_BOUNDARY = 0.35
/** Maximum number of changes that can be undone */
export const UNDO_LIMIT = 1000
/** Maximum number of epochs in the detailed view */
const MAX_EPOCHS_SHOWN = 99

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}

/** Center a range on an epoch, or get as close as possible near the ends. */
export function centerRange(epoch: number, count: number, nEpochs: number): EpochRange {
  const left = clamp(epoch - Math.ceil((count - 1) / 2), 0, nEpochs - count)
  return { left, right: left + count - 1 }
}

/** Labels, and which parts of the recording are on the screen */
export class ScoringState {
  readonly labels: Int8Array
  readonly nEpochs: number
  /** whether to move to the next epoch after labeling one */
  autoscroll = false
  epoch = 0
  /** epochs visible in the overview: labels, spectrogram, and EMG power */
  overview: EpochRange
  /** epochs visible in the detailed view: EEG and EMG */
  detail: EpochRange
  /**
   * How confident the classification model was in each of its labels. This doesn't change when
   * the user edits a label, but all of it is replaced by automatic scoring.
   */
  confidence: Float64Array | null
  /** increases whenever a label or the confidence scores change */
  labelVersion = 0
  #epochsShown: number
  /** Number of epochs in the overview. Not rounded, so small changes add up. */
  #overviewCount: number
  /** the labels when they were last saved, and how many are different now */
  #savedLabels: Int8Array
  #nUnsaved = 0
  #savedConfidence: Float64Array | null
  #history: Change[] = []
  /** number of changes in the history that haven't been undone */
  #historyIndex = 0

  constructor(labels: Int8Array, epochsShown: number, confidence: Float64Array | null = null) {
    this.labels = labels
    this.confidence = confidence
    this.#savedConfidence = confidence
    this.nEpochs = labels.length
    this.#savedLabels = labels.slice()
    this.#epochsShown = Math.min(epochsShown, this.nEpochs)
    this.#overviewCount = this.nEpochs
    this.overview = { left: 0, right: this.nEpochs - 1 }
    this.detail = { left: 0, right: this.#epochsShown - 1 }
  }

  /** number of epochs in the detailed view */
  get epochsShown(): number {
    return this.#epochsShown
  }

  get hasUnsavedChanges(): boolean {
    return this.#nUnsaved > 0 || this.confidence !== this.#savedConfidence
  }

  get canUndo(): boolean {
    return this.#historyIndex > 0
  }

  get canRedo(): boolean {
    return this.#historyIndex < this.#history.length
  }

  /** Move to the next (1) or previous (-1) epoch. */
  step(direction: Direction): void {
    const epoch = this.epoch + direction
    if (epoch < 0 || epoch >= this.nEpochs) return
    this.epoch = epoch

    const { left, right } = this.overview
    const margin = SCROLL_BOUNDARY * (right - left + 1)
    const padding = (this.epochsShown - 1) / 2
    const nearRight = epoch > right + 1 - margin || epoch + padding > right
    const nearLeft = epoch < left + margin || epoch - padding < left
    if (
      (direction === 1 && nearRight && right < this.nEpochs - 1) ||
      (direction === -1 && nearLeft && left > 0)
    ) {
      this.overview = { left: left + direction, right: right + direction }
    }
    this.#centerDetail()
  }

  /** Move to any epoch, and center it. */
  jump(epoch: number): void {
    this.epoch = clamp(Math.round(epoch), 0, this.nEpochs - 1)
    const { left, right } = this.overview
    this.overview = centerRange(this.epoch, right - left + 1, this.nEpochs)
    this.#centerDetail()
  }

  /**
   * Jump to the closest epoch with a different label than this one.
   *
   * @returns whether there is one in this direction
   */
  jumpToDifferent(direction: Direction): boolean {
    const current = this.labels[this.epoch]
    return this.#jumpToMatch(direction, (label) => label !== current)
  }

  /** Jump to the closest undefined epoch. */
  jumpToUndefined(direction: Direction): boolean {
    return this.#jumpToMatch(direction, (label) => label === UNDEFINED_LABEL)
  }

  /** Multiply the number of epochs shown in the overview by this factor. */
  zoom(factor: number): void {
    this.#overviewCount = clamp(this.#overviewCount * factor, this.epochsShown, this.nEpochs)
    // Use an odd number, so that the current epoch is exactly in the middle.
    // Otherwise, it would move back and forth as the number changes.
    const count = Math.min(2 * Math.round((this.#overviewCount - 1) / 2) + 1, this.nEpochs)
    this.overview = centerRange(this.epoch, count, this.nEpochs)
  }

  /** Show the whole recording in the overview. */
  resetZoom(): void {
    this.zoom(Infinity)
  }

  /** Change the number of epochs in the detailed view. */
  setEpochsShown(count: number): void {
    const max = Math.min(MAX_EPOCHS_SHOWN, this.nEpochs)
    this.#epochsShown = clamp(count, Math.min(MIN_EPOCHS_SHOWN, max), max)
    this.#centerDetail()
    // the overview can't be narrower than the detailed view
    this.zoom(1)
  }

  /** Label the current epoch, and move to the next one if autoscroll is on. */
  setLabel(label: number): void {
    this.setLabelRange({ left: this.epoch, right: this.epoch }, label)
    if (this.autoscroll) this.step(1)
  }

  /** Label a range of epochs. */
  setLabelRange({ left, right }: EpochRange, label: number): void {
    this.#change(left, new Int8Array(right - left + 1).fill(label))
  }

  /** Replace all of the labels and confidence scores. Like other changes, this can be undone. */
  replaceLabels(labels: Int8Array, confidence: Float64Array | null): void {
    if (labels.length !== this.nEpochs) throw new RangeError('Wrong number of labels')
    this.#change(0, labels.slice(), confidence)
  }

  /** Undo the last change, and go to where it happened. */
  undo(): boolean {
    if (!this.canUndo) return false
    const { epoch, previous, previousConfidence } = this.#history[--this.#historyIndex]
    this.#apply(epoch, previous, previousConfidence)
    this.#showChange(epoch, previous.length)
    return true
  }

  /** Redo the last change that was undone. */
  redo(): boolean {
    if (!this.canRedo) return false
    const { epoch, next, nextConfidence } = this.#history[this.#historyIndex++]
    this.#apply(epoch, next, nextConfidence)
    this.#showChange(epoch, next.length)
    return true
  }

  /**
   * Remember that these labels and confidence scores were saved.
   *
   * This takes a copy because labels can change while a file is being written.
   */
  markSaved(savedLabels: Int8Array, savedConfidence: Float64Array | null): void {
    this.#savedLabels = savedLabels
    this.#savedConfidence = savedConfidence
    this.#nUnsaved = this.labels.reduce(
      (count, label, i) => count + (label === savedLabels[i] ? 0 : 1),
      0,
    )
  }

  #jumpToMatch(direction: Direction, matches: (label: number) => boolean): boolean {
    for (let i = this.epoch + direction; i >= 0 && i < this.nEpochs; i += direction) {
      if (matches(this.labels[i])) {
        this.jump(i)
        return true
      }
    }
    return false
  }

  #change(epoch: number, next: Int8Array, nextConfidence = this.confidence): void {
    const previous = this.labels.slice(epoch, epoch + next.length)
    const previousConfidence = this.confidence
    if (nextConfidence === previousConfidence && next.every((label, i) => label === previous[i])) {
      return
    }
    // changes that were undone can't be redone after a new change
    this.#history.length = this.#historyIndex
    this.#history.push({ epoch, previous, next, previousConfidence, nextConfidence })
    if (this.#history.length > UNDO_LIMIT) this.#history.shift()
    this.#historyIndex = this.#history.length
    this.#apply(epoch, next, nextConfidence)
  }

  /** Go to where a change happened, unless it was the whole recording. */
  #showChange(epoch: number, length: number): void {
    if (length < this.nEpochs) this.jump(epoch)
  }

  #apply(epoch: number, labels: Int8Array, confidence: Float64Array | null): void {
    for (let i = 0; i < labels.length; i++) {
      const saved = this.#savedLabels[epoch + i]
      if (this.labels[epoch + i] !== saved) this.#nUnsaved--
      if (labels[i] !== saved) this.#nUnsaved++
      this.labels[epoch + i] = labels[i]
    }
    this.confidence = confidence
    this.labelVersion++
  }

  #centerDetail(): void {
    this.detail = centerRange(this.epoch, this.epochsShown, this.nEpochs)
  }
}
