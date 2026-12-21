import { UNDEFINED_LABEL } from './config'

/** An inclusive range of epochs */
export interface EpochRange {
  left: number
  right: number
}

/**
 * How close the current epoch can get to the edge of the overview, as a
 * fraction of its width, before the overview scrolls. Must be in (0, 0.5).
 */
const SCROLL_BOUNDARY = 0.35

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
  /** number of epochs in the detailed view */
  readonly epochsShown: number
  epoch = 0
  /** epochs visible in the overview: labels, spectrogram, and EMG power */
  overview: EpochRange
  /** epochs visible in the detailed view: EEG and EMG */
  detail: EpochRange
  /** increases whenever a label changes */
  labelVersion = 0
  /** Number of epochs in the overview. Not rounded, so small changes add up. */
  #overviewCount: number

  constructor(labels: Int8Array, epochsShown: number) {
    this.labels = labels
    this.nEpochs = labels.length
    this.epochsShown = Math.min(epochsShown, this.nEpochs)
    this.#overviewCount = this.nEpochs
    this.overview = { left: 0, right: this.nEpochs - 1 }
    this.detail = { left: 0, right: this.epochsShown - 1 }
  }

  /** Move to the next (1) or previous (-1) epoch. */
  step(direction: 1 | -1): void {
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

  /** Multiply the number of epochs shown in the overview by this factor. */
  zoom(factor: number): void {
    this.#overviewCount = clamp(this.#overviewCount * factor, this.epochsShown, this.nEpochs)
    this.overview = centerRange(this.epoch, Math.round(this.#overviewCount), this.nEpochs)
  }

  /** Label the current epoch. */
  setLabel(label: number): void {
    if (this.labels[this.epoch] === label) return
    this.labels[this.epoch] = label
    this.labelVersion++
  }

  countUndefined(): number {
    return this.labels.reduce((count, label) => count + (label === UNDEFINED_LABEL ? 1 : 0), 0)
  }

  #centerDetail(): void {
    this.detail = centerRange(this.epoch, this.epochsShown, this.nEpochs)
  }
}
