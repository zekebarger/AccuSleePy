/** Number of samples in each block of a signal. Must be a power of 2. */
export const BLOCK_SIZE = 2 ** 20

/**
 * A long signal, stored as a series of equally-sized blocks.
 *
 * This lets us read a file without knowing how many samples it contains, and
 * without ever having to copy the whole signal in order to make it longer.
 */
export class ChunkedSignal {
  readonly blocks: Float32Array<ArrayBuffer>[]
  #length: number

  constructor(blocks: Float32Array<ArrayBuffer>[] = [], length = 0) {
    this.blocks = blocks
    this.#length = length
  }

  get length(): number {
    return this.#length
  }

  /** Add samples to the end of the signal. */
  append(values: Float32Array): void {
    let offset = 0
    while (offset < values.length) {
      const position = this.#length % BLOCK_SIZE
      if (position === 0) this.blocks.push(new Float32Array(BLOCK_SIZE))
      const count = Math.min(BLOCK_SIZE - position, values.length - offset)
      this.blocks[this.blocks.length - 1].set(values.subarray(offset, offset + count), position)
      offset += count
      this.#length += count
    }
  }

  /**
   * Get samples in the range [start, stop).
   *
   * The result might share memory with the signal, so don't modify it.
   */
  read(start: number, stop: number): Float32Array {
    if (start < 0 || stop > this.#length || start > stop) {
      throw new RangeError(`Can't read samples ${start}-${stop} of ${this.#length}`)
    }
    const firstBlock = Math.floor(start / BLOCK_SIZE)
    if (start === stop) return new Float32Array(0)
    if (stop <= (firstBlock + 1) * BLOCK_SIZE) {
      const blockStart = firstBlock * BLOCK_SIZE
      return this.blocks[firstBlock].subarray(start - blockStart, stop - blockStart)
    }
    const output = new Float32Array(stop - start)
    for (let position = start; position < stop; ) {
      const block = Math.floor(position / BLOCK_SIZE)
      const blockStart = block * BLOCK_SIZE
      const end = Math.min(stop, blockStart + BLOCK_SIZE)
      output.set(
        this.blocks[block].subarray(position - blockStart, end - blockStart),
        position - start,
      )
      position = end
    }
    return output
  }

  /** Shorten the signal, or lengthen it by repeating the last sample. */
  resize(length: number): void {
    if (length > this.#length) {
      const last = this.read(this.#length - 1, this.#length)[0]
      this.append(new Float32Array(length - this.#length).fill(last))
    } else {
      this.blocks.length = Math.ceil(length / BLOCK_SIZE)
      this.#length = length
    }
  }

  /** Free the memory used by samples before this one. They can't be read again. */
  discardBefore(sample: number): void {
    const block = Math.floor(sample / BLOCK_SIZE)
    for (let i = block - 1; i >= 0 && this.blocks[i].length > 0; i--) {
      this.blocks[i] = new Float32Array(0)
    }
  }

  /** Iterate over the samples in each block. */
  *chunks(): Generator<Float32Array> {
    for (let start = 0; start < this.#length; start += BLOCK_SIZE) {
      yield this.read(start, Math.min(start + BLOCK_SIZE, this.#length))
    }
  }
}

/** Where to draw a signal: (sample - center) * scale is usually within [-1, 1]. */
export interface DisplayScale {
  center: number
  scale: number
}

const HISTOGRAM_BINS = 4096
// chosen so that artifacts don't make the rest of the signal too small
const SCALE_PERCENTILE = 0.98
const SCALE_MARGIN = 2.2

/** Choose how to center and scale a signal so that it fits in its plot. */
export function getDisplayScale(signal: ChunkedSignal): DisplayScale {
  let sum = 0
  for (const chunk of signal.chunks()) {
    for (let i = 0; i < chunk.length; i++) sum += chunk[i]
  }
  const center = sum / signal.length

  let max = 0
  for (const chunk of signal.chunks()) {
    for (let i = 0; i < chunk.length; i++) max = Math.max(max, Math.abs(chunk[i] - center))
  }

  // Sorting the signal to find a percentile would need a lot of memory. Instead,
  // find which histogram bin it's in, then divide that bin into smaller ones.
  const target = SCALE_PERCENTILE * signal.length
  let low = 0
  let width = max
  let countBelow = 0
  for (let pass = 0; pass < 2 && width > 0; pass++) {
    const counts = new Float64Array(HISTOGRAM_BINS)
    const binsPerUnit = HISTOGRAM_BINS / width
    for (const chunk of signal.chunks()) {
      for (let i = 0; i < chunk.length; i++) {
        const bin = Math.floor((Math.abs(chunk[i] - center) - low) * binsPerUnit)
        if (bin >= 0 && bin < HISTOGRAM_BINS) counts[bin]++
      }
    }
    let bin = 0
    while (bin < HISTOGRAM_BINS - 1 && countBelow + counts[bin] < target) {
      countBelow += counts[bin++]
    }
    width /= HISTOGRAM_BINS
    low += bin * width
  }

  // a signal might be flat (e.g., if no EMG was recorded)
  const percentile = low + width / 2
  return { center, scale: percentile > 0 ? 1 / (percentile * SCALE_MARGIN) : 1 }
}
