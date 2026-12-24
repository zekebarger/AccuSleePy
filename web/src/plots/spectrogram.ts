import type { EpochRange } from '../state'
import type { FrequencyRange, PreparedRecording } from '../worker/protocol'
import type { Rect } from './canvas'
import { createColormap } from './colors'

/** Lowest power on a logarithmic scale, as a fraction of the highest */
const MIN_LOG_POWER = 1e-6

interface Level {
  data: Float32Array
  nColumns: number
}

/**
 * Draws a spectrogram of any length.
 *
 * Long recordings have far more epochs than the screen has pixels, and are too
 * wide to store as one image. So, we keep a series of copies of the spectrogram,
 * each half as wide as the previous one. To draw, we choose the one closest to
 * the resolution of the screen. The time this takes doesn't depend on the
 * length of the recording.
 */
export class SpectrogramImage {
  readonly #levels: Level[]
  readonly #ranges: PreparedRecording['frequencyRanges']
  readonly #colors = createColormap()
  readonly #canvas = document.createElement('canvas')
  readonly #context: CanvasRenderingContext2D
  #image: ImageData | null = null
  /** whether to show every frequency, instead of the default range */
  showAllFrequencies = false
  /** whether colors represent the logarithm of the power */
  useLogScale = false
  /** Multiplies the range of the colormap. Lower values are brighter. */
  colorRangeFactor = 1

  constructor(data: Float32Array, ranges: PreparedRecording['frequencyRanges']) {
    this.#ranges = ranges
    this.#levels = createLevels(data, ranges.all.nFrequencies)
    this.#context = this.#canvas.getContext('2d')!
  }

  /** the frequencies that are displayed */
  get range(): FrequencyRange {
    return this.showAllFrequencies ? this.#ranges.all : this.#ranges.default
  }

  /** @param pixelWidth width of the plot, in physical pixels */
  draw(
    context: CanvasRenderingContext2D,
    rect: Rect,
    { left, right }: EpochRange,
    pixelWidth: number,
  ): void {
    const nEpochs = right - left + 1
    // use the smallest copy that has at least one column per pixel
    const index = Math.min(
      Math.max(Math.floor(Math.log2(nEpochs / pixelWidth)), 0),
      this.#levels.length - 1,
    )
    const epochsPerColumn = 2 ** index
    const { data, nColumns } = this.#levels[index]
    const { values, min, scale } = this.#getColorScale(data)
    const firstColumn = Math.floor(left / epochsPerColumn)
    const lastColumn = Math.min(Math.floor(right / epochsPerColumn), nColumns - 1)
    const width = lastColumn - firstColumn + 1
    const nRows = this.#ranges.all.nFrequencies
    const height = this.range.nFrequencies

    if (!this.#image || this.#image.width < width) {
      // columns that are partly visible can make this slightly wider than 2x
      const imageWidth = Math.max(width, Math.ceil(pixelWidth) * 2 + 2)
      this.#canvas.width = imageWidth
      this.#canvas.height = nRows
      this.#image = this.#context.createImageData(imageWidth, nRows)
    }
    const image = this.#image
    const pixels = new Uint32Array(image.data.buffer)
    for (let column = 0; column < width; column++) {
      const offset = (firstColumn + column) * nRows
      // low frequencies are at the bottom
      let pixel = (height - 1) * image.width + column
      for (let row = 0; row < height; row++) {
        const color = (values[offset + row] - min) * scale
        pixels[pixel] = this.#colors[color <= 0 ? 0 : color >= 255 ? 255 : color | 0]
        pixel -= image.width
      }
    }
    this.#context.putImageData(image, 0, 0, 0, 0, width, height)

    context.save()
    context.beginPath()
    context.rect(rect.x, rect.y, rect.width, rect.height)
    context.clip()
    context.imageSmoothingEnabled = false
    const pixelsPerEpoch = rect.width / nEpochs
    context.drawImage(
      this.#canvas,
      0,
      0,
      width,
      height,
      rect.x + (firstColumn * epochsPerColumn - left) * pixelsPerEpoch,
      rect.y,
      width * epochsPerColumn * pixelsPerEpoch,
      rect.height,
    )
    context.restore()
  }

  /** Find how to convert power to colors: (value - min) * scale is from 0 to 256. */
  #getColorScale(data: Float32Array): {
    values: Float32Array | Int32Array
    min: number
    scale: number
  } {
    // Higher frequencies have little power. On a linear scale, including them when choosing
    // colors would only make the lower ones too bright, but on a log scale, they need it.
    let [min, max] = (this.useLogScale ? this.range : this.#ranges.default).colorRange
    let values: Float32Array | Int32Array = data
    if (this.useLogScale) {
      // the power can be 0 if part of the signal is flat
      min = toApproximateLog(Math.max(min, max * MIN_LOG_POWER))
      max = toApproximateLog(max)
      values = viewAsLog(data)
    }
    const width = (max - min) * this.colorRangeFactor
    return { values, min, scale: width > 0 ? 256 / width : 0 }
  }
}

/**
 * Get a view of some positive numbers that increases with their logarithms.
 *
 * The bits in a floating point number are its exponent, followed by its fraction. If they're
 * read as an integer, it's proportional to the base 2 logarithm (plus a constant), to within
 * 0.09. That's less than 0.3 dB, which isn't visible, and it takes no extra time or memory.
 */
export function viewAsLog(data: Float32Array): Int32Array {
  return new Int32Array(data.buffer, data.byteOffset, data.length)
}

function toApproximateLog(value: number): number {
  return viewAsLog(Float32Array.of(value))[0]
}

/** Create copies of the spectrogram by repeatedly averaging pairs of columns. */
export function createLevels(data: Float32Array, nFrequencies: number): Level[] {
  const levels = [{ data, nColumns: data.length / nFrequencies }]
  while (levels[levels.length - 1].nColumns > 256) {
    const previous = levels[levels.length - 1]
    const nColumns = Math.ceil(previous.nColumns / 2)
    const output = new Float32Array(nColumns * nFrequencies)
    for (let column = 0; column < nColumns; column++) {
      const first = column * 2 * nFrequencies
      // if there's no second column, use the first one twice
      const second = column * 2 + 1 < previous.nColumns ? first + nFrequencies : first
      for (let row = 0; row < nFrequencies; row++) {
        output[column * nFrequencies + row] =
          (previous.data[first + row] + previous.data[second + row]) / 2
      }
    }
    levels.push({ data: output, nColumns })
  }
  return levels
}
