import type { EpochRange } from '../state'
import type { Rect } from './canvas'
import { createColormap } from './colors'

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
  readonly #nFrequencies: number
  readonly #colors = createColormap()
  readonly #canvas = document.createElement('canvas')
  readonly #context: CanvasRenderingContext2D
  #image: ImageData | null = null
  colorRange: [number, number]

  constructor(data: Float32Array, nFrequencies: number, colorRange: [number, number]) {
    this.#nFrequencies = nFrequencies
    this.colorRange = colorRange
    this.#levels = createLevels(data, nFrequencies)
    this.#context = this.#canvas.getContext('2d')!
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
    const firstColumn = Math.floor(left / epochsPerColumn)
    const lastColumn = Math.min(Math.floor(right / epochsPerColumn), nColumns - 1)
    const width = lastColumn - firstColumn + 1
    const height = this.#nFrequencies

    if (!this.#image || this.#image.width < width) {
      // columns that are partly visible can make this slightly wider than 2x
      const imageWidth = Math.max(width, Math.ceil(pixelWidth) * 2 + 2)
      this.#canvas.width = imageWidth
      this.#canvas.height = height
      this.#image = this.#context.createImageData(imageWidth, height)
    }
    const image = this.#image
    const pixels = new Uint32Array(image.data.buffer)
    const [min, max] = this.colorRange
    const scale = max > min ? 256 / (max - min) : 0
    for (let column = 0; column < width; column++) {
      const offset = (firstColumn + column) * height
      // low frequencies are at the bottom
      let pixel = (height - 1) * image.width + column
      for (let row = 0; row < height; row++) {
        const color = (data[offset + row] - min) * scale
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
