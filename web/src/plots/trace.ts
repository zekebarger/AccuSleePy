import type { Rect } from './canvas'
import { TRACE_COLOR } from './canvas'

/** Don't bother decimating if there are fewer samples than this per column */
const MIN_SAMPLES_PER_COLUMN = 4
/** Line width, in CSS pixels */
const LINE_WIDTH = 0.75
/** Number of line segments to draw at once */
const SEGMENTS_PER_PATH = 64

/** The smallest and largest value in each column of pixels */
export interface Columns {
  min: Float32Array
  max: Float32Array
}

/**
 * Reduce a signal to the smallest and largest value in each pixel column.
 *
 * Drawing many more points than there are pixels takes time without changing
 * how the plot looks. This matches decimate_for_display() in the desktop app,
 * except that samples left over after dividing the signal into columns are
 * spread out, instead of being removed from the end.
 *
 * @returns null if there are too few samples for this to be useful
 */
export function decimateForDisplay(signal: Float32Array, nColumns: number): Columns | null {
  const nSamples = signal.length
  if (nColumns < 1 || nSamples < MIN_SAMPLES_PER_COLUMN * nColumns) return null
  const min = new Float32Array(nColumns)
  const max = new Float32Array(nColumns)
  let start = 0
  for (let column = 0; column < nColumns; column++) {
    const stop = Math.floor(((column + 1) * nSamples) / nColumns)
    let columnMin = Infinity
    let columnMax = -Infinity
    for (let i = start; i < stop; i++) {
      const value = signal[i]
      if (value < columnMin) columnMin = value
      if (value > columnMax) columnMax = value
    }
    min[column] = columnMin
    max[column] = columnMax
    start = stop
  }
  return { min, max }
}

/**
 * Plot evenly spaced values as a line.
 *
 * Drawing a line with thousands of segments as one path can take over 100 ms
 * if the browser isn't using a GPU. Many small shapes are much faster.
 *
 * @param pixelRatio number of physical pixels per CSS pixel
 * @param yScale height of one unit, in CSS pixels
 * @param yOffset location where a value of 0 would be drawn
 */
export function drawTrace(
  context: CanvasRenderingContext2D,
  values: Float32Array,
  rect: Rect,
  pixelRatio: number,
  yScale: number,
  yOffset: number,
): void {
  context.save()
  context.beginPath()
  context.rect(rect.x, rect.y, rect.width, rect.height)
  context.clip()

  const nColumns = Math.round(rect.width * pixelRatio)
  const columns = decimateForDisplay(values, nColumns)
  if (columns) {
    const { min, max } = columns
    const width = rect.width / nColumns
    context.fillStyle = TRACE_COLOR
    for (let i = 0; i < nColumns; i++) {
      // reach the previous column, so there are no gaps in steep lines
      const low = i > 0 ? Math.min(min[i], max[i - 1]) : min[i]
      const high = i > 0 ? Math.max(max[i], min[i - 1]) : max[i]
      const top = yOffset - high * yScale - LINE_WIDTH / 2
      const height = (high - low) * yScale + LINE_WIDTH
      context.fillRect(rect.x + i * width, top, width, height)
    }
  } else {
    const xScale = rect.width / values.length
    context.strokeStyle = TRACE_COLOR
    context.lineWidth = LINE_WIDTH
    context.lineJoin = 'round'
    context.lineCap = 'round'
    for (let start = 0; start < values.length - 1; start += SEGMENTS_PER_PATH) {
      const stop = Math.min(start + SEGMENTS_PER_PATH + 1, values.length)
      context.beginPath()
      for (let i = start; i < stop; i++) {
        context.lineTo(rect.x + (i + 0.5) * xScale, yOffset - values[i] * yScale)
      }
      context.stroke()
    }
  }
  context.restore()
}
