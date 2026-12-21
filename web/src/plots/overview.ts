import { BRAIN_STATES, UNDEFINED_LABEL } from '../config'
import type { EpochRange, ScoringState } from '../state'
import type { PreparedRecording } from '../worker/protocol'
import {
  Canvas,
  countDecimals,
  drawAxisLabel,
  drawFrame,
  formatTime,
  LEFT_MARGIN,
  MARKER_COLOR,
  MUTED_COLOR,
  type Rect,
  RIGHT_MARGIN,
} from './canvas'
import { getStateColor, UNDEFINED_COLOR } from './colors'
import { SpectrogramImage } from './spectrogram'
import { drawTrace } from './trace'

const MARKER_HEIGHT = 16
const TIME_AXIS_HEIGHT = 22
const MAX_FREQUENCY = 30
const FREQUENCY_TICKS = [0, 10, 20, 30]
/** Possible intervals between ticks on the time axis, in seconds */
const TICK_INTERVALS = [
  1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400,
]
const MIN_TICK_SPACING = 90

/** The upper plots: brain states, spectrogram, and EMG power */
export class Overview {
  readonly #state: ScoringState
  readonly #canvas: Canvas
  /** Drawn on top, so that the marker can move without redrawing the plots */
  readonly #overlay: Canvas
  readonly #spectrogram: SpectrogramImage
  readonly #emgPower: Float32Array
  readonly #emgRange: [number, number]
  readonly #epochLength: number
  #drawn: { range: EpochRange; labelVersion: number } | null = null
  /** position of the mouse, in epochs */
  #hoverX: number | null = null

  constructor(
    state: ScoringState,
    recording: PreparedRecording,
    canvas: HTMLCanvasElement,
    overlay: HTMLCanvasElement,
  ) {
    this.#state = state
    this.#canvas = new Canvas(canvas)
    this.#overlay = new Canvas(overlay)
    this.#spectrogram = new SpectrogramImage(
      recording.spectrogram,
      recording.nFrequencies,
      recording.colorRange,
    )
    this.#emgPower = recording.emgPower
    this.#emgRange = this.#emgPower.reduce<[number, number]>(
      ([min, max], value) => [Math.min(min, value), Math.max(max, value)],
      [Infinity, -Infinity],
    )
    this.#epochLength = recording.epochLength
  }

  get #layout() {
    const x = LEFT_MARGIN
    const width = Math.max(this.#canvas.width - LEFT_MARGIN - RIGHT_MARGIN, 1)
    const available = this.#canvas.height - MARKER_HEIGHT - TIME_AXIS_HEIGHT - 4
    const labelHeight = Math.round(available * 0.26)
    const spectrogramHeight = Math.round(available * 0.42)
    const labels: Rect = { x, y: 2, width, height: labelHeight }
    const spectrogram: Rect = {
      x,
      y: labels.y + labelHeight + MARKER_HEIGHT,
      width,
      height: spectrogramHeight,
    }
    const emg: Rect = {
      x,
      y: spectrogram.y + spectrogramHeight + TIME_AXIS_HEIGHT,
      width,
      height: available - labelHeight - spectrogramHeight,
    }
    return { labels, spectrogram, emg }
  }

  resize(): void {
    this.#canvas.resize()
    this.#overlay.resize()
    this.#drawn = null
  }

  /** Find the epoch at a position on the canvas, or null if it's not on a plot. */
  getEpochAt(x: number): number | null {
    const { left, right } = this.#state.overview
    const { labels } = this.#layout
    const position = left + ((x - labels.x) / labels.width) * (right - left + 1)
    return position >= left && position < right + 1 ? Math.floor(position) : null
  }

  /** Show which epoch would be selected by a click. */
  setHover(x: number | null): void {
    this.#hoverX = x === null || this.getEpochAt(x) === null ? null : x
  }

  draw(): void {
    const { overview: range, labelVersion } = this.#state
    // objects describing ranges are replaced instead of being modified
    if (this.#drawn?.range !== range || this.#drawn.labelVersion !== labelVersion) {
      this.#drawPlots(range)
      this.#drawn = { range, labelVersion }
    }
    this.#drawOverlay(range)
  }

  #drawPlots(range: EpochRange): void {
    const context = this.#canvas.clear()
    const { labels, spectrogram, emg } = this.#layout
    this.#drawLabels(context, labels, range)

    const pixelWidth = spectrogram.width * this.#canvas.pixelRatio
    this.#spectrogram.draw(context, spectrogram, range, pixelWidth)
    drawFrame(context, spectrogram)
    for (const frequency of FREQUENCY_TICKS) {
      const y = spectrogram.y + spectrogram.height * (1 - frequency / MAX_FREQUENCY)
      // keep the first and last labels within the plot
      const offset = frequency === 0 ? -5 : frequency === MAX_FREQUENCY ? 6 : 0
      const text = frequency === MAX_FREQUENCY ? `${frequency} Hz` : String(frequency)
      drawAxisLabel(context, text, y + offset, MUTED_COLOR)
    }
    this.#drawTimeAxis(context, spectrogram, range)
    this.#drawEmgPower(context, emg, range)
  }

  #drawLabels(context: CanvasRenderingContext2D, rect: Rect, { left, right }: EpochRange): void {
    const nEpochs = right - left + 1
    const rowHeight = rect.height / BRAIN_STATES.length
    const rowByDigit = new Map(BRAIN_STATES.map(({ digit }, row) => [digit, row]))

    // When there are multiple epochs per pixel, show every brain state that
    // occurs there. Otherwise, short bouts could be hidden.
    const nColumns = Math.min(nEpochs, Math.ceil(rect.width * this.#canvas.pixelRatio))
    const undefinedRow = BRAIN_STATES.length
    const statesInColumn = new Uint16Array(nColumns)
    for (let epoch = left; epoch <= right; epoch++) {
      const label = this.#state.labels[epoch]
      const row = label === UNDEFINED_LABEL ? undefinedRow : rowByDigit.get(label)!
      statesInColumn[Math.floor(((epoch - left) * nColumns) / nEpochs)] |= 1 << row
    }

    context.fillStyle = '#ffffff'
    context.fillRect(rect.x, rect.y, rect.width, rect.height)
    const columnWidth = rect.width / nColumns
    const drawRow = (row: number, y: number, height: number, color: string) => {
      context.fillStyle = color
      const bit = 1 << row
      for (let column = 0; column < nColumns; column++) {
        if (!(statesInColumn[column] & bit)) continue
        const start = column
        while (column + 1 < nColumns && statesInColumn[column + 1] & bit) column++
        const width = (column + 1 - start) * columnWidth
        context.fillRect(rect.x + start * columnWidth, y, width, height)
      }
    }
    drawRow(undefinedRow, rect.y, rect.height, UNDEFINED_COLOR)
    BRAIN_STATES.forEach(({ name, digit }, row) => {
      // the first brain state is at the bottom
      const y = rect.y + rect.height - (row + 1) * rowHeight
      drawRow(row, y, rowHeight, getStateColor(digit))
      drawAxisLabel(context, name, y + rowHeight / 2)
    })
    drawFrame(context, rect)
  }

  #drawTimeAxis(context: CanvasRenderingContext2D, rect: Rect, { left, right }: EpochRange): void {
    const startTime = left * this.#epochLength
    const duration = (right - left + 1) * this.#epochLength
    const minInterval = (duration * MIN_TICK_SPACING) / rect.width
    const interval =
      TICK_INTERVALS.find((i) => i >= minInterval) ?? TICK_INTERVALS[TICK_INTERVALS.length - 1]
    const y = rect.y + rect.height
    context.fillStyle = MUTED_COLOR
    context.strokeStyle = MUTED_COLOR
    context.textAlign = 'center'
    context.beginPath()
    for (
      let time = Math.ceil(startTime / interval) * interval;
      time <= startTime + duration;
      time += interval
    ) {
      const x = rect.x + ((time - startTime) / duration) * rect.width
      context.moveTo(x, y)
      context.lineTo(x, y + 4)
      // don't let the text go past the edge of the canvas
      const textX = Math.min(x, this.#canvas.width - 28)
      context.fillText(formatTime(time, countDecimals(interval)), textX, y + 12)
    }
    context.stroke()
  }

  #drawEmgPower(context: CanvasRenderingContext2D, rect: Rect, { left, right }: EpochRange): void {
    const [min, max] = this.#emgRange
    const yScale = max > min ? (rect.height * 0.92) / (max - min) : 0
    const bottom = rect.y + rect.height * 0.96
    drawTrace(
      context,
      this.#emgPower.subarray(left, right + 1),
      rect,
      this.#canvas.pixelRatio,
      yScale,
      bottom + min * yScale,
    )
    drawFrame(context, rect)
    drawAxisLabel(context, 'EMG', rect.y + rect.height / 2 - 7)
    drawAxisLabel(context, 'power', rect.y + rect.height / 2 + 7)
  }

  #drawOverlay({ left, right }: EpochRange): void {
    const context = this.#overlay.clear()
    const { labels, spectrogram, emg } = this.#layout
    const pixelsPerEpoch = labels.width / (right - left + 1)
    const toX = (epoch: number) => labels.x + (epoch - left) * pixelsPerEpoch

    if (this.#hoverX !== null) {
      context.fillStyle = 'rgb(107 114 128 / 60%)'
      for (const { y, height } of [labels, spectrogram, emg]) {
        context.fillRect(this.#hoverX - 0.5, y, 1, height)
      }
    }

    // range shown in the lower plots, and the current epoch
    const { detail, epoch } = this.#state
    const y = labels.y + labels.height + MARKER_HEIGHT / 2
    context.fillStyle = MARKER_COLOR
    context.fillRect(toX(detail.left), y - 1, toX(detail.right + 1) - toX(detail.left), 2)
    const x = toX(epoch + 0.5)
    context.beginPath()
    context.moveTo(x, y - 6)
    context.lineTo(x + 6, y)
    context.lineTo(x, y + 6)
    context.lineTo(x - 6, y)
    context.fill()
  }
}
