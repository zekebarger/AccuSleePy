import { type BrainState, UNDEFINED_LABEL } from '../config'
import type { EpochRange, ScoringState } from '../state'
import type { PreparedRecording } from '../worker/protocol'
import {
  Canvas,
  CONTROLS_MARGIN,
  countDecimals,
  drawAxisLabel,
  drawFrame,
  formatTime,
  LEFT_MARGIN,
  MARKER_COLOR,
  MUTED_COLOR,
  type Rect,
  RIGHT_MARGIN,
  TEXT_COLOR,
} from './canvas'
import { getStateColor, UNDEFINED_COLOR } from './colors'
import { SpectrogramImage } from './spectrogram'
import { drawTrace } from './trace'

const MARKER_HEIGHT = 16
const CONFIDENCE_HEIGHT = 24
/** Height of text in the brain state plot, in pixels */
const MIN_ROW_HEIGHT = 13
/** Minimum space between frequencies on the spectrogram's axis, in pixels */
const MIN_FREQUENCY_SPACING = 14
const TIME_AXIS_HEIGHT = 22
/** Interval between frequencies on the spectrogram's axis, in Hz */
const FREQUENCY_INTERVAL = 10
/** Possible intervals between ticks on the time axis, in seconds */
const TICK_INTERVALS = [
  1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400,
]
const MIN_TICK_SPACING = 90

/** Epochs that are being selected, and the label they'll be given */
export interface Selection {
  range: EpochRange
  label: number
}

/** The upper plots: confidence scores, brain states, spectrogram, and EMG power */
export class Overview {
  readonly #state: ScoringState
  readonly #canvas: Canvas
  /** Drawn on top, so that the marker can move without redrawing the plots */
  readonly #overlay: Canvas
  /** buttons displayed on top of the spectrogram */
  readonly #controls: HTMLElement
  readonly #spectrogram: SpectrogramImage
  /** highest frequency in the spectrogram, in Hz */
  readonly #maxFrequency: number
  readonly #brainStates: readonly BrainState[]
  readonly #confidence: Float64Array | null
  readonly #emgPower: Float32Array
  readonly #emgRange: [number, number]
  readonly #epochLength: number
  readonly #colorRange: [number, number]
  #drawn: { range: EpochRange; labelVersion: number } | null = null
  /** position of the mouse, in epochs */
  #hoverX: number | null = null
  #selection: Selection | null = null

  constructor(
    state: ScoringState,
    recording: PreparedRecording,
    brainStates: readonly BrainState[],
    canvas: HTMLCanvasElement,
    overlay: HTMLCanvasElement,
    controls: HTMLElement,
  ) {
    this.#state = state
    this.#canvas = new Canvas(canvas)
    this.#overlay = new Canvas(overlay)
    this.#controls = controls
    this.#spectrogram = new SpectrogramImage(
      recording.spectrogram,
      recording.nFrequencies,
      recording.colorRange,
    )
    this.#maxFrequency = recording.maxFrequency
    this.#colorRange = recording.colorRange
    this.#brainStates = brainStates
    this.#confidence = recording.confidence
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
    const confidenceHeight = this.#confidence ? CONFIDENCE_HEIGHT : 0
    // leave a small gap below the confidence scores
    const top = confidenceHeight > 0 ? confidenceHeight + 6 : 2
    const available = this.#canvas.height - MARKER_HEIGHT - TIME_AXIS_HEIGHT - top - 2
    // brain states need enough space for their names, up to half of what's available
    const minLabelHeight = Math.min(this.#brainStates.length * MIN_ROW_HEIGHT, available / 2)
    const labelHeight = Math.round(Math.max(available * 0.26, minLabelHeight))
    const spectrogramHeight = Math.round((available - labelHeight) * 0.57)
    const confidence: Rect = { x, y: 2, width, height: confidenceHeight }
    const labels: Rect = { x, y: top, width, height: labelHeight }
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
    return { confidence, labels, spectrogram, emg }
  }

  resize(): void {
    this.#canvas.resize()
    this.#overlay.resize()
    this.#controls.style.top = `${this.#layout.spectrogram.y + CONTROLS_MARGIN}px`
    this.#drawn = null
  }

  /** Check whether a position on the canvas is on the spectrogram. */
  isOnSpectrogram(x: number, y: number): boolean {
    const { spectrogram: rect } = this.#layout
    return x >= rect.x && x <= rect.x + rect.width && y >= rect.y && y <= rect.y + rect.height
  }

  /** Find the epoch at a position on the canvas, or null if it's not on a plot. */
  getEpochAt(x: number): number | null {
    const { left, right } = this.#state.overview
    const { labels } = this.#layout
    const position = left + ((x - labels.x) / labels.width) * (right - left + 1)
    return position >= left && position < right + 1 ? Math.floor(position) : null
  }

  /** Find the visible epoch that's closest to a position on the canvas. */
  getClosestEpoch(x: number): number {
    const { left, right } = this.#state.overview
    const { labels } = this.#layout
    const epoch = left + Math.floor(((x - labels.x) / labels.width) * (right - left + 1))
    return Math.min(Math.max(epoch, left), right)
  }

  /** Show which epoch would be selected by a click. */
  setHover(x: number | null): void {
    this.#hoverX = x === null || this.getEpochAt(x) === null ? null : x
  }

  /** Preview a change to the labels. */
  setSelection(selection: Selection | null): void {
    this.#selection = selection
  }

  /** Make the spectrogram brighter (factor < 1) or dimmer (factor > 1). */
  adjustBrightness(factor: number): void {
    const [min, max] = this.#spectrogram.colorRange
    this.#spectrogram.colorRange = [min, min + (max - min) * factor]
    this.#drawn = null
  }

  resetBrightness(): void {
    this.#spectrogram.colorRange = this.#colorRange
    this.#drawn = null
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
    this.#drawConfidence(context, range)
    this.#drawLabels(context, labels, range)

    const pixelWidth = spectrogram.width * this.#canvas.pixelRatio
    this.#spectrogram.draw(context, spectrogram, range, pixelWidth)
    drawFrame(context, spectrogram)
    const maxFrequency = this.#maxFrequency
    const tickSpacing = (spectrogram.height * FREQUENCY_INTERVAL) / maxFrequency
    for (let frequency = 0; frequency <= maxFrequency; frequency += FREQUENCY_INTERVAL) {
      const isEnd = frequency === 0 || frequency === maxFrequency
      if (!isEnd && tickSpacing < MIN_FREQUENCY_SPACING) continue
      const y = spectrogram.y + spectrogram.height * (1 - frequency / maxFrequency)
      // keep the first and last labels within the plot
      const offset = frequency === 0 ? -5 : frequency === maxFrequency ? 6 : 0
      const text = frequency === maxFrequency ? `${frequency} Hz` : String(frequency)
      drawAxisLabel(context, text, y + offset, MUTED_COLOR)
    }
    this.#drawTimeAxis(context, spectrogram, range)
    this.#drawEmgPower(context, emg, range)
  }

  #drawConfidence(context: CanvasRenderingContext2D, { left, right }: EpochRange): void {
    if (!this.#confidence) return
    const { confidence: rect } = this.#layout
    const nEpochs = right - left + 1
    // Show the lowest score in each column, since those epochs need attention
    const nColumns = Math.min(nEpochs, Math.ceil(rect.width * this.#canvas.pixelRatio))
    const lowest = new Float32Array(nColumns).fill(1)
    for (let epoch = left; epoch <= right; epoch++) {
      const column = Math.floor(((epoch - left) * nColumns) / nEpochs)
      // treat missing scores as 0
      lowest[column] = Math.min(lowest[column], this.#confidence[epoch] || 0)
    }
    const width = rect.width / nColumns
    const toY = (score: number) => rect.y + (1 - score) * (rect.height - 1)
    for (let column = 0; column < nColumns; column++) {
      const score = lowest[column]
      const channel = Math.round(255 * score)
      const x = rect.x + column * width
      context.fillStyle = `rgb(255 ${channel} ${channel})`
      context.fillRect(x, rect.y, width, rect.height)
      // a line that reaches the previous column
      const y = toY(score)
      const previousY = column > 0 ? toY(lowest[column - 1]) : y
      context.fillStyle = TEXT_COLOR
      context.fillRect(x, y, width, 1)
      context.fillRect(x, Math.min(y, previousY), Math.min(width, 1), Math.abs(y - previousY) + 1)
    }
    drawFrame(context, rect)
    drawAxisLabel(context, 'Confid.', rect.y + rect.height / 2)
  }

  #drawLabels(context: CanvasRenderingContext2D, rect: Rect, { left, right }: EpochRange): void {
    const nEpochs = right - left + 1
    const rowHeight = rect.height / this.#brainStates.length
    const rowByDigit = new Map(this.#brainStates.map(({ digit }, row) => [digit, row]))

    // When there are multiple epochs per pixel, show every brain state that
    // occurs there. Otherwise, short bouts could be hidden.
    const nColumns = Math.min(nEpochs, Math.ceil(rect.width * this.#canvas.pixelRatio))
    const undefinedRow = this.#brainStates.length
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
    const rowsPerName = Math.ceil((MIN_ROW_HEIGHT - 2) / rowHeight)
    drawRow(undefinedRow, rect.y, rect.height, UNDEFINED_COLOR)
    this.#brainStates.forEach(({ name, digit }, row) => {
      // the first brain state is at the bottom
      const y = rect.y + rect.height - (row + 1) * rowHeight
      drawRow(row, y, rowHeight, getStateColor(digit))
      // if there still isn't enough space, only show some of the names
      if (row % rowsPerName !== 0) return
      drawAxisLabel(context, name, y + rowHeight / 2)
      context.textAlign = 'left'
      context.fillText(String(digit), rect.x + rect.width + 6, y + rowHeight / 2)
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

    if (this.#selection) {
      const { range, label } = this.#selection
      // the keyboard can move the plots during a drag, so part of this might be hidden
      const start = toX(Math.max(range.left, left))
      const width = Math.max(toX(Math.min(range.right, right) + 1) - start, 0)
      const color = label === UNDEFINED_LABEL ? UNDEFINED_COLOR : getStateColor(label)
      context.fillStyle = color
      context.globalAlpha = 0.45
      context.fillRect(start, labels.y, width, labels.height)
      context.globalAlpha = 0.12
      context.fillRect(start, spectrogram.y, width, emg.y + emg.height - spectrogram.y)
      context.globalAlpha = 1
      context.strokeStyle = color
      context.lineWidth = 2
      context.strokeRect(start, labels.y, width, labels.height)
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
